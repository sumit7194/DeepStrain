"""T2 step 6, the fresh O3b stage, as frozen code (reports/stepT2_registration.md §6, A2, A3). [model: Claude Opus 5.5]

One stage per launch, in the registered order. Each stage refuses to start unless the stage before it has finished
(its marker file) and, where §6 requires a commit between stages, unless that stage's record is committed and
unchanged. Every step runs as its own child process (pycbc/torch memory returned between steps); stage-2 runs are
done in sub-runs of RECYCLE boxes, as coh2t_queue_L128. Run it with T2_SET=fresh_o3b, through run.sh, so the whole
stage is inside the sandbox profile (dataset.py) and the launch guard.

  stages: init, fetch | inject <lock hash> | y1bg | stage1bg | s2bg | k1 | fg | gates | verdict
  python benchmark/t2_fresh.py <stage> [args]
  python benchmark/t2_fresh.py status
Commits required between stages (refused otherwise): the fetched manifest's sha256 before `inject` (and so before any
Y0, Y1 or S2 step); the K1 gate before `fg`; the gates before `verdict` (t2_verdict.py enforces that one).
"""
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import dataset as DS
import t2_lock as LK

B = DS.B
PY = sys.executable
ENV = dict(os.environ, OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
           MKL_NUM_THREADS="1", COH2C_DEV="mps")
RECYCLE = 50
L = "128"
ORDER = ("init", "fetch", "inject", "y1bg", "stage1bg", "s2bg", "k1", "fg", "gates", "verdict")
MARK = DS.STATE / "t2_fresh"
# Peak ADDITIONAL disk per stage, GB, from measured tuning-set file sizes (one segment file = 64 MiB float32; drops inside
# a stage are not credited). run.sh refuses a fresh-set launch when free < DISK_NEED_GB x 1.2 (the Bridge, 2026-12-01).
NEED_GB = dict(init=0.1, fetch=3.5, inject=0.1, y1bg=0.3, stage1bg=0.4, s2bg=4.0, k1=4.0, fg=3.9, gates=0.1,
               verdict=0.1)
MARGIN = 1.2
REPO = B.parent.parent


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] T2FRESH {msg}", flush=True)


LOCK_H = None                     # the step-4 lock commit, set by preamble(); every child re-checks code and venv


def recheck():
    """Before every child (review m6, the Bridge 2026-12-02): code unchanged since the lock commit (A6.6/A6.10) and the
    venv's package list unchanged since the lock. A stage that runs for days cannot pick up a code change mid-stage."""
    assert LOCK_H is not None, "a child process before the stage preamble"
    moved = LK.code_moved(LOCK_H) + LK.venv_moved(LOCK_H)
    if moved:
        raise SystemExit(f"REFUSED: changed since the step-4 lock commit {LOCK_H[:12]}: {moved[:8]} (A6.6, A6.10)")


def run(*args):
    """One child process; a non-zero exit stops the stage."""
    recheck()
    t0 = time.time()
    log(f"START {' '.join(map(str, args))}")
    rc = subprocess.run([PY, "-u", *map(str, args)], env=ENV, cwd=B.parent).returncode
    log(f"{'DONE' if rc == 0 else 'FAILED'} rc={rc} in {(time.time() - t0) / 3600:.2f} h")
    if rc != 0:
        sys.exit(rc)
    recheck()                        # and after (review 2 MINOR 2): no marker for a step that ran while code moved


# ---------------------------------------------------------------- per-step resume (A6.4; §7: a power loss is not an abort)
STAGE = None
_SEEN = set()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def label_of(args):
    return " ".join(Path(a).name if isinstance(a, Path) else str(a) for a in args)


def marker(label):
    return MARK / "steps" / STAGE / (label.replace(" ", "__").replace("/", "_") + ".json")


def parses(path):
    """A complete output: json loads, or a csv with a header row and at least one data row."""
    try:
        if path.suffix == ".json":
            json.loads(path.read_text())
        elif path.suffix == ".csv":
            with open(path) as f:
                assert f.readline().strip() and f.readline().strip()
        return True
    except Exception:  # noqa: BLE001  (any parse failure means: not a complete output)
        return False


def step(*args, once=(), outs=(), done=None, check=None):
    """A stage step with a per-step marker. Skipped on re-launch only when its marker exists and every recorded output
    still hashes to the marker. A write-once step (`once`: its write-once outputs; `done`: a predicate for a step whose
    write-once nature is a state change) whose output exists WITHOUT a marker (an interruption between the atomic write
    and the marker) is adopted only if each output parses, was written after this stage first started, and passes
    `check`; otherwise the stage STOPS and says why. `outs` are extra files hashed into the marker."""
    label = label_of(args)
    assert label not in _SEEN, f"step label {label!r} repeats in stage {STAGE}: markers would collide"
    _SEEN.add(label)
    mk = marker(label)
    recorded = list(once) + list(outs)
    if mk.exists():
        try:
            rec = json.loads(mk.read_text())
            if not (isinstance(rec["sha256"], dict) and isinstance(rec["at"], str)):   # review 3 n6: a wrong-typed marker
                raise TypeError("sha256 is not a dict or at is not a string")             # gives the named STOP too
        except (ValueError, KeyError, TypeError) as e:
            raise SystemExit(f"STOP (resume): step {label!r}: its done marker {mk.name} is empty or does not parse "
                             f"({type(e).__name__}); inspect it, nothing is re-run over it (A6.4)") from None
        bad = [f for f, h in rec["sha256"].items() if not (DS.ROOT / f).exists() or sha(DS.ROOT / f) != h]
        if bad:
            raise SystemExit(f"STOP (resume): step {label!r} is marked done but {bad} changed or vanished since; "
                             "inspect it, nothing is re-run over it (A6.4)")
        log(f"RESUME skip {label} (marked done {rec['at']}{', adopted' if rec.get('adopted') else ''})")
        return
    exists = [Path(f) for f in once if Path(f).exists()]
    if exists or (done is not None and done()):
        started = started_at(STAGE)[0]
        why = [f"{f.name} missing" for f in map(Path, once) if not f.exists()]
        why += [f"{f.name} does not parse" for f in exists if not parses(f)]
        why += [f"{f.name} predates this stage's start" for f in exists if f.stat().st_mtime < started]
        if not why and check is not None:
            ok, msg = check()
            why += [] if ok else [msg]
        if why:
            raise SystemExit(f"STOP (resume): step {label!r} has write-once output without a done marker, and it "
                             f"cannot be adopted: {why}. Inspect; do not delete fresh outputs by hand (A6.4)")
        write_marker(mk, label, recorded, adopted=True)
        log(f"RESUME adopted {label}: its complete output existed without a marker (A6.4)")
        return
    run(*args)
    if check is not None:
        ok, msg = check()
        assert ok, f"step {label!r}: {msg}"
    write_marker(mk, label, recorded, adopted=False)


def write_marker(mk, label, files, adopted):
    mk.parent.mkdir(parents=True, exist_ok=True)
    rec = dict(label=label, at=time.strftime("%Y-%m-%d %H:%M:%S"), adopted=adopted,
               sha256={str(Path(f).relative_to(DS.ROOT)): sha(f) for f in map(Path, files)})
    DS.atomic_write(mk, json.dumps(rec, indent=1))


def started_at(stage):
    """(epoch seconds, wall-clock text) of the stage's first launch; an empty or unparsable record is a named STOP."""
    st = MARK / f"{stage}.started"
    try:
        t, wall = st.read_text().split(maxsplit=1)
        return float(t), wall
    except (ValueError, OSError) as e:
        raise SystemExit(f"STOP (resume): stage {stage}: {st.name} is empty or does not parse ({type(e).__name__}); "
                         "inspect it, do not edit it by hand (A6.4)") from None


def left(kinds):
    return int(subprocess.run([PY, str(B / "coh2t_drive.py"), "remaining", L, kinds], env=ENV, cwd=B.parent,
                              capture_output=True, text=True, check=True).stdout.strip())


def run_kinds(kinds):
    """Box loops resume by themselves (completed boxes are skipped), so they carry no step marker."""
    n0, k = left(kinds), 0
    log(f"BOXLOOP {kinds}: {n0} boxes left at launch")                # A6.12: the resume control reads this line
    while (n := left(kinds)) > 0:
        run(B / "coh2t_drive.py", "run", L, kinds, RECYCLE)
        assert left(kinds) < n, f"{kinds}: a sub-run made no progress"
        k += 1
    log(f"{kinds}: all {n0} boxes done in {k} sub-runs")


def committed(path):
    """True if `path` is tracked and unchanged against HEAD. In the test stub only (T2_SET=fresh_stub, which dataset.py
    refuses without T2_TEST=1), T2_STUB_NOCOMMIT=1 stands in for the commit; fresh_o3b never reads it."""
    if DS.SET == "fresh_stub" and os.environ.get("T2_STUB_NOCOMMIT") == "1":
        return True
    return LK.tracked_unchanged(path)                                  # a git error raises (review 2 MINOR 6)


def publish_y1(pattern):
    """Y1's per-segment products into results/y1_bins/ (the drive's plan reads them there, as on the tuning set)."""
    dest = DS.RESULTS / "y1_bins"
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted(f for f in (DS.STATE / "y1").glob(pattern) if ".tmp" not in f.name):   # never a temp leftover
        shutil.copyfile(f, dest / f.name)
        n += 1
    assert n, f"no Y1 {pattern} to publish"
    log(f"published {n} Y1 {pattern} -> {dest}")


def done(stage):
    recheck()                                                         # review 2 MINOR 2
    MARK.mkdir(parents=True, exist_ok=True)
    DS.atomic_write(MARK / stage, time.strftime("%Y-%m-%d %H:%M:%S"))
    log(f"STAGE {stage} DONE")


def segs():
    return DS.segments()


INHERITED_REFUSED = ("COH2T_OUTDIR", "COH2T_FULL_OUT", "COH2T_BOXES")   # A6.8: writer and reader must not be split


def preamble(stage):
    """Checks at every stage start, before any step: no inherited output-path override (A6.8); the code at HEAD is the
    step-4 lock commit's (A6.6)."""
    bad = [v for v in INHERITED_REFUSED if v in os.environ]
    if bad:
        raise SystemExit(f"REFUSED: {bad} set in the launching environment; a fresh stage takes no output-path override "
                         "(A6.8). Unset it and re-launch.")
    global LOCK_H
    lh, head = os.environ.get("LAUNCH_HASH", ""), LK.git_ok("rev-parse", "HEAD").strip()
    if len(lh) < 7 or not head.startswith(lh):                         # review note (a), the Bridge 2026-12-02
        raise SystemExit(f"REFUSED: LAUNCH_HASH={lh!r} does not name HEAD {head[:12]}; launch a fresh stage through "
                         "tools/guarded_launch.sh and benchmark/run.sh")
    h = LK.lock_commit()
    moved = LK.code_moved(h) + LK.venv_moved(h)
    if moved:
        raise SystemExit(f"REFUSED: changed since the step-4 lock commit {h[:12]}: {moved[:8]} (A6.6)")
    LOCK_H = h
    seedrec = ""
    if ORDER.index(stage) > ORDER.index("inject"):                     # A6.3: every stage that reads the table
        import injections as I
        rec = I.table_check()
        seedrec = f"; injections.csv seed {rec['seed']} and sha256 {rec['table_sha256'][:12]} verified"
    log(f"PREAMBLE ok: lock commit {h[:12]}, code and venv unchanged since; launched at HEAD; no inherited "
        f"override{seedrec}")


def fetch_complete():
    """The fetch step's completion check (review M1): fetch.py exits 0 on a PAUSE, so rc 0 is not completion."""
    man = json.loads(DS.MANIFEST.read_text())
    n, want = len(man["sha256"]), 2 * len(man["test"])
    return n == want, (f"fetch incomplete: {n} of {want} units (a PAUSE or a failure); no done marker written, "
                       "re-launch the fetch stage to resume")


def oracle_complete():
    """Y0's completion check (review M1): oracle_snr.py exits 0 without writing its csv when a segment is missing."""
    p = DS.RESULTS / "oracle_snr.csv"
    if not p.exists():
        return False, "oracle_snr.csv not written (a segment's strain missing?); no done marker written"
    with open(DS.INJ) as f:
        want = sum(1 for _ in csv.DictReader(f))
    with open(p) as f:
        got = sum(1 for _ in csv.DictReader(f))
    return got == want, f"oracle_snr.csv has {got} rows, the injection table {want}"


def oracle_step():
    step(B / "oracle_snr.py", once=[DS.RESULTS / "oracle_snr.csv"], check=oracle_complete)


def verify_data():
    """Before inject (review note (b)): every fetched unit is on disk and hashes to the committed manifest."""
    man = json.loads(DS.MANIFEST.read_text())
    keys = [f"{d}_{g}" for g in man["test"] + man["dev"] for d in ("H1", "L1")]
    assert sorted(man["sha256"]) == sorted(keys), f"manifest sha256 units {len(man['sha256'])} != {len(keys)} expected"
    bad = [k for k in keys if not (DS.DATA / f"{k}.npy").is_file()
           or sha(DS.DATA / f"{k}.npy") != man["sha256"][k]["npy_sha256"]]
    assert not bad, f"strain differs from the committed manifest (missing or changed): {bad[:6]}"
    log(f"data: {len(keys)} units hash to the committed manifest")


def require_k1_pass():
    """Before fg (review note (c)): the committed K1 gate must read PASS, not merely exist."""
    p = DS.RESULTS / "coh2t" / "t2" / "k1mt_gate.json"
    assert committed(p), "commit the fresh K1 gate first (6c)"
    g = json.loads(p.read_text())["gate_p16"]
    if g["passed"] is True:
        return
    if DS.SET == "fresh_stub" and os.environ.get("T2_STUB_NOCOMMIT") == "1":     # tests only, as the C11 / verdict STUBs
        log("STUB: the K1 gate failed on capped stub inputs; a real run stops here with T2 NOT PASSED (§7). fg runs "
            "below only to exercise the code path.")
        return
    raise AssertionError(f"the K1 gate FAILED (gate_p16.passed = {g['passed']}): T2 NOT PASSED, no fg (§7)")


def main():
    global STAGE
    assert DS.SET in ("fresh_o3b", "fresh_stub"), "t2_fresh runs on a fresh set (T2_SET=fresh_o3b)"
    a = sys.argv[1:]
    stage = a[0]
    if stage == "need":
        print(NEED_GB[a[1]])
        return
    if stage == "status":
        print(json.dumps({s: (MARK / s).read_text() if (MARK / s).exists() else None for s in ORDER}, indent=1))
        return
    assert stage in ORDER, f"unknown stage {stage}"
    assert not (MARK / stage).exists(), f"stage {stage} already finished"
    for prev in ORDER[:ORDER.index(stage)]:
        assert (MARK / prev).exists(), f"stage {stage}: stage {prev} has not finished"
    free = shutil.disk_usage(B).free / 1e9
    assert free >= NEED_GB[stage] * MARGIN, f"stage {stage}: free disk {free:.1f} GB < {NEED_GB[stage]} x {MARGIN} GB"
    preamble(stage)
    STAGE = stage
    st = MARK / f"{stage}.started"
    if not st.exists():
        MARK.mkdir(parents=True, exist_ok=True)
        DS.atomic_write(st, f"{time.time()} {time.strftime('%Y-%m-%d %H:%M:%S')}")
        log(f"FIRST START stage {stage} ({started_at(stage)[1]})")     # review 3 m-b: ties a log to its tree's .started
    else:
        log(f"RESUME stage {stage} (first started {started_at(stage)[1]})")
    T2 = DS.RESULTS / "coh2t" / "t2"
    CS = DS.STATE / "coh2t"
    if stage == "init":
        step(B / "fetch.py", "fresh_init", once=[DS.MANIFEST])
    elif stage == "fetch":
        step(B / "fetch.py", "fetch", check=fetch_complete)
    elif stage == "inject":
        assert committed(DS.MANIFEST), "commit the fetched manifest (sha256) first: §1, before any Y0 / Y1 / S2 step"
        verify_data()
        step(B / "injections.py", "table", "--lock", a[1], once=[DS.INJ], outs=[DS.STATE / "seed.json"])
    elif stage == "y1bg":                                                      # 6(a)
        step(B / "y1_bank.py", "noise")
        step(B / "y1_bank.py", "submit_bg", once=[DS.SUB / "y1" / "bg_phase.json"])
        publish_y1("noise_*.npz")
    elif stage == "stage1bg":
        for g in segs():
            for det in ("H1", "L1"):
                if not (DS.STATE / "realbg" / f"gates_{det}_{g}.json").exists():
                    step(B / "realbg_cascade.py", "gates", det, g)
        step(B / "realbg_cascade.py", "caught_bg", once=[DS.STATE / "realbg" / "caught_bg.json"])
    elif stage == "s2bg":                                                      # 6(b): bg, twin, Allen (A2)
        step(B / "coh2t_drive.py", "plan_bg", once=[CS / "plan_bg.json"])
        step(B / "coh2t_drive.py", "n1_preflight", once=[MARK / "n1_preflight.json"],     # A6.1: earliest point
             check=lambda: (json.loads((MARK / "n1_preflight.json").read_text())["passed"],
                            "STOP: N1 grid not in manifest (A6.1)"))
        step(B / "coh2t_drive.py", "prepseries")
        step(B / "coh2t_drive.py", "hashseries")
        step(B / "coh2t_drive.py", "vseries")
        run_kinds("bg,twin")
        run_kinds("allen_off,allen_on,allen_fail")
        step(B / "coh2t_reduce.py", "reduce", L)
        for mode in ("sizing", "plant", "valid"):
            step(B / "coh2t_c11true.py", mode, once=[T2 / f"c11true_{mode}.json"])
    elif stage == "k1":                                                        # 6(c): before any fg (A2)
        step(B / "coh2t_drive.py", "dropseries")                               # disk (b): hash-recorded in s2bg
        step(B / "coh2t_k1mt.py", "size", once=[T2 / "k1mt_sizing.json"])
        rs = json.loads((T2 / "k1mt_sizing.json").read_text())
        for r in range(rs["r"][0], rs["r"][1] + 1):
            step(B / "coh2t_k1mt.py", "loop", r)
        step(B / "coh2t_k1mt.py", "gate", once=[T2 / "k1mt_gate.json"])
        for f in (DS.STATE / "coh2t" / "k1").glob("pyc_*.npy"):               # disk (b): the last FIR realisation
            f.unlink()
    elif stage == "fg":                                                        # 6(d)
        require_k1_pass()
        oracle_step()                                                          # Y0
        step(B / "y1_fgdrive.py")                                              # Y1-fg
        step(B / "y1_bank.py", "submit")                                       # asserts the bg part (A3.4)
        publish_y1("fg_*.json")
        step(B / "realbg_cascade.py", "caught")                                # asserts the bg part (A3.4)
        step(B / "coh2t_drive.py", "plan_fg",                                  # append-only (A2): write-once as a state
             done=lambda: json.loads((CS / "plan.json").read_text())["summary"].get("phase") != "bg")
        step(B / "coh2t_drive.py", "prepseries")                               # rebuilt, every hash checked
        run_kinds("fg,null,wrong")                                             # shortcut
        step(B / "coh2t_drive.py", "calib", L,                                 # C6, from the shortcut fg pass (A2)
             once=[DS.RESULTS / "coh2t" / f"L{L}" / "decoy_calibration.json"])
        run_kinds("dec_sg,dec_train,dec_drift")                                # F2 shortcut
        step(B / "coh2t_drive.py", "n1")
        step(B / "coh2t_drive.py", "dropseries")                               # disk (b): the full path needs strain only
        step(B / "coh2t_full.py", "run", "fg,wrong")                           # full path (C-A, C-C)
        step(B / "coh2t_full.py", "run", "dec_sg,dec_train,dec_drift,sweep")   # F2 full path + drift sweep (A1.2)
        step(B / "coh2t_reduce.py", "reduce", L)
        step(B / "coh2t_full.py", "reduce")
        step(B / "coh2t_full.py", "evaluate")
    elif stage == "gates":
        step(B / "t2_verdict.py", "gates", once=[T2 / "t2_gates.json"])
    elif stage == "verdict":
        step(B / "t2_verdict.py", "verdict", once=[T2 / "t2_verdict.json"])
    done(stage)


if __name__ == "__main__":
    main()
