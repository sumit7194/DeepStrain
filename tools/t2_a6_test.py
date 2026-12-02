#!/usr/bin/env python3
"""T2 amendment A6 controls (the Bridge's rulings of 2026-12-02), each able to fail. Runs in its own test stub tree
(T2_SET=fresh_stub, T2_TEST=1; created and removed here) and in throwaway git repositories; no data.
  A6.1a  static grid check: v2 manifest passes on the real tuning grids; a planted unlisted file and a planted altered
         file are each caught; the OLD v1 manifest fails on exactly the 4 L384 files (the blocker, reproduced)
  A6.1b  N1 grid: L384_tid0013 (the tuning N1 box, results/coh2t/N1.json) raises under v1 and resolves under v2
  A6.1c  n1_preflight: a reused file NOT in the manifest STOPS with 'N1 grid not in manifest'; one in it passes; an
         absent one is recorded as 'build'
  A6.2   plant_caught (Reading A): both detectors within 3 SE -> not caught; one outside -> caught; the tuning plant
         record -> caught (as graded at 3d83c19); `coh2t_c11true.py valid` on a not-caught plant: refused in real
         mode, STUB line with T2_STUB_NOCOMMIT
  A6.3   lock_seed: the commit that ADDED the lock file -> its seed; a later commit holding the file -> refused; a lock
         file with the wrong p or GPS, or added twice -> refused. table_check (b'): the stub table passes; planted -
         one row's seed differs, table bytes changed after seed.json, seed.json seed wrong, seed.json naming a
         non-adding commit - each refused; the real lock path passes
  A6.2b  the STUB bypass cannot fire when SET != fresh_stub, even with T2_STUB_NOCOMMIT=1
  A6.6   code_moved: a code change after the lock commit is listed; a change under the fresh root is not
  A6.8   t2_fresh refuses an inherited COH2T_OUTDIR / COH2T_FULL_OUT / COH2T_BOXES
Review round 1 (the Bridge's GO 2026-12-02; each case can fail, and the M1 cases show both halves):
  M1     the fetch STAGE PAUSEd leaves NO fetch done marker (fetch.py exits 0 on PAUSE); the re-launch completes and
         writes it. oracle_snr's step with a segment missing: no csv, NO marker; completed: csv + marker
  M2     a K1 plan write killed half-way leaves no plan file (atomic), and the next make_plan writes a parsing one
  m3     plant_caught on a NaN mean, a NaN SE or SE = 0 -> NOT caught (fails closed)
  m5     code_moved: a git error raises; a code file renamed into the fresh root is listed; untracked and ignored
         .py / .sh are listed, state/ and non-code untracked files are not
  m6     a child process is refused when code or the venv moved mid-stage
  (a)    a fresh stage without LAUNCH_HASH, or naming another commit, is refused; (e) a venv differing from the lock's
         venv_sha256 is refused at the stage start
  (b)    inject's data check: clean units pass; a changed byte, a missing file, a missing unit each refused
  (c)    fg's K1 check, real mode: a committed gate reading FAIL is refused (the stub flag set or not), PASS passes;
         in the test stub with the flag a FAIL prints a STUB line and fg goes on; uncommitted refused
  (d)    coh2t_reduce.box_files never returns *.tmp.npz
  Q2     evaluate.read_triggers refuses a non-finite stat / time / var
Review round 2 (the Bridge's GO 2026-12-02):
  M1'    no tracked .py / .sh lies under any path code_moved excludes (the sandbox's deny list), so the exclusion
         cannot hide code; code_moved runs git with core.fsmonitor=false (in-profile test: t2_codemoved_sandbox_test)
  m2     a code move DURING a child: the step is refused after it, NO marker; a move before done(): no stage marker
  m6'    committed() / tracked_unchanged: a git error raises (it read as 'unchanged')
  m7     atomic_write: a crash before the rename leaves the old file intact; an empty or unparsable step marker and
         an empty .started each give a named STOP (resume) line, not a traceback
Review round 3 (the Bridge's rulings 2026-12-02); each shown to fail with its fix reverted:
  n3     a COMMITTED change after the lock to a path the sandbox denies (injections.csv) is listed; an uncommitted
         one is not (the work tree there cannot be stat'ed in the sandbox)
  n2     an untracked .py under an allowlisted dir inside the deny list is listed
  n5     every git call runs with LC_ALL=C
  n6     a step marker whose sha256 is not a dict, or whose at is not a string -> named STOP (resume)
  m-c    static: every git / git_ok call in code_moved and tracked_unchanged passes NO_FSMONITOR
  m-d    atomic_write issues F_FULLFSYNC on the file and the directory (fsync fallback when refused); write_box and
         the marker-recorded writers go through atomic_write (no bare os.replace left in them)
  n9     publish_y1 skips *.tmp.npz
Run at a clean HEAD: the stage cases launch t2_fresh.py, whose preamble refuses uncommitted code.
    T2_SET=fresh_stub T2_TEST=1 primordial_blackhole_search/.venv/bin/python tools/t2_a6_test.py"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BM = Path(__file__).resolve().parent.parent / "primordial_blackhole_search" / "benchmark"
sys.path.insert(0, str(BM))
assert os.environ.get("T2_SET") == "fresh_stub" and os.environ.get("T2_TEST") == "1", "run in the test stub"
import numpy as np  # noqa: E402
import dataset as DS  # noqa: E402
import coh2t_drive as D  # noqa: E402
import coh2t_c11true as C11  # noqa: E402
import injections as I  # noqa: E402
import t2_grids as G  # noqa: E402
import t2_lock as LK  # noqa: E402

assert not DS.ROOT.exists(), f"{DS.ROOT} exists (another stub run?): refusing to touch it"
N1_TID = 13                       # the tuning N1 box (results/coh2t/N1.json: tid 13), the one O3b will almost surely use
res, ok = [], True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    res.append(dict(case=name, passed=bool(cond), detail=str(detail)[:200]))
    print(f"{'ok  ' if cond else 'FAIL'} {name} {str(detail)[:160]}", flush=True)


def raises(f, want):
    try:
        f()
    except (AssertionError, RuntimeError, SystemExit) as e:
        return want in str(e), str(e)
    return False, "did not raise"


def sh(cwd, *a):
    return subprocess.run(a, cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


try:
    DS.ROOT.mkdir(parents=True)
    segs = [1256665088 + 4096 * 50 * i for i in range(24)]
    DS.MANIFEST.write_text(json.dumps(dict(test=segs, dev=[])))
    # ---------------- A6.1a static check
    miss = G.check()
    check("A6.1a v2 manifest covers every reusable tuning grid", miss == [],
          f"{len(list(DS.TUNING_GRIDS.glob('L*_tid*.npz')))} files, misses {miss}")
    miss1 = G.check(manifest=DS.GRID_MANIFEST_V1)
    check("A6.1a the old v1 manifest misses exactly the 4 L384 files (the blocker)",
          sorted(m["file"] for m in miss1) == [f"L384_tid{t:04d}.npz" for t in (13, 290, 1410, 2489)], miss1)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        v2 = json.loads(DS.GRID_MANIFEST.read_text())
        keep = sorted(v2["sha256"])[:3]
        for n in keep:
            shutil.copyfile(DS.TUNING_GRIDS / n, td / n)
        man = td / "m.json"
        man.write_text(json.dumps(dict(sha256={n: v2["sha256"][n] for n in keep})))
        check("A6.1a control: a clean copy passes", G.check(td, man) == [])
        shutil.copyfile(td / keep[0], td / "L384_tid9999.npz")
        m = G.check(td, man)
        check("A6.1a planted miss: an unlisted file is caught", [x["file"] for x in m] == ["L384_tid9999.npz"], m)
        (td / "L384_tid9999.npz").unlink()
        with open(td / keep[1], "ab") as f:
            f.write(b"\0")
        m = G.check(td, man)
        check("A6.1a planted miss: an altered file is caught", m == [dict(file=keep[1], why="sha256 differs")], m)
    # ---------------- A6.1b the N1 grid under v1 and v2
    f13 = DS.TUNING_GRIDS / f"L384_tid{N1_TID:04d}.npz"
    DS._GRID_SHA = json.loads(DS.GRID_MANIFEST_V1.read_text())["sha256"]
    hit, msg = raises(lambda: DS.check_grid(f13), "!= manifest")
    check("A6.1b v1: the tuning N1 grid raises (what O3b's fg stage would have hit)", hit, msg)
    DS._GRID_SHA = None
    hit, msg = raises(lambda: DS.check_grid(f13), "!= manifest")
    check("A6.1b v2: the tuning N1 grid resolves", not hit and msg == "did not raise", msg)
    # ---------------- A6.1c n1_preflight, on a hand-built plan (tid 13 is the lightest box with a q range)
    import y1_bank as Y1
    mcs = [float(m) for m in Y1.bd.bank_mcs(Y1.SPACING)]      # the full bank (Y1.MCS is stub-capped here)
    cands = [dict(kind="bg", valid=True, tid=t, n=i) for i, t in enumerate((5, N1_TID, 40))]
    D.load_plan = lambda: dict(candidates=cands, mcs=mcs)
    sel = D.n1_candidate(D.load_plan())["tid"]
    check("A6.1c n1_candidate picks tid 13 from {5, 13, 40} (5 has no q range)", sel == N1_TID, sel)
    out = DS.STATE / "t2_fresh" / "n1_preflight.json"
    real_tg = DS.TUNING_GRIDS
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        shutil.copyfile(f13, td / f13.name)
        DS.TUNING_GRIDS = td
        bad = td / "m.json"
        bad.write_text(json.dumps(dict(sha256={})))
        DS.GRID_MANIFEST, DS._GRID_SHA = bad, None
        hit, msg = raises(D.n1_preflight, "N1 grid not in manifest")
        rec = json.loads(out.read_text()) if out.exists() else {}
        check("A6.1c planted miss: reused file not in manifest STOPS", hit and rec.get("passed") is False, msg)
        out.unlink(missing_ok=True)
        DS.GRID_MANIFEST, DS._GRID_SHA = DS.B / "t2_grid_manifest_v2.json", None
        hit, msg = raises(D.n1_preflight, "STOP")
        rec = json.loads(out.read_text())
        check("A6.1c reused file in the manifest passes", not hit and rec["passed"] and rec["source"] == "reuse", rec)
        out.unlink()
        (td / f13.name).unlink()
        D.n1_preflight()
        rec = json.loads(out.read_text())
        check("A6.1c absent file is recorded as built at N1", rec["passed"] and rec["source"] == "build", rec)
        out.unlink()
    DS.TUNING_GRIDS = real_tg
    # ---------------- A6.2 Reading A
    rec = lambda h, l: dict(mode="plant", H1_true=dict(within_3se=h, mean=31.7, se=0.63),
                            L1_true=dict(within_3se=l, mean=32.6, se=0.62))
    check("A6.2 both within 3 SE -> NOT caught", C11.plant_caught(rec(True, True)) is False)
    check("A6.2 L1 outside -> caught (Reading A)", C11.plant_caught(rec(True, False)) is True)
    check("A6.2 H1 outside -> caught", C11.plant_caught(rec(False, True)) is True)
    T2 = DS.RESULTS / "coh2t" / "t2"
    T2.mkdir(parents=True, exist_ok=True)
    (T2 / "c11true_plant.json").write_text(json.dumps(dict(rec(True, True), H1_true=dict(within_3se=True, z=1.0, mean=30.6, se=0.6),
                                                           L1_true=dict(within_3se=True, z=2.0, mean=31.2, se=0.6))))
    env = {k: v for k, v in os.environ.items() if k != "T2_STUB_NOCOMMIT"}
    r = subprocess.run([sys.executable, "-u", str(BM / "coh2t_c11true.py"), "valid"], cwd=BM.parent, env=env,
                       capture_output=True, text=True)
    check("A6.2 valid on a missed plant, real mode: STOP", r.returncode != 0 and "plant was NOT caught" in r.stderr and
          not (T2 / "c11true_valid.json").exists(), (r.stdout + r.stderr).strip().splitlines()[-1][-150:])
    r = subprocess.run([sys.executable, "-u", str(BM / "coh2t_c11true.py"), "valid"], cwd=BM.parent,
                       env=dict(env, T2_STUB_NOCOMMIT="1"), capture_output=True, text=True)
    check("A6.2 valid on a missed plant, stub flag: STUB line, past the check", "STUB: plant not caught" in r.stdout,
          (r.stdout + r.stderr).strip().splitlines()[-1][-150:])
    real_set = DS.SET                                    # the bypass needs SET == fresh_stub, whatever the flag says
    os.environ["T2_STUB_NOCOMMIT"] = "1"
    DS.SET = "fresh_o3b"
    hit, msg = raises(lambda: C11.main("valid"), "plant was NOT caught")
    DS.SET = real_set
    os.environ.pop("T2_STUB_NOCOMMIT")
    check("A6.2 the STUB bypass cannot fire when SET != fresh_stub (flag set, SET fresh_o3b): STOP", hit, msg)
    # ---------------- A6.3 (b') table_check, stub lock
    I.table("stub")
    rec0 = I.table_check()
    check("A6.3 stub table: seed column constant 1, sha256 in seed.json, check passes",
          rec0["seed"] == 1 and rec0["lock"] == "stub", rec0)
    good_tab, good_seed = I.TABLE.read_bytes(), I.SEED_JSON.read_text()

    def planted(name, mutate, want):
        mutate()
        hit, msg = raises(I.table_check, want)
        I.TABLE.write_bytes(good_tab)
        I.SEED_JSON.write_text(good_seed)
        check(f"A6.3 planted: {name}", hit, msg)
    lines = good_tab.decode().splitlines(keepends=True)
    one_row = lambda: I.TABLE.write_bytes(("".join(lines[:5]) + lines[5].rstrip("\r\n").rsplit(",", 1)[0] + ",2\r\n"
                                           + "".join(lines[6:])).encode())
    planted("one row with a different seed (table re-hashed into seed.json)",
            lambda: (one_row(), I.SEED_JSON.write_text(json.dumps(dict(json.loads(good_seed), table_sha256=__import__(
                "hashlib").sha256(I.TABLE.read_bytes()).hexdigest())))), "not constant")
    planted("table bytes changed after seed.json", one_row, "does not hash")
    planted("seed.json seed != int(h[:8], 16)",
            lambda: I.SEED_JSON.write_text(json.dumps(dict(json.loads(good_seed), seed=7))), "!= int(h[:8], 16)")
    # ---------------- A6.3 / A6.6 in a throwaway repository
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        sh(td, "git", "init", "-q")
        sh(td, "git", "config", "user.email", "t2-test@localhost")
        sh(td, "git", "config", "user.name", "t2 test")
        (td / "tools").mkdir()
        (td / "tools" / "x.py").write_text("a = 1\n")
        sh(td, "git", "add", ".")
        sh(td, "git", "commit", "-qm", "base")
        (td / "reports").mkdir()
        (td / "reports" / "stepT2_lock.json").write_text(json.dumps(dict(p=16, l_max=128, gps=segs)))
        sh(td, "git", "add", ".")
        sh(td, "git", "commit", "-qm", "lock")
        h_lock = sh(td, "git", "rev-parse", "HEAD")
        LK.REPO = td
        os.environ.pop("T2_STUB_LOCK", None)
        check("A6.6 code unchanged since the lock commit -> empty", LK.code_moved(h_lock) == [])
        root_rel = os.path.relpath(DS.ROOT, DS.B.parent.parent)
        (td / root_rel).mkdir(parents=True)
        (td / root_rel / "manifest.json").write_text("{}")
        (td / "notes.md").write_text("x")
        sh(td, "git", "add", ".")
        sh(td, "git", "commit", "-qm", "registered non-code move")
        h_later = sh(td, "git", "rev-parse", "HEAD")
        check("A6.6 a commit under the fresh root and outside the code dirs is not a code move",
              LK.code_moved(h_lock) == [], LK.code_moved(h_lock))
        check("A6.3 lock_commit = the commit that ADDED the lock file", LK.lock_commit() == h_lock, LK.lock_commit())
        check("A6.3 lock_seed(adding commit) -> int(h[:8], 16)", I.lock_seed(h_lock) == int(h_lock[:8], 16))
        hit, msg = raises(lambda: I.lock_seed(h_later), "is not the commit that added")
        check("A6.3 lock_seed(a later commit that holds the file) refused", hit, msg)
        I.SEED_JSON.write_text(json.dumps(dict(json.loads(good_seed), lock=h_lock, seed=int(h_lock[:8], 16))))
        tab = good_tab.decode().replace(",1\r\n", f",{int(h_lock[:8], 16)}\r\n").encode()
        I.TABLE.write_bytes(tab)
        I.SEED_JSON.write_text(json.dumps(dict(json.loads(I.SEED_JSON.read_text()),
                                               table_sha256=__import__("hashlib").sha256(tab).hexdigest())))
        hit, msg = raises(I.table_check, "A6.3")
        check("A6.3 table_check, real lock path: h = the adding commit, seed column = int(h[:8], 16) -> passes", not hit, msg)
        I.SEED_JSON.write_text(json.dumps(dict(json.loads(I.SEED_JSON.read_text()), lock=h_later)))
        hit, msg = raises(I.table_check, "is not the lock-adding commit")
        check("A6.3 planted: seed.json names a later (non-adding) commit -> refused", hit, msg)
        I.TABLE.write_bytes(good_tab)
        I.SEED_JSON.write_text(good_seed)
        (td / "tools" / "x.py").write_text("a = 2\n")
        check("A6.6 an uncommitted code change is listed", LK.code_moved(h_lock) == ["tools/x.py"], LK.code_moved(h_lock))
        sh(td, "git", "commit", "-qam", "code change")
        check("A6.6 a committed code change after the lock is listed", LK.code_moved(h_lock) == ["tools/x.py"])
        hit, msg = raises(lambda: LK.code_moved("0" * 40), "failed (rc")
        check("m5 a git error raises (it used to read as 'nothing moved')", hit, msg)
        (td / "tools" / "y.py").write_text("b = 1\n")
        sh(td, "git", "add", ".")
        sh(td, "git", "commit", "-qm", "y")
        h_y = sh(td, "git", "rev-parse", "HEAD")
        sh(td, "git", "mv", "tools/y.py", f"{root_rel}/y.py")
        sh(td, "git", "commit", "-qm", "move y into the fresh root")
        check("m5 a code file renamed into the fresh root is listed (its old path)", "tools/y.py" in LK.code_moved(h_y),
              LK.code_moved(h_y))
        h_now = sh(td, "git", "rev-parse", "HEAD")
        (td / ".gitignore").write_text("ign.py\n")
        (td / "tools" / "new.py").write_text("")
        (td / "tools" / "ign.py").write_text("")
        (td / "tools" / "state").mkdir()
        (td / "tools" / "state" / "s.py").write_text("")
        (td / "tools" / "d.npz").write_text("")
        got = LK.code_moved(h_now)
        check("m5 untracked and ignored code listed, under a state/ dir too (83d7620: only the sandbox's deny list is "
              "excluded); non-code untracked not", got == ["tools/ign.py", "tools/new.py", "tools/state/s.py"], got)
        # review 3 n3 / n2: a deny list and allowlist planted in the throwaway repo
        bm = td / "primordial_blackhole_search" / "benchmark"
        (bm / "state" / "grids").mkdir(parents=True)
        (bm / "injections.csv").write_text("a\n")
        (bm / "state" / "keep.txt").write_text("k\n")
        sh(td, "git", "add", "primordial_blackhole_search")
        sh(td, "git", "commit", "-qm", "tuning files")
        h_tun = sh(td, "git", "rev-parse", "HEAD")
        real_ex, real_al = LK.sandbox_excluded, LK.sandbox_allowed
        LK.sandbox_excluded = lambda: ["primordial_blackhole_search/benchmark/injections.csv",
                                       "primordial_blackhole_search/benchmark/state"]
        LK.sandbox_allowed = lambda: ["primordial_blackhole_search/benchmark/state/grids"]
        try:
            (bm / "injections.csv").write_text("b\n")
            got = LK.code_moved(h_tun)
            check("n3 an UNCOMMITTED change to a denied path is not listed (its work tree cannot be stat'ed)",
                  "primordial_blackhole_search/benchmark/injections.csv" not in got, got)
            sh(td, "git", "commit", "-qam", "tuning edit after the lock")
            got = LK.code_moved(h_tun)
            check("n3 a COMMITTED change to a denied path after the lock is listed (tree to tree, full code dirs)",
                  "primordial_blackhole_search/benchmark/injections.csv" in got, got)
            (bm / "state" / "grids" / "g.py").write_text("")
            (bm / "state" / "x.py").write_text("")
            got = LK.code_moved(h_tun)
            check("n2 an untracked .py under an allowlisted dir is listed; one elsewhere in the deny list is not",
                  "primordial_blackhole_search/benchmark/state/grids/g.py" in got
                  and "primordial_blackhole_search/benchmark/state/x.py" not in got, got)
        finally:
            LK.sandbox_excluded, LK.sandbox_allowed = real_ex, real_al
    def lock_repo(*locks):
        """A throwaway repo whose commits each write reports/stepT2_lock.json (None = delete it); returns its path."""
        td = Path(tempfile.mkdtemp())
        sh(td, "git", "init", "-q")
        sh(td, "git", "config", "user.email", "t2-test@localhost")
        sh(td, "git", "config", "user.name", "t2 test")
        (td / "reports").mkdir()
        for k, lock in enumerate(locks):
            f = td / "reports" / "stepT2_lock.json"
            if lock is None:
                sh(td, "git", "rm", "-q", str(f.relative_to(td)))
            else:
                f.parent.mkdir(exist_ok=True)
                f.write_text(json.dumps(lock))
                sh(td, "git", "add", ".")
            sh(td, "git", "commit", "-qm", f"c{k}")
        return td
    for name, locks, want in (
            ("wrong p", [dict(p=8, l_max=128, gps=segs)], "p/l_max"),
            ("wrong GPS", [dict(p=16, l_max=128, gps=segs[::-1])], "GPS differ"),
            ("added twice (ambiguous)", [dict(p=16, l_max=128, gps=segs), None, dict(p=16, l_max=128, gps=segs)],
             "need exactly 1")):
        LK.REPO = lock_repo(*locks)
        h = sh(LK.REPO, "git", "rev-parse", "HEAD")
        hit, msg = raises(lambda: I.lock_seed(h), want)
        check(f"A6.3 lock file {name} refused", hit, msg)
        shutil.rmtree(LK.REPO)
    LK.REPO = DS.B.parent.parent
    # ---------------- A6.8 inherited output-path overrides
    for v in ("COH2T_OUTDIR", "COH2T_FULL_OUT", "COH2T_BOXES"):
        r = subprocess.run([sys.executable, "-u", str(BM / "t2_fresh.py"), "init"], cwd=BM.parent,
                           env=dict(os.environ, **{v: "/tmp/x"}), capture_output=True, text=True)
        check(f"A6.8 inherited {v} refused", r.returncode != 0 and "REFUSED" in r.stderr and v in r.stderr,
              (r.stdout + r.stderr).strip().splitlines()[-1][-150:])
    # ---------------- review round 1 (the Bridge's GO 2026-12-02)
    import t2_fresh as TF
    import coh2t_k1mt as K
    import coh2t_reduce as RD
    import evaluate as E
    HEAD = sh(DS.B.parent.parent, "git", "rev-parse", "HEAD")
    VENV = LK.venv_sha256()
    os.environ.update(T2_STUB_LOCK=HEAD, T2_STUB_VENV=VENV)
    MK = DS.STATE / "t2_fresh"
    # m3
    nan = float("nan")
    for name, h1 in (("NaN mean", dict(within_3se=False, mean=nan, se=0.6)), ("NaN SE", dict(within_3se=False, mean=40.0, se=nan)),
                     ("SE = 0", dict(within_3se=False, mean=40.0, se=0.0))):
        r_ = dict(mode="plant", H1_true=h1, L1_true=dict(within_3se=True, mean=30.1, se=0.6))
        check(f"m3 plant_caught with {name} -> NOT caught (the old rule called it caught)", C11.plant_caught(r_) is False)
    # Q2
    trig = DS.ROOT / "trig.csv"
    trig.write_text("time,stat,var\n1.0,8.0,1.0\n2.0,9.0,1.0\n")
    check("Q2 read_triggers: a finite file reads", len(E.read_triggers(trig)) >= 1)
    for col, row in (("stat", "3.0,nan,1.0"), ("time", "nan,7.0,1.0"), ("stat", "4.0,inf,1.0")):
        trig.write_text(f"time,stat,var\n1.0,8.0,1.0\n{row}\n")
        try:
            E.read_triggers(trig)
            hit, msg = False, "did not raise"
        except ValueError as e:
            hit, msg = "non-finite" in str(e), str(e)
        check(f"Q2 read_triggers refuses a non-finite {col} ({row})", hit, msg)
    trig.unlink()
    # (d)
    bd = RD.OUT / "L128"
    bd.mkdir(parents=True, exist_ok=True)
    for n in ("box_0001_bg.npz", "box_0002_bg.tmp.npz", "box_0003_bg.npz.tmp"):
        (bd / n).write_text("")
    got = [Path(f).name for f in RD.box_files(128)]
    check("(d) box_files skips *.tmp.npz", got == ["box_0001_bg.npz"], got)
    shutil.rmtree(bd)
    # M2
    K.build, K.twins_all = (lambda r, tw: ([], [])), (lambda: [])
    real_replace = os.replace

    def crash(*a, **k):
        raise OSError("simulated power loss before the rename")
    os.replace = crash
    try:
        K.make_plan(7)
        hit = False
    except OSError:
        hit = True
    finally:
        os.replace = real_replace
    for t in K.plan_path(7).parent.glob("*.tmp"):
        t.unlink()
    check("M2 a K1 plan write killed half-way leaves no plan file", hit and not K.plan_path(7).exists(),
          f"raised {hit}, plan exists {K.plan_path(7).exists()}")
    K.make_plan(7)
    check("M2 the next make_plan writes a plan that parses", json.loads(K.plan_path(7).read_text())["r"] == 7)
    # m6
    TF.LOCK_H, TF.STAGE = HEAD, "fg"
    real_cm, real_vs = LK.code_moved, LK.venv_sha256
    LK.code_moved = lambda h: ["tools/x.py"]
    hit, msg = raises(lambda: TF.run(BM / "t2_lock.py", "venv"), "REFUSED")
    check("m6 a child is refused when code moved mid-stage", hit and "tools/x.py" in msg, msg)
    LK.code_moved = real_cm
    LK.venv_sha256 = lambda: "0" * 64
    hit, msg = raises(lambda: TF.run(BM / "t2_lock.py", "venv"), "venv package list")
    check("m6 a child is refused when the venv moved mid-stage", hit, msg)
    LK.venv_sha256 = real_vs
    hit, msg = raises(lambda: TF.run(BM / "t2_lock.py", "venv"), "REFUSED")
    check("m6 control: unchanged code and venv -> the child runs", not hit, msg)
    # (c)
    T2.mkdir(parents=True, exist_ok=True)
    real_committed, real_set = TF.committed, DS.SET
    TF.committed, DS.SET = (lambda p: True), "fresh_o3b"                # real mode, gate committed
    os.environ["T2_STUB_NOCOMMIT"] = "1"                                 # the stub flag must not matter outside the stub
    for passed, want in ((False, "K1 gate FAILED"), (True, None)):
        (T2 / "k1mt_gate.json").write_text(json.dumps(dict(gate_p16=dict(passed=passed))))
        hit, msg = raises(TF.require_k1_pass, want or "@@")
        check(f"(c) fg K1 check, real mode (flag set), committed gate passed={passed}",
              hit if want else msg == "did not raise", msg)
    TF.committed, DS.SET = real_committed, real_set
    (T2 / "k1mt_gate.json").write_text(json.dumps(dict(gate_p16=dict(passed=False))))
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        hit, msg = raises(TF.require_k1_pass, "@@")
    check("(c) fg K1 check, test stub with the flag, gate FAILED -> STUB line, fg goes on",
          msg == "did not raise" and "STUB: the K1 gate failed" in buf.getvalue(), buf.getvalue()[-150:])
    os.environ.pop("T2_STUB_NOCOMMIT")
    hit, msg = raises(TF.require_k1_pass, "commit the fresh K1 gate first")
    check("(c) fg K1 check, gate not committed -> refused", hit, msg)
    (T2 / "k1mt_gate.json").unlink()
    # (b)
    g0 = segs[0]
    DS.DATA.mkdir(parents=True, exist_ok=True)
    units = {}
    for d in ("H1", "L1"):
        f = DS.DATA / f"{d}_{g0}.npy"
        np.save(f, np.arange(16, dtype=np.float32))
        units[f"{d}_{g0}"] = dict(npy_sha256=__import__("hashlib").sha256(f.read_bytes()).hexdigest())
    man_saved = DS.MANIFEST.read_text()
    DS.MANIFEST.write_text(json.dumps(dict(test=[g0], dev=[], sha256=units)))
    hit, msg = raises(TF.verify_data, "@@")
    check("(b) inject data check: clean units pass", msg == "did not raise", msg)
    f = DS.DATA / f"L1_{g0}.npy"
    good = f.read_bytes()
    f.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
    hit, msg = raises(TF.verify_data, "strain differs")
    check("(b) a changed byte is refused", hit and f"L1_{g0}" in msg, msg)
    f.unlink()
    hit, msg = raises(TF.verify_data, "strain differs")
    check("(b) a missing file is refused", hit, msg)
    f.write_bytes(good)
    DS.MANIFEST.write_text(json.dumps(dict(test=[g0], dev=[], sha256={k: v for k, v in units.items() if k.startswith("H1")})))
    hit, msg = raises(TF.verify_data, "manifest sha256 units")
    check("(b) a unit missing from the manifest is refused", hit, msg)
    DS.MANIFEST.write_text(man_saved)
    shutil.rmtree(DS.DATA)
    # M1, oracle_snr (in-process step, the real oracle_snr.py as the child)
    TF.STAGE, TF._SEEN = "fg", set()
    import csv as _csv
    with open(I.TABLE) as f:
        trows = list(_csv.DictReader(f))
    tag = __import__("hashlib").sha256(I.TABLE.read_bytes()).hexdigest()
    ck = DS.STATE / "oracle"
    ck.mkdir(parents=True, exist_ok=True)
    for g in segs:
        if g != segs[-1]:
            (ck / f"{g}.json").write_text(json.dumps(dict(table_sha256=tag, **{r["id"]: dict(H1=1.0, L1=1.0, net=1.4142)
                                                                              for r in trows if int(r["segment"]) == g})))
    omk = TF.marker("oracle_snr.py")
    hit, msg = raises(TF.oracle_step, "oracle_snr.csv not written")
    check("M1 oracle_snr with a segment missing: no csv, NO done marker", hit and not omk.exists()
          and not (DS.RESULTS / "oracle_snr.csv").exists(), msg)
    (ck / f"{segs[-1]}.json").write_text(json.dumps(dict(table_sha256=tag, **{r["id"]: dict(H1=1.0, L1=1.0, net=1.4142)
                                                                         for r in trows if int(r["segment"]) == segs[-1]})))
    TF._SEEN = set()
    hit, msg = raises(TF.oracle_step, "@@")
    n_csv = sum(1 for _ in _csv.DictReader(open(DS.RESULTS / "oracle_snr.csv"))) if (DS.RESULTS / "oracle_snr.csv").exists() else 0
    check("M1 oracle_snr completed: csv with every row, done marker written", msg == "did not raise" and omk.exists()
          and n_csv == len(trows), f"{msg}; marker {omk.exists()}; rows {n_csv}/{len(trows)}")
    # M1 fetch stage, (a), (e): t2_fresh.py launched as a stage
    DS.MANIFEST.write_text(json.dumps(dict(test=[g0], dev=[], sha256={})))
    MK.mkdir(parents=True, exist_ok=True)
    (MK / "init").write_text("2026-12-02 00:00:00")
    env0 = dict(os.environ, LAUNCH_HASH=HEAD)

    def stage(env):
        r = subprocess.run([sys.executable, "-u", str(BM / "t2_fresh.py"), "fetch"], cwd=BM.parent, env=env,
                           capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr
    for name, env, want in (("without LAUNCH_HASH", {k: v for k, v in env0.items() if k != "LAUNCH_HASH"}, "LAUNCH_HASH"),
                            ("naming another commit", dict(env0, LAUNCH_HASH="0000000"), "LAUNCH_HASH"),
                            ("with a venv differing from the lock's", dict(env0, T2_STUB_VENV="0" * 64), "venv package list")):
        rc, out = stage(env)
        check(f"(a)/(e) a fresh stage {name} is refused", rc != 0 and "REFUSED" in out and want in out
              and not (MK / "fetch.started").exists(), out.strip().splitlines()[-1][-150:])
    fmk = MK / "steps" / "fetch" / "fetch.py__fetch.json"
    pause = DS.STATE / "PAUSE"
    pause.write_text("")
    rc, out = stage(env0)
    check("M1 fetch stage PAUSEd: fetch.py exits 0, the stage fails its check, NO fetch done marker",
          rc != 0 and "PAUSE flag present" in out and "fetch incomplete" in out and not fmk.exists()
          and not (MK / "fetch").exists(), out.strip().splitlines()[-1][-150:])
    pause.unlink()
    DS.MANIFEST.write_text(json.dumps(dict(test=[g0], dev=[], sha256=units)))   # as if the re-launch fetched both units
    rc, out = stage(env0)
    check("M1 fetch stage re-launched: completes, writes the step marker and the stage done marker",
          rc == 0 and "RESUME stage fetch" in out and fmk.exists() and (MK / "fetch").exists(),
          out.strip().splitlines()[-1][-150:])
    # ---------------- review round 2 (the Bridge's GO 2026-12-02)
    under = [f for f in sh(DS.B.parent.parent, "git", "ls-files", "--", *LK.sandbox_excluded()).splitlines()
             if f.endswith(LK.CODE_SUFFIX)]
    check("M1' no tracked .py / .sh under any path code_moved excludes (the sandbox deny list)", under == [],
          f"{len(LK.sandbox_excluded())} excluded paths; code files under them: {under[:5]}")
    check("M1' code_moved runs git with core.fsmonitor=false", LK.NO_FSMONITOR == ("-c", "core.fsmonitor=false"))
    import ast
    tree = ast.parse((BM / "t2_lock.py").read_text())
    calls, bare = 0, []
    for fn in (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("code_moved", "tracked_unchanged")):
        for c in (n for n in ast.walk(fn) if isinstance(n, ast.Call) and getattr(n.func, "id", None) in ("git", "git_ok")):
            calls += 1
            a0 = c.args[0] if c.args else None
            if not (isinstance(a0, ast.Starred) and getattr(a0.value, "id", None) == "NO_FSMONITOR"):
                bare.append(f"{fn.name}:{c.lineno}")
    check("m-c static: every git / git_ok call in code_moved and tracked_unchanged passes *NO_FSMONITOR first",
          calls >= 4 and bare == [], f"{calls} calls; without it: {bare}")
    seen = []
    real_run = LK.subprocess.run
    LK.subprocess.run = lambda *a, **k: (seen.append(k.get("env")), real_run(*a, **k))[1]
    try:
        LK.git("rev-parse", "HEAD")
    finally:
        LK.subprocess.run = real_run
    check("n5 git runs with LC_ALL=C (tracked_unchanged reads git's English text)",
          bool(seen) and (seen[0] or {}).get("LC_ALL") == "C", [(e or {}).get("LC_ALL") for e in seen])
    # m2: recheck after the child
    TF.LOCK_H, TF.STAGE, TF._SEEN = HEAD, "fg", set()
    calls = []

    def moves_during(h):
        calls.append(h)
        return [] if len(calls) == 1 else ["tools/x.py"]                  # clean before the child, moved after it
    LK.code_moved = moves_during
    mk2 = TF.marker("t2_lock.py venv")
    hit, msg = raises(lambda: TF.step(BM / "t2_lock.py", "venv"), "REFUSED")
    LK.code_moved = real_cm
    check("m2 code moved DURING a child: refused after it, NO step marker", hit and len(calls) == 2 and not mk2.exists(),
          f"{msg}; checks {len(calls)}; marker {mk2.exists()}")
    LK.code_moved = lambda h: ["tools/x.py"]
    hit, msg = raises(lambda: TF.done("fg"), "REFUSED")
    LK.code_moved = real_cm
    check("m2 code moved before done(): no stage done marker", hit and not (MK / "fg").exists(), msg)
    # m6': git errors in committed()
    real_git = LK.git
    LK.git = lambda *a: subprocess.CompletedProcess(a, 128, "", "fatal: simulated")
    os.environ.pop("T2_STUB_NOCOMMIT", None)
    hit, msg = raises(lambda: TF.committed(DS.MANIFEST), "failed (rc 128)")
    LK.git = real_git
    check("m6' committed(): a git error raises (it read as 'unchanged')", hit, msg)
    # m7: atomic_write, STOP lines
    tgt = DS.ROOT / "aw.json"
    DS.atomic_write(tgt, "old")
    os.replace = crash
    try:
        DS.atomic_write(tgt, "new")
        hit = False
    except OSError:
        hit = True
    finally:
        os.replace = real_replace
    check("m7 atomic_write: a crash before the rename leaves the old file intact", hit and tgt.read_text() == "old")
    for t in DS.ROOT.glob("aw.json.tmp"):
        t.unlink()
    tgt.unlink()
    TF.STAGE, TF._SEEN = "y1bg", set()
    (MK / "y1bg.started").write_text("")
    hit, msg = raises(lambda: TF.started_at("y1bg"), "STOP (resume)")
    check("m7 an empty .started -> named STOP (resume), not a traceback", hit and "y1bg.started" in msg, msg)
    mk3 = TF.marker("t2_lock.py venv")
    mk3.parent.mkdir(parents=True, exist_ok=True)
    for bad in ("", "{not json"):
        mk3.write_text(bad)
        TF._SEEN = set()
        hit, msg = raises(lambda: TF.step(BM / "t2_lock.py", "venv"), "STOP (resume)")
        check(f"m7 a step marker {bad!r} -> named STOP (resume)", hit and "does not parse" in msg, msg)
    for bad in ('{"sha256": [], "at": "x"}', '{"sha256": {}, "at": 5}'):
        mk3.write_text(bad)
        TF._SEEN = set()
        try:
            hit, msg = raises(lambda: TF.step(BM / "t2_lock.py", "venv"), "STOP (resume)")
        except Exception as e:  # noqa: BLE001  (the pre-fix behaviour: a traceback, not a named STOP)
            hit, msg = False, f"{type(e).__name__}: {e}"
        check(f"n6 a wrong-typed step marker {bad} -> named STOP (resume)", hit and "does not parse" in msg, msg)
    mk3.unlink()
    # review 3 m-d: F_FULLFSYNC on the file and the directory, fsync fallback; writers routed
    import fcntl
    fc, fs = [], []
    real_fcntl, real_fsync = fcntl.fcntl, os.fsync
    fcntl.fcntl = lambda fd, op, *a: (fc.append(op), real_fcntl(fd, op, *a))[1]
    os.fsync = lambda fd: (fs.append(fd), real_fsync(fd))[1]
    try:
        DS.atomic_write(DS.ROOT / "fs.json", "x")
        full = [op for op in fc if op == getattr(fcntl, "F_FULLFSYNC", None)]
        check("m-d atomic_write issues F_FULLFSYNC twice (file, directory), no plain fsync needed",
              len(full) == 2 and not fs, f"F_FULLFSYNC {len(full)}, fsync {len(fs)}")
        fc.clear()
        fs.clear()                    # count the fallback's own fsync calls only

        def refuse(fd, op, *a):
            raise OSError(45, "simulated: F_FULLFSYNC not supported")
        fcntl.fcntl = refuse
        try:
            DS.atomic_write(DS.ROOT / "fs.json", "y")
            err = ""
        except OSError as e:          # no fallback: the refusal escapes and the write fails
            err = f"{type(e).__name__}: {e}"
        check("m-d F_FULLFSYNC refused -> os.fsync fallback on file and directory",
              not err and len(fs) == 2 and (DS.ROOT / "fs.json").read_text() == "y", err or f"fsync {len(fs)}")
    finally:
        fcntl.fcntl, os.fsync = real_fcntl, real_fsync
        (DS.ROOT / "fs.json").unlink(missing_ok=True)
    rec = []
    real_aw = DS.atomic_write
    DS.atomic_write = lambda path, data, tmp=None: (rec.append((Path(path).name, Path(tmp).name if tmp else None)),
                                                    real_aw(path, data, tmp))[1]
    try:
        bx = DS.ROOT / "box_0000_bg.npz"
        D.write_box(bx, dict(a=1), dict(x=np.arange(3.0)))
        z = np.load(bx)
        ok_box = json.loads(str(z["meta"])) == dict(a=1) and np.array_equal(z["x"], np.arange(3.0))
    finally:
        DS.atomic_write = real_aw
    check("m-d write_box goes through atomic_write (temp name <stem>.tmp.npz kept) and the box reads back",
          rec == [("box_0000_bg.npz", "box_0000_bg.tmp.npz")] and ok_box, rec)
    bx.unlink()
    import ast as _ast
    routed = {"coh2t_c11true.py": None, "injections.py": None, "oracle_snr.py": None, "fetch.py": "atomic_json",
              "realbg_cascade.py": "atomic_json", "coh2t_drive.py": ("atomic_json", "write_box"),
              "y1_bank.py": "submit_bg"}
    bare = []
    for f, fns in routed.items():
        t = _ast.parse((BM / f).read_text())
        scope = [t] if fns is None else [n for n in _ast.walk(t) if isinstance(n, _ast.FunctionDef)
                                          and n.name in ((fns,) if isinstance(fns, str) else fns)]
        assert fns is None or scope, f"{f}: {fns} not found"
        bare += [f"{f}:{c.lineno}" for sc in scope for c in _ast.walk(sc) if isinstance(c, _ast.Call)
                 and isinstance(c.func, _ast.Attribute) and c.func.attr == "replace"
                 and getattr(c.func.value, "id", None) == "os"]
    check("m-d no bare os.replace left in the marker-recorded writers (all through atomic_write)", bare == [], bare)
    # n9
    y1 = DS.STATE / "y1"
    y1.mkdir(parents=True, exist_ok=True)
    for n in ("noise_1.npz", "noise_2.tmp.npz"):
        (y1 / n).write_text("")
    TF.publish_y1("noise_*.npz")
    got = sorted(p.name for p in (DS.RESULTS / "y1_bins").glob("*"))
    check("n9 publish_y1 skips *.tmp.npz", got == ["noise_1.npz"], got)
finally:
    assert DS.ROOT.name == "fresh_stub" and DS.ROOT.parent == DS.B
    shutil.rmtree(DS.ROOT, ignore_errors=True)
print(f"{sum(r['passed'] for r in res)} passed, {sum(not r['passed'] for r in res)} failed (of {len(res)})")
sys.exit(0 if ok else 1)
