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
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import dataset as DS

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


def step(*args):
    t0 = time.time()
    log(f"START {' '.join(map(str, args))}")
    rc = subprocess.run([PY, "-u", *map(str, args)], env=ENV, cwd=B.parent).returncode
    log(f"{'DONE' if rc == 0 else 'FAILED'} rc={rc} in {(time.time() - t0) / 3600:.2f} h")
    if rc != 0:
        sys.exit(rc)


def left(kinds):
    return int(subprocess.run([PY, str(B / "coh2t_drive.py"), "remaining", L, kinds], env=ENV, cwd=B.parent,
                              capture_output=True, text=True, check=True).stdout.strip())


def run_kinds(kinds):
    n0, k = left(kinds), 0
    while (n := left(kinds)) > 0:
        step(B / "coh2t_drive.py", "run", L, kinds, RECYCLE)
        assert left(kinds) < n, f"{kinds}: a sub-run made no progress"
        k += 1
    log(f"{kinds}: all {n0} boxes done in {k} sub-runs")


def committed(path):
    """True if `path` is tracked and unchanged against HEAD. In the test stub only (T2_SET=fresh_stub, which dataset.py
    refuses without T2_TEST=1), T2_STUB_NOCOMMIT=1 stands in for the commit; fresh_o3b never reads it."""
    if DS.SET == "fresh_stub" and os.environ.get("T2_STUB_NOCOMMIT") == "1":
        return True
    rel = str(Path(path).resolve().relative_to(REPO))
    git = lambda *a: subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True)
    return git("ls-files", "--error-unmatch", rel).returncode == 0 and not git("diff", "--name-only", "HEAD", "--",
                                                                             rel).stdout.strip()


def publish_y1(pattern):
    """Y1's per-segment products into results/y1_bins/ (the drive's plan reads them there, as on the tuning set)."""
    dest = DS.RESULTS / "y1_bins"
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted((DS.STATE / "y1").glob(pattern)):
        shutil.copyfile(f, dest / f.name)
        n += 1
    assert n, f"no Y1 {pattern} to publish"
    log(f"published {n} Y1 {pattern} -> {dest}")


def done(stage):
    MARK.mkdir(parents=True, exist_ok=True)
    (MARK / stage).write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    log(f"STAGE {stage} DONE")


def segs():
    return DS.segments()


def main():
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
    if stage == "init":
        step(B / "fetch.py", "fresh_init")
    elif stage == "fetch":
        step(B / "fetch.py", "fetch")
        man = json.loads(DS.MANIFEST.read_text())
        assert len(man["sha256"]) == 2 * len(man["test"]), "fetch incomplete"
    elif stage == "inject":
        assert committed(DS.MANIFEST), "commit the fetched manifest (sha256) first: §1, before any Y0 / Y1 / S2 step"
        step(B / "injections.py", "table", "--lock", a[1])
    elif stage == "y1bg":                                                      # 6(a)
        step(B / "y1_bank.py", "noise")
        step(B / "y1_bank.py", "submit_bg")
        publish_y1("noise_*.npz")
    elif stage == "stage1bg":
        for g in segs():
            for det in ("H1", "L1"):
                if not (DS.STATE / "realbg" / f"gates_{det}_{g}.json").exists():
                    step(B / "realbg_cascade.py", "gates", det, g)
        step(B / "realbg_cascade.py", "caught_bg")
    elif stage == "s2bg":                                                      # 6(b): bg, twin, Allen (A2)
        step(B / "coh2t_drive.py", "plan_bg")
        step(B / "coh2t_drive.py", "prepseries")
        step(B / "coh2t_drive.py", "hashseries")
        step(B / "coh2t_drive.py", "vseries")
        run_kinds("bg,twin")
        run_kinds("allen_off,allen_on,allen_fail")
        step(B / "coh2t_reduce.py", "reduce", L)
        for mode in ("sizing", "plant", "valid"):
            step(B / "coh2t_c11true.py", mode)
    elif stage == "k1":                                                        # 6(c): before any fg (A2)
        step(B / "coh2t_drive.py", "dropseries")                               # disk (b): hash-recorded in s2bg
        step(B / "coh2t_k1mt.py", "size")
        rs = json.loads((DS.RESULTS / "coh2t" / "t2" / "k1mt_sizing.json").read_text())
        for r in range(rs["r"][0], rs["r"][1] + 1):
            step(B / "coh2t_k1mt.py", "loop", r)
        step(B / "coh2t_k1mt.py", "gate")
        for f in (DS.STATE / "coh2t" / "k1").glob("pyc_*.npy"):               # disk (b): the last FIR realisation
            f.unlink()
    elif stage == "fg":                                                        # 6(d)
        assert committed(DS.RESULTS / "coh2t" / "t2" / "k1mt_gate.json"), "commit the fresh K1 gate first (6c)"
        step(B / "oracle_snr.py")                                              # Y0
        step(B / "y1_fgdrive.py")                                              # Y1-fg
        step(B / "y1_bank.py", "submit")                                       # asserts the bg part (A3.4)
        publish_y1("fg_*.json")
        step(B / "realbg_cascade.py", "caught")                                # asserts the bg part (A3.4)
        step(B / "coh2t_drive.py", "plan_fg")                                  # append-only (A2)
        step(B / "coh2t_drive.py", "prepseries")                               # rebuilt, every hash checked
        run_kinds("fg,null,wrong")                                             # shortcut
        step(B / "coh2t_drive.py", "calib", L)                                 # C6, from the shortcut fg pass (A2)
        run_kinds("dec_sg,dec_train,dec_drift")                                # F2 shortcut
        step(B / "coh2t_drive.py", "n1")
        step(B / "coh2t_drive.py", "dropseries")                               # disk (b): the full path needs strain only
        step(B / "coh2t_full.py", "run", "fg,wrong")                           # full path (C-A, C-C)
        step(B / "coh2t_full.py", "run", "dec_sg,dec_train,dec_drift,sweep")   # F2 full path + drift sweep (A1.2)
        step(B / "coh2t_reduce.py", "reduce", L)
        step(B / "coh2t_full.py", "reduce")
        step(B / "coh2t_full.py", "evaluate")
    elif stage == "gates":
        step(B / "t2_verdict.py", "gates")
    elif stage == "verdict":
        step(B / "t2_verdict.py", "verdict")
    done(stage)


if __name__ == "__main__":
    main()
