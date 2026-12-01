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
    rec = lambda h, l: dict(mode="plant", H1_true=dict(within_3se=h), L1_true=dict(within_3se=l))
    check("A6.2 both within 3 SE -> NOT caught", C11.plant_caught(rec(True, True)) is False)
    check("A6.2 L1 outside -> caught (Reading A)", C11.plant_caught(rec(True, False)) is True)
    check("A6.2 H1 outside -> caught", C11.plant_caught(rec(False, True)) is True)
    T2 = DS.RESULTS / "coh2t" / "t2"
    T2.mkdir(parents=True, exist_ok=True)
    (T2 / "c11true_plant.json").write_text(json.dumps(dict(rec(True, True), H1_true=dict(within_3se=True, z=1.0),
                                                           L1_true=dict(within_3se=True, z=2.0))))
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
finally:
    assert DS.ROOT.name == "fresh_stub" and DS.ROOT.parent == DS.B
    shutil.rmtree(DS.ROOT, ignore_errors=True)
print(f"{sum(r['passed'] for r in res)} passed, {sum(not r['passed'] for r in res)} failed (of {len(res)})")
sys.exit(0 if ok else 1)
