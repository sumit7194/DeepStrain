#!/usr/bin/env python3
"""Tests of ops/t2_powerloss.py (T2 A6.13) in throwaway trees; no fresh-set data is touched. [model: Claude Opus 5.5]
    python3 -I ops/t2_powerloss_test.py [tool path]     (another tool path: the revert runs, each must FAIL here)"""
import ast
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

R = Path(__file__).resolve().parent.parent
TOOL = Path(sys.argv[1] if len(sys.argv) > 1 else R / "ops" / "t2_powerloss.py").resolve()
spec = importlib.util.spec_from_file_location("t2_powerloss", TOOL)
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
results = []


def ok(name, good, detail=""):
    results.append(bool(good))
    print(f"{'ok  ' if good else 'FAIL'} {name}: {str(detail)[:200]}", flush=True)


def run(root, state, *args):
    r = subprocess.run([sys.executable, "-I", str(TOOL), *args, "--root", str(root), "--state", str(state)], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def tree(td):
    root, state = Path(td) / "fresh", Path(td) / "state"
    for d in (root / "state" / "t2_fresh", root / "state" / "powerloss", state):
        d.mkdir(parents=True, exist_ok=True)
    return root, state


def plant_boot(root, **kw):
    f = root / "state" / "powerloss" / "boot.jsonl"
    if not f.exists():
        ok("a boot record exists to plant on (the boot check ran)", False, f)
        return dict(cur, **kw)
    rec = json.loads(f.read_text().splitlines()[-1])
    rec["boot"].update(kw)
    f.write_text(json.dumps(rec) + "\n")
    return rec["boot"]


def put(p, data=b"x", age=0):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    os.utime(p, (time.time() - age,) * 2)
    return p


cur = T.boot()
# ---------------------------------------------------------------- boot check
with tempfile.TemporaryDirectory() as td:
    root, state = tree(td)
    rc, o = run(root, state, "start", "init", "t2o3b_init")
    ok("start on an empty tree: allowed, boot recorded", rc == 0 and T.records(root / "state/powerloss")[0]["boot"]["uuid"] == cur["uuid"], o.strip())
    rc, o = run(root, state, "start", "fetch", "t2o3b_fetch")
    ok("the same boot: allowed", rc == 0, o.strip())
    plant_boot(root, boottime=cur["boottime"] + T.BOOT_TOL_S - 5)
    ok("boottime within the 120 s tolerance, same session: allowed", run(root, state, "start", "fetch", "t2o3b_fetch")[0] == 0)
    plant_boot(root, boottime=cur["boottime"] - 3600)
    rc, o = run(root, state, "start", "fetch", "t2o3b_fetch")
    ok("planted boottime an hour off: refused, exit 8", rc == 8, o.strip())
    old = plant_boot(root, boottime=cur["boottime"], uuid="0" * 36)
    rc, o = run(root, state, "start", "fetch", "t2o3b_fetch")
    ok("planted boot session uuid: refused, exit 8", rc == 8, o.strip())
    lf = root / "state/powerloss" / f"list_{T.pair(old, cur)}"
    lf.write_text(json.dumps(dict(old=old, new=dict(cur, boottime=1), listed=[])))
    ok("a list naming another boot pair: refused", run(root, state, "start", "fetch", "t2o3b_fetch")[0] == 8)
    f = put(root / "state/coh2t/k1/pyc_H1_1_r30.npy")
    lst = [dict(path="state/coh2t/k1/pyc_H1_1_r30.npy", mtime_ns=f.stat().st_mtime_ns)]
    lf.write_text(json.dumps(dict(old=old, new=cur, listed=lst)))
    rc, o = run(root, state, "start", "fetch", "t2o3b_fetch")
    ok("the right list, a listed file still in place: refused", rc == 8 and "still in place" in o, o.strip())
    rul = root / "state/powerloss" / f"rulings_{T.pair(old, cur)}"
    rul.write_text(json.dumps(dict(kept=[lst[0]["path"]])))
    ok("... kept by a ruling file: allowed", run(root, state, "start", "fetch", "t2o3b_fetch")[0] == 0)
    rul.unlink()
    plant_boot(root, boottime=old["boottime"], uuid=old["uuid"])
    f.unlink()
    ok("... removed: allowed", run(root, state, "start", "fetch", "t2o3b_fetch")[0] == 0)
    ok("... and the new boot is now the recorded one", run(root, state, "start", "fetch", "t2o3b_fetch")[0] == 0)
    (root / "state/t2_fresh/s2bg.started").write_text("1 x")
    rc, o = run(root, state, "start", "s2bg", "t2o3b_s2bg")
    ok("a .started stage with no boot record (launched around the wrapper): refused", rc == 8 and "around" in o, o.strip())
# ---------------------------------------------------------------- lister
with tempfile.TemporaryDirectory() as td:
    root, state = tree(td)
    run(root, state, "start", "k1", "t2o3b_k1")
    plant_boot(root, uuid="1" * 36, boottime=cur["boottime"] - 10)      # another session, so `list` runs; log older than now
    recf = root / "state/powerloss/boot.jsonl"
    rec = json.loads(recf.read_text())
    t_end = cur["boottime"] - 600                                        # the power cut: 10 min before this boot
    rec["epoch"] = t_end - 7200
    recf.write_text(json.dumps(rec) + "\n")
    log = put(state / "t2o3b_k1.log", b"a line\n")
    os.utime(log, (t_end, t_end))
    at = lambda p, d, dt: (put(p, d), os.utime(p, (t_end + dt,) * 2))[0]
    import struct                                                        # a real-length .npy, its tail zeroed
    npy = b"\x93NUMPY" + struct.pack("<BBH", 1, 0, 118) + b"{'descr': '<f4', 'fortran_order': False, 'shape': (4096,), }".ljust(117) + b"\n"
    body = bytes(range(1, 256)) * 33
    bad = npy + body[:8192].ljust(4096 * 4, b"\0")
    good = npy + (body * 2)[:4096 * 4]
    assert len(bad) == len(good)
    at(root / "state/coh2t/k1/pyc_H1_2_r30.npy", bad, -300)
    at(root / "state/coh2t/k1/pyc_H1_3_r30.npy", bad, -T.WINDOW_S - 60)
    at(root / "state/coh2t/chunk/twin_H1_7.npy", good, +5)
    at(root / "results/coh2t/t2/k1mt/box_0001_k1mc_r30.npz", b"x", -10)
    at(root / "state/coh2t/k1/pyc_H1_9_r30.tmp.npy", b"x", -10)
    at(root / "state/whatever.bin", b"x", -10)
    evil = ["state/t2_fresh/steps/fg/evil/raw.npy", "results/coh2t/t2/full/newthing.json", "results/coh2t/t2/anything/deep.json",
            "state/coh2t/k1mt/sub/x.json", "results/coh2t/t2/k1mt/box_1/x.npz", "results/coh2t/t2/newthing.json",
            "results/coh2t/L128/box_0001_bg.tmp.evil", "state/t2_fresh/steps/fg/evil.json",
            "results/coh2t/L128_c12/box_0001_full_x/y_f32.npz", "results/coh2t/L128/box_0001_newkind.npz", "injectionsXcsv"]
    for e in evil:                                                       # the Bridge's five probes, and six more
        at(root / e, b"x", -10)
    at(root / "state/coh2t/full/done_H1_fg_1.json", b"{}", -10)
    at(root / "state/coh2t/full/ww_H1_fg_1.npy", b"x", -11)
    at(root / "results/coh2t/L128_c12/C12_STOP", b"{}", -10)
    d1, d2 = at(root / "data/H1_5.npy", b"strain", -10), at(root / "data/L1_5.npy", b"strain", -10)
    at(root / "manifest.json", json.dumps(dict(sha256={"H1_5": dict(npy_sha256=hashlib.sha256(b"strain").hexdigest()),
                                                       "L1_5": dict(npy_sha256="0" * 64)})).encode(), -10)
    at(root / "submissions/y1/bg_k0.csv", b"t", -10)
    at(root / "submissions/y1/bg_phase.json", json.dumps(dict(sha256={"bg_k0.csv": hashlib.sha256(b"t").hexdigest()})).encode(), -10)
    at(root / "state/coh2c/ww_H1_5.npy", b"s", -10)                      # hash record absent
    snap = lambda: {str(p): (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) for p in root.rglob("*") if p.is_file()}
    before = snap()
    rc, o = run(root, state, "list")
    after = snap()
    lists = list((root / "state/powerloss").glob("list_*.json"))
    L = {e["path"] for e in json.loads(lists[0].read_text())["listed"]} if lists else set()
    ok("a planted .npy (right length, zeroed tail) inside the window is listed", "state/coh2t/k1/pyc_H1_2_r30.npy" in L, rc)
    ok("the same file outside the window is not", "state/coh2t/k1/pyc_H1_3_r30.npy" not in L)
    ok("a file later than the last log line is listed", "state/coh2t/chunk/twin_H1_7.npy" in L)
    ok("a flushed box output is not listed", "results/coh2t/t2/k1mt/box_0001_k1mc_r30.npz" not in L)
    ok("a temp leftover is not listed", "state/coh2t/k1/pyc_H1_9_r30.tmp.npy" not in L)
    unk = {e["path"] for e in json.loads(lists[0].read_text())["listed"] if e["writer"].startswith("UNKNOWN")} if lists else set()
    for e in evil:
        ok(f"deeper or unnamed inside an exempt folder -> LISTED (UNKNOWN): {e}", e in unk)
    ok("a file no rule names is listed (UNKNOWN)", "state/whatever.bin" in L)
    ok("full-path ww AND the flushed done marker that vouches for it are listed",
       {"state/coh2t/full/done_H1_fg_1.json", "state/coh2t/full/ww_H1_fg_1.npy"} <= L)
    ok("C12_STOP is listed (and marked never removed)", "results/coh2t/L128_c12/C12_STOP" in L and "NEVER removed" in json.dumps(json.loads(lists[0].read_text())) if lists else False)
    ok("strain matching the manifest sha256 is exempt; a mismatch is listed", "data/H1_5.npy" not in L and "data/L1_5.npy" in L)
    ok("a bg csv matching bg_phase.json is exempt", "submissions/y1/bg_k0.csv" not in L)
    ok("a series with no recorded hash is listed", "state/coh2c/ww_H1_5.npy" in L)
    ok("read-only: every output is byte- and mtime-identical after `list`; only the list file is new",
       all(after[k] == v for k, v in before.items()) and len(after) == len(before) + 1, len(after) - len(before))
    ok("each listed line names mtime, size, the rebuilding module and the guards", "pyc_H1_2_r30.npy | rebuilt by coh2t_k1mt.py loop" in o)
    ok("`list` is write-once", run(root, state, "list")[0] == 1)
    os.utime(log, None)                                                  # the log touched after the reboot
    log.write_text(f"[{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t_end - 50))}] T2FRESH x\n[2099-01-01 00:00:00] later\n")
    t, how = T.last_log_line(type("A", (), dict(state=state))(), rec, cur)
    ok("a log written after the reboot: the newest dated stamp before this boot is used", abs(t - (t_end - 50)) < 2, how)
# ---------------------------------------------------------------- the launch wrapper, in a throwaway repo (nothing real is launched)
with tempfile.TemporaryDirectory() as td:
    rp = Path(td) / "repo"
    bm = rp / "primordial_blackhole_search" / "benchmark"
    for d in (rp / "ops", rp / "tools", bm, bm.parent / ".venv" / "bin"):
        d.mkdir(parents=True)
    for f in ("t2_launch.sh", "t2_write_sites.json"):
        (rp / "ops" / f).write_bytes((R / "ops" / f).read_bytes())
    (rp / "ops" / "t2_launch.sh").chmod(0o755)
    (rp / "ops" / "t2_powerloss.py").write_text(TOOL.read_text())
    for f in ("guarded_launch.sh", "launch_guard.py"):
        (rp / "tools" / f).write_bytes((R / "tools" / f).read_bytes())
        (rp / "tools" / f).chmod(0o755)
    (bm.parent / ".venv" / "bin" / "python").symlink_to("/usr/bin/python3")
    (bm / "t2_fresh.py").write_text("print(0.1)\n")
    (bm / "run.sh").write_text('#!/bin/bash\nenv > "ran_$1"\necho "$@" >> "ran_$1"\n')
    (bm / "run.sh").chmod(0o755)
    (rp / ".gitignore").write_text(".venv\nstate/\nran_*\n")
    g = lambda *a: subprocess.run(["git", "-C", str(rp), "-c", "user.name=t", "-c", "user.email=t@t", *a], capture_output=True, text=True, check=True).stdout.strip()
    g("init", "-q"); g("add", "-A"); g("commit", "-qm", "x")
    H, mark = g("rev-parse", "HEAD"), bm.parent / "ran_t2o3b_y1bg"

    def launch(*a, env=()):
        mark.unlink(missing_ok=True)
        r = subprocess.run([str(rp / "ops/t2_launch.sh"), *a], capture_output=True, text=True, env={**os.environ, **dict(env)})
        return r.returncode, r.stdout + r.stderr, mark.read_text() if mark.exists() else None
    rc, o, m = launch("y1bg", H, env=[("T2_TEST", "1"), ("T2_STUB_NOCOMMIT", "1")])
    ok("wrapper: allowed launch runs run.sh with T2_SET=fresh_o3b and no stub variable", rc == 0 and m and "T2_SET=fresh_o3b" in m
       and "T2_TEST" not in m and "T2_STUB" not in m and "DISK_NEED_GB=0.1" in m, o.strip()[-160:])
    rc, o, m = launch("y1bg", "0" * 40)
    ok("wrapper: a wrong hash still meets the launch guard (exit 7, nothing run)", rc == 7 and m is None, rc)
    plant_boot(bm / "fresh_o3b", uuid="2" * 36)
    rc, o, m = launch("y1bg", H)
    ok("wrapper: planted boot session -> exit 8, nothing run", rc == 8 and m is None, o.strip()[:120])
    plant_boot(bm / "fresh_o3b", uuid=cur["uuid"])
    mark.unlink(missing_ok=True)
    (rp / "ops/t2_powerloss.py").write_text(TOOL.read_text() + "\n")
    rc, o, m = launch("y1bg", H)
    ok("wrapper: an uncommitted change under ops/ -> exit 8, nothing run", rc == 8 and m is None, o.strip()[:120])
    ok("wrapper: an unknown stage -> refused", launch("nope", H)[0] == 9)
# ---------------------------------------------------------------- placement and completeness
refs = [str(f) for d in ("primordial_blackhole_search/benchmark", "primordial_blackhole_search/pbh", "primordial_blackhole_search/scripts", "tools")
        for f in (R / d).rglob("*") if f.suffix in (".py", ".sh") and "t2_powerloss" in f.read_text(errors="ignore")]
ok("no file in the code dirs names the tool (imported by no stage)", not refs, refs)
mods = {a.name.split(".")[0] for n in ast.walk(ast.parse(TOOL.read_text())) if isinstance(n, ast.Import) for a in n.names} | \
       {n.module.split(".")[0] for n in ast.walk(ast.parse(TOOL.read_text())) if isinstance(n, ast.ImportFrom)}
ours = {f.stem for d in ("benchmark", "scripts") for f in (R / "primordial_blackhole_search" / d).glob("*.py")} | {"pbh", "numpy", "torch"}
ok("the tool imports no repo module (it runs under /usr/bin/python3 -I)", not mods & ours, sorted(mods))
rc, o = run("/nonexistent", "/nonexistent", "sites")
ok("every write / existence test in the step-6 modules is classified; no 'not run' site is reachable", rc == 0, o.strip())
tab = json.loads((R / "ops/t2_write_sites.json").read_text())
with tempfile.TemporaryDirectory() as td:
    r2 = Path(td) / "repo"
    (r2 / "ops").mkdir(parents=True)
    (r2 / "primordial_blackhole_search").mkdir()
    (r2 / "primordial_blackhole_search/benchmark").symlink_to(R / "primordial_blackhole_search/benchmark")
    (r2 / "ops/t2_powerloss.py").write_text(TOOL.read_text())

    def sites_rc(t):
        (r2 / "ops/t2_write_sites.json").write_text(json.dumps(t))
        return subprocess.run([sys.executable, "-I", str(r2 / "ops/t2_powerloss.py"), "sites"], capture_output=True, text=True).returncode
    ok("the table as committed passes there too", sites_rc(tab) == 0)
    t2 = json.loads(json.dumps(tab)); t2["sites"].pop("coh2t_full:_run")
    ok("a writer missing from the table: fails", sites_rc(t2) == 1)
    t3 = json.loads(json.dumps(tab)); t3["sites"]["coh2t_full:_run"]["class"] = "not run by step 6"
    ok("a reachable writer classed 'not run by step 6': fails", sites_rc(t3) == 1)
print(f"{sum(results)} passed, {len(results) - sum(results)} failed (of {len(results)})")
sys.exit(0 if all(results) else 1)
