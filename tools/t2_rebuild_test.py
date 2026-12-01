#!/usr/bin/env python3
"""T2 series rebuild after dropseries (the Bridge, 2026-12-01; fix f88c0df). Runs in its own one-segment test stub
(T2_SET=fresh_stub, T2_TEST=1; its tree is created and removed here), with the real pipeline code:
  1. prepseries builds the series and kernel; hashseries records their sha256;
  2. dropseries deletes the series (rows and filter kept);
  3. prepseries again: load_ww must REBUILD the series and every file must match the record -> PASS;
  4. plant: dropseries, then one strain sample changed; prepseries must STOP on the sha256 mismatch.
    T2_SET=fresh_stub T2_TEST=1 primordial_blackhole_search/.venv/bin/python tools/t2_rebuild_test.py"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

BM = Path(__file__).resolve().parent.parent / "primordial_blackhole_search" / "benchmark"
sys.path.insert(0, str(BM))
import dataset as DS  # noqa: E402  (first: it refuses -O, and refuses fresh_stub without T2_TEST)
import numpy as np  # noqa: E402
if not (os.environ.get("T2_SET") == "fresh_stub" and os.environ.get("T2_TEST") == "1"):
    raise SystemExit("run in the test stub: T2_SET=fresh_stub T2_TEST=1")

assert not DS.ROOT.exists(), f"{DS.ROOT} exists (another stub run?): refusing to touch it"
PY, DRV = sys.executable, str(BM / "coh2t_drive.py")
G, SEG, FS = 1256665088, 4096, 4096
res, ok = [], True


def drv(*a):
    r = subprocess.run([PY, "-u", DRV, *a], cwd=BM.parent, capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr)[-400:]


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    res.append(dict(case=name, passed=bool(cond), detail=detail))
    print(f"{'ok  ' if cond else 'FAIL'} {name} {detail}", flush=True)


try:
    from pycbc.noise import noise_from_psd
    from pycbc.psd import aLIGOZeroDetHighPower
    DS.DATA.mkdir(parents=True)
    (DS.STATE / "realbg").mkdir(parents=True)
    psd = aLIGOZeroDetHighPower(SEG * FS // 2 + 1, 1.0 / SEG, 10.0)
    for i, det in enumerate(("H1", "L1")):
        np.save(DS.DATA / f"{det}_{G}.npy", noise_from_psd(SEG * FS, 1.0 / FS, psd, seed=77 + i).numpy().astype(np.float32))
        (DS.STATE / "realbg" / f"gates_{det}_{G}.json").write_text("[]")
    DS.MANIFEST.write_text(json.dumps(dict(test=[G], dev=[], sha256={})))
    rc, out = drv("prepseries"); check("1 prepseries builds the series", rc == 0, out[-120:] if rc else "")
    rc, out = drv("hashseries"); check("1 hashseries records sha256", rc == 0)
    ww = DS.STATE / "coh2c" / f"ww_H1_{G}.npy"
    rc, out = drv("dropseries"); check("2 dropseries deletes the series, keeps rows + filter",
                                       rc == 0 and not ww.exists() and (DS.STATE / "coh2c" / f"rows_H1_{G}.json").exists())
    rc, out = drv("prepseries"); check("3 prepseries rebuilds the series and every sha256 matches the record",
                                       rc == 0 and ww.exists() and "all sha256 match" in out, out[-120:])
    rc, out = drv("dropseries"); check("4 dropseries again", rc == 0 and not ww.exists())
    x = np.load(DS.DATA / f"H1_{G}.npy"); x[SEG * FS // 2] += np.float32(1e-21); np.save(DS.DATA / f"H1_{G}.npy", x)
    rc, out = drv("prepseries"); check("4 plant: a rebuild from altered strain STOPS on the sha256 check",
                                       rc != 0 and "STOP" in out, out[-160:])
finally:
    assert DS.ROOT.name == "fresh_stub" and DS.ROOT.parent == DS.B
    shutil.rmtree(DS.ROOT, ignore_errors=True)
print(f"{sum(r['passed'] for r in res)} passed, {sum(not r['passed'] for r in res)} failed (of {len(res)})")
sys.exit(0 if ok else 1)
