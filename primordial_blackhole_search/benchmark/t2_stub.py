"""T2 test stub (reports/stepT2_freshset_plan.md §4c): a synthetic fresh root for the step-6 dry runs. Tests only.
[model: Claude Opus 5.5]

  T2_SET=fresh_stub T2_TEST=1 python benchmark/t2_stub.py make     24 segments of seeded coloured Gaussian noise per
        detector (aLIGO design PSD, pycbc), float32 like fetch.py's files; 2 distinct series per detector, linked to the
        24 segment names (disk ~0.27 GB). Writes fresh_stub/manifest.json and marks the runbook's init and fetch done.
  T2_SET=fresh_stub T2_TEST=1 python benchmark/t2_stub.py clean    removes fresh_stub/ (its own tree only)
The numbers it produces mean nothing and are never read as results.
"""
import hashlib
import json
import shutil
import sys

import numpy as np

import dataset as DS

assert DS.SET == "fresh_stub", "t2_stub runs only with T2_SET=fresh_stub (and T2_TEST=1)"
SEG, FS = 4096, 4096
GPS0 = 1256665088
SEGS = [GPS0 + 4096 * 50 * i for i in range(24)]


def make():
    from pycbc.noise import noise_from_psd
    from pycbc.psd import aLIGOZeroDetHighPower
    assert not DS.MANIFEST.exists(), "stub exists: run clean first"
    DS.DATA.mkdir(parents=True, exist_ok=True)
    psd = aLIGOZeroDetHighPower(SEG * FS // 2 + 1, 1.0 / SEG, 10.0)
    base = {}
    for d_i, det in enumerate(("H1", "L1")):
        for v in range(2):
            x = noise_from_psd(SEG * FS, 1.0 / FS, psd, seed=1000 + 10 * d_i + v).numpy().astype(np.float32)
            f = DS.DATA / f"base_{det}_{v}.npy"
            np.save(f, x)
            base[(det, v)] = f
    sha = {}
    for i, g in enumerate(SEGS):
        for det in ("H1", "L1"):
            dst = DS.DATA / f"{det}_{g}.npy"
            dst.symlink_to(base[(det, (i + (det == "L1")) % 2)].name)
            sha[f"{det}_{g}"] = {"npy_sha256": hashlib.sha256(dst.read_bytes()).hexdigest(), "gwosc_url": "stub"}
    DS.MANIFEST.write_text(json.dumps({"run": "stub", "segment_len_s": SEG, "sample_rate": FS, "test": SEGS, "dev": [],
                                       "sha256": sha}, indent=1))
    mark = DS.STATE / "t2_fresh"
    mark.mkdir(parents=True, exist_ok=True)
    for s in ("init", "fetch"):
        (mark / s).write_text("stub")
    print(f"stub: {len(SEGS)} segments, manifest {DS.MANIFEST}")


def clean():
    assert DS.ROOT.name == "fresh_stub" and DS.ROOT.parent == DS.B, DS.ROOT
    shutil.rmtree(DS.ROOT, ignore_errors=True)
    print(f"stub removed: {DS.ROOT}")


if __name__ == "__main__":
    dict(make=make, clean=clean)[sys.argv[1]]()
