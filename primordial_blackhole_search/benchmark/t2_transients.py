"""Tuning-set transients before deletion (Sumit's word via the Bridge, 2026-12-01). [model: Claude Opus 5.5]

  python benchmark/t2_transients.py hash      sha256 of every file in state/coh2t/k1 and state/coh2t/k2diag
                                              -> results/coh2t/t2/transients_sha256.json (write-once)
  python benchmark/t2_transients.py k1check   regenerate every K1 FIR series in state/coh2t/k1 from committed code and
                                              its seed (coh2t_drive.k1_series), np.save it to memory, and require the
                                              same sha256 as the file on disk -> results/coh2t/t2/k1_regen_check.json
Tuning set only. Deletion is done by hand afterwards, by exact path, only for what this shows to be regenerable.
"""
import hashlib
import io
import json
import re
import sys

import numpy as np

import coh2t_drive as D
import dataset as DS

DIRS = {"k1": D.STATE / "k1", "k2diag": D.STATE / "k2diag"}
OUT = D.OUT / "t2"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def hash_all():
    assert not DS.FRESH
    out = OUT / "transients_sha256.json"
    assert not out.exists(), f"{out.name} exists: write-once"
    rec = {k: {f.name: sha(f) for f in sorted(d.iterdir()) if f.is_file()} for k, d in DIRS.items()}
    out.write_text(json.dumps(dict(dirs={k: str(d.relative_to(DS.B)) for k, d in DIRS.items()}, sha256=rec), indent=1))
    print({k: len(v) for k, v in rec.items()})


def k1check():
    assert not DS.FRESH
    out = OUT / "k1_regen_check.json"
    assert not out.exists(), f"{out.name} exists: write-once"
    want = json.loads((OUT / "transients_sha256.json").read_text())["sha256"]["k1"]
    rows = []
    for name in sorted(want):
        m = re.fullmatch(r"pyc_(H1|L1)_(\d+)_r(\d+)\.npy", name)
        assert m, name
        y = D.k1_series(m.group(1), int(m.group(2)), int(m.group(3)))[0]
        buf = io.BytesIO()
        np.save(buf, y)
        got = hashlib.sha256(buf.getvalue()).hexdigest()
        rows.append(dict(file=name, equal=got == want[name]))
        print(json.dumps(rows[-1]), flush=True)
    res = dict(n=len(rows), all_equal=all(r["equal"] for r in rows), rows=rows, model="Claude Opus 5.5")
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}))


if __name__ == "__main__":
    dict(hash=hash_all, k1check=k1check)[sys.argv[1]]()
