"""T2 template-grid reuse (the Bridge's ruling 1 on reports/stepT2_freshset_plan.md). [model: Claude Opus 5.5]

  python benchmark/t2_grids.py manifest     sha256 of every L128 grid file -> benchmark/t2_grid_manifest.json (write-once)
  python benchmark/t2_grids.py rebuild      20 seeded tids rebuilt from the bank alone in a scratch tree; every array of
                                            each rebuilt grid must equal the committed one exactly; file bytes compared too
                                            -> results/coh2t/t2/grid_rebuild.json (write-once)
Tuning set only (it reads the tuning grids and plan); dataset.check_grid enforces the manifest at load in fresh sets.
"""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

import coh2t_drive as D
import dataset as DS

L_MAX = 128
N_SAMPLE = 20


def manifest():
    assert not DS.FRESH, "run on the tuning set"
    out = DS.GRID_MANIFEST
    assert not out.exists(), f"{out.name} exists: write-once"
    files = sorted(DS.TUNING_GRIDS.glob(f"L{L_MAX}_tid*.npz"))
    sha = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    D.atomic_json(out, dict(l_max=L_MAX, n=len(sha), dir="state/coh2t/grids", sha256=sha, stop_rule=D.STOP_RULE,
                            model="Claude Opus 5.5"))
    print(f"grid manifest: {len(sha)} files -> {out}")


def rebuild():
    assert not DS.FRESH, "run on the tuning set"
    out = D.OUT / "t2" / "grid_rebuild.json"
    assert not out.exists(), f"{out.name} exists: write-once"
    want = json.loads(DS.GRID_MANIFEST.read_text())["sha256"]
    tids = sorted(int(n[len(f"L{L_MAX}_tid"):-4]) for n in want)
    rng = np.random.default_rng([D.SEED, 26])
    pick = sorted(int(t) for t in rng.choice(tids, N_SAMPLE, replace=False))
    plan = D.load_plan()
    rows = []
    with tempfile.TemporaryDirectory() as td:
        D.STATE = Path(td)                                  # grid() builds and writes here; the plan stays the tuning one
        D.load_plan = lambda: plan
        for tid in pick:
            name = f"L{L_MAX}_tid{tid:04d}.npz"
            D.grid(tid, L_MAX)
            new, old = Path(td) / "grids" / name, DS.TUNING_GRIDS / name
            zn, zo = np.load(new), np.load(old)
            same_keys = sorted(zn.files) == sorted(zo.files)
            diff = [k for k in zo.files if k not in zn.files or not np.array_equal(zn[k], zo[k])]
            rows.append(dict(tid=tid, arrays_equal=bool(same_keys and not diff), differing=diff,
                             bytes_equal=new.read_bytes() == old.read_bytes(),
                             manifest_sha_ok=hashlib.sha256(old.read_bytes()).hexdigest() == want[name]))
            print(json.dumps(rows[-1]), flush=True)
    res = dict(n=len(rows), tids=pick, all_arrays_equal=all(r["arrays_equal"] for r in rows),
               all_bytes_equal=all(r["bytes_equal"] for r in rows), all_manifest_ok=all(r["manifest_sha_ok"] for r in rows),
               rows=rows, model="Claude Opus 5.5")
    res["passed"] = res["all_arrays_equal"] and res["all_manifest_ok"]
    D.atomic_json(out, res)
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}))


if __name__ == "__main__":
    dict(manifest=manifest, rebuild=rebuild)[sys.argv[1]]()
