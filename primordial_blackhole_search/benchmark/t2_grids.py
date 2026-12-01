"""T2 template-grid reuse (the Bridge's ruling 1 on reports/stepT2_freshset_plan.md). [model: Claude Opus 5.5]

  python benchmark/t2_grids.py manifest     sha256 of every L128 grid file -> benchmark/t2_grid_manifest.json (write-once)
  python benchmark/t2_grids.py manifest_v2  T2 A6.1: every reusable grid file (L128 + L384) -> t2_grid_manifest_v2.json
                                            (write-once); the v1 L128 entries are carried over and asserted equal
  python benchmark/t2_grids.py check        A6.1 static check: every file grid() could reuse is a manifest entry and
                                            hashes to it; exit 1 on any miss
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


def manifest_v2():
    """T2 A6.1: v1 omitted the 4 L384 files that N1's grid(tid, 384) reuses. v2 lists every L*_tid*.npz in the tuning
    grids directory, which is exactly the set grid() can reuse (it reuses any same-named file)."""
    assert not DS.FRESH, "run on the tuning set"
    out = DS.GRID_MANIFEST
    assert out.name == "t2_grid_manifest_v2.json" and not out.exists(), f"{out.name} exists: write-once"
    v1 = json.loads(DS.GRID_MANIFEST_V1.read_text())["sha256"]
    files = sorted(DS.TUNING_GRIDS.glob("L*_tid*.npz"))
    sha = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    assert all(sha.get(n) == h for n, h in v1.items()), "a v1 L128 entry changed: refusing"
    by_l = {}
    for n in sha:
        by_l[n.split("_")[0]] = by_l.get(n.split("_")[0], 0) + 1
    D.atomic_json(out, dict(version=2, n=len(sha), by_l_max=by_l, dir="state/coh2t/grids", sha256=sha,
                            v1_carried=len(v1), stop_rule=D.STOP_RULE, model="Claude Opus 5.5"))
    print(f"grid manifest v2: {len(sha)} files {by_l} -> {out}")


def check(grid_dir=None, manifest=None):
    """A6.1 static check. grid() reuses ANY same-named file in the tuning grids directory, so every such file must be a
    manifest entry and hash to it. Returns the misses; the CLI exits 1 on any."""
    grid_dir = Path(grid_dir or DS.TUNING_GRIDS)
    want = json.loads(Path(manifest or DS.GRID_MANIFEST).read_text())["sha256"]
    miss = []
    for f in sorted(grid_dir.glob("L*_tid*.npz")):
        if f.name not in want:
            miss.append(dict(file=f.name, why="not in manifest"))
        elif hashlib.sha256(f.read_bytes()).hexdigest() != want[f.name]:
            miss.append(dict(file=f.name, why="sha256 differs"))
    return miss


def check_cli():
    miss = check()
    n = len(list(Path(DS.TUNING_GRIDS).glob("L*_tid*.npz")))
    print(json.dumps(dict(files=n, misses=miss, passed=not miss)))
    sys.exit(1 if miss else 0)


def rebuild():
    assert not DS.FRESH, "run on the tuning set"
    out = D.OUT / "t2" / "grid_rebuild.json"
    assert not out.exists(), f"{out.name} exists: write-once"
    want = json.loads(DS.GRID_MANIFEST.read_text())["sha256"]
    tids = sorted(int(n[len(f"L{L_MAX}_tid"):-4]) for n in want if n.startswith(f"L{L_MAX}_"))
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
    dict(manifest=manifest, manifest_v2=manifest_v2, check=check_cli, rebuild=rebuild)[sys.argv[1]]()
