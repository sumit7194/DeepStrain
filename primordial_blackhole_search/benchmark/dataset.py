"""The T2 data-set switch (reports/stepT2_freshset_plan.md). [model: Claude Opus 5.5]

The only place a data path is built. T2_SET selects the root:
  tuning (default, or unset)   ROOT = benchmark/            (the O3a tuning set; every committed path unchanged)
  fresh_o3b                    ROOT = benchmark/fresh_o3b/  (T2's fresh stage)
  fresh_stub                   ROOT = benchmark/fresh_stub/ (tests only; refused unless T2_TEST=1)
Each root holds its own manifest.json, data/, state/, results/, submissions/ and injections.csv.

In a fresh set, an audit hook refuses any open (or directory listing) under the tuning trees unless the path is on
the allowlist of set-independent inputs (SHARED, SHARED_DIRS). The kernel-level outer layer is sandbox_profile(),
used by run.sh for every fresh-set launch (macOS sandbox-exec: deprecated by Apple, functional on this macOS).
"""
import hashlib
import json
import os
import sys
from pathlib import Path

B = Path(__file__).resolve().parent
SETS = {"tuning": B, "fresh_o3b": B / "fresh_o3b", "fresh_stub": B / "fresh_stub"}
SET = os.environ.get("T2_SET") or "tuning"
if not __debug__:                               # the Bridge, 2026-12-01: the step-6 gates are asserts, which -O strips
    raise SystemExit("T2 code must not run under python -O / PYTHONOPTIMIZE: its gates are asserts")
if SET not in SETS:
    raise SystemExit(f"T2_SET={SET!r} is not one of {sorted(SETS)}")
if SET == "fresh_stub" and os.environ.get("T2_TEST") != "1":
    raise SystemExit("T2_SET=fresh_stub is for the tests only: refused without T2_TEST=1")
FRESH = SET != "tuning"
ROOT = SETS[SET]
MANIFEST = ROOT / "manifest.json"
DATA = ROOT / "data"
STATE = ROOT / "state"
RESULTS = ROOT / "results"
SUB = ROOT / "submissions"
INJ = ROOT / "injections.csv"

TUNING = [B / "manifest.json", B / "data", B / "state", B / "results", B / "submissions", B / "injections.csv"]
# set-independent inputs a fresh run may read from the tuning tree (read-only), each with its reason
SHARED = {
    B / "results" / "coh2c" / "E1_phase_model.json": "the engine's phase-sign convention (a property of the code)",
    B / "results" / "coh2" / "T1_mc_bias.json": "stage-1 chirp-mass bias p99: the registered box half-width",
    B / "results" / "coh2" / "T_cost.json": "cost bookkeeping (per-template time), no data content",
    B / "state" / "coh2c" / "wsnip_H1_1249001472.npy": "the fiducial PSD filter of the grid metric (coh2c_grid.weights): "
                                                       "a frozen design input; every tuning grid was built with it",
}
SHARED_DIRS = {
    B / "state" / "coh2t" / "grids": "template grids per (tid, L_max), built from the bank alone; sha256-checked",
}
GRID_MANIFEST_V1 = B / "t2_grid_manifest.json"       # L128 only (70f3ecc); superseded by v2 (T2 A6.1)
GRID_MANIFEST = B / "t2_grid_manifest_v2.json"       # T2 A6.1: sha256 of every reusable grid file, L128 and L384
E1 = B / "results" / "coh2c" / "E1_phase_model.json"
T1_MC_BIAS = B / "results" / "coh2" / "T1_mc_bias.json"
T_COST = B / "results" / "coh2" / "T_cost.json"
TUNING_GRIDS = B / "state" / "coh2t" / "grids"
GRID_FIDUCIAL = B / "state" / "coh2c" / "wsnip_H1_1249001472.npy"
GRID_FIDUCIAL_SHA = "13a17f1bc8d0bfdb52d636d343d97305101b7ab7cda0c6352d4d6cc335509a1b"     # recorded 2026-12-01


def grid_fiducial():
    """The grid metric's fiducial filter, the same file in every set; in a fresh set its sha256 is checked."""
    if FRESH:
        h = hashlib.sha256(GRID_FIDUCIAL.read_bytes()).hexdigest()
        if h != GRID_FIDUCIAL_SHA:
            raise RuntimeError(f"grid fiducial filter sha256 {h[:12]} != recorded {GRID_FIDUCIAL_SHA[:12]}")
    return GRID_FIDUCIAL


def _real(p):
    return os.path.realpath(os.fsdecode(p))


_TUN = [_real(p) for p in TUNING]
_OK = {_real(p) for p in SHARED}
_OK_DIRS = [_real(p) for p in SHARED_DIRS]


def tuning_violation(path):
    """The tuning path if `path` is under a tuning tree and not on the allowlist, else None."""
    rp = _real(path)
    if not any(rp == t or rp.startswith(t + os.sep) for t in _TUN):
        return None
    if rp in _OK or any(rp == d or rp.startswith(d + os.sep) for d in _OK_DIRS):
        return None
    return rp


def _hook(event, args):
    if event in ("open", "os.listdir", "os.scandir", "glob.glob", "os.mkdir", "os.remove", "os.rename",
                 "shutil.rmtree"):
        p = args[0] if args else None
        if isinstance(p, (str, bytes, os.PathLike)):
            bad = tuning_violation(p)
            if bad is not None:
                raise PermissionError(f"T2 fresh run (T2_SET={SET}) touched tuning path {bad} [{event}]")


if FRESH:
    sys.addaudithook(_hook)


def shared(path):
    """A set-independent tuning-tree input (allowlisted); its path, unchanged in every set."""
    p = Path(path)
    assert _real(p) in _OK or any(_real(p).startswith(d + os.sep) for d in _OK_DIRS), f"{p} is not allowlisted"
    return p


STUB_CAPS = {"y1_templates": 6, "candidates": 12, "k1_r_start": 1, "k1_samples": 40, "y1_fg_realisations": 8,
             "c11_injections": 6, "decoys": 4}


def stub_cap(name):
    """A COUNT cap for the test stub only (plan §4c): None unless T2_SET=fresh_stub (refused without T2_TEST=1). Call
    sites may only shorten a loop with it, never change a path, a statistic or a branch."""
    assert name in STUB_CAPS, f"unknown stub cap {name!r}"
    return STUB_CAPS[name] if SET == "fresh_stub" else None


def segments():
    return json.loads(MANIFEST.read_text())["test"]


_GRID_SHA = None


def check_grid(path):
    """Fresh sets: the grid file must match the committed sha256 manifest (the Bridge's ruling 1)."""
    global _GRID_SHA
    if not FRESH:
        return
    if _GRID_SHA is None:
        _GRID_SHA = json.loads(GRID_MANIFEST.read_text())["sha256"]
    h = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    want = _GRID_SHA.get(Path(path).name)
    if want != h:
        raise RuntimeError(f"grid {Path(path).name}: sha256 {h[:12]} != manifest {str(want)[:12]}")


def full_sync(fd):
    """Flush to stable storage. On macOS os.fsync stops at the drive's write cache; F_FULLFSYNC flushes it (T2 review
    3, m-d). Where F_FULLFSYNC is missing or refused (another OS, a file system without it), fall back to os.fsync."""
    import fcntl
    if hasattr(fcntl, "F_FULLFSYNC"):
        try:
            fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
            return
        except OSError:
            pass
    os.fsync(fd)


def atomic_write(path, data, tmp=None):
    """Write-once-safe replace (T2 review 2 MINOR 7, review 3 m-d): write a temp file beside `path` (default
    `<name>.tmp`; `tmp` keeps a writer's own temp name), full-sync it, rename it over `path`, full-sync the directory.
    A power loss leaves the old file or the new one, never a short one. `data` is str, bytes, or a callable that
    writes to the open binary file (e.g. lambda f: np.savez_compressed(f, ...))."""
    path = Path(path)
    tmp = Path(tmp) if tmp is not None else path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        if callable(data):
            data(f)
        else:
            f.write(data.encode() if isinstance(data, str) else data)
        f.flush()
        full_sync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        full_sync(fd)
    finally:
        os.close(fd)


def sandbox_profile():
    """The sandbox-exec profile text for a fresh-set launch: deny reads and writes under the tuning trees, then
    re-allow reads of the allowlist (SBPL: the last matching rule wins)."""
    deny = " ".join(f'(subpath "{t}")' if Path(t).is_dir() or not Path(t).suffix else f'(literal "{t}")'
                    for t in _TUN)
    allow = " ".join([f'(literal "{p}")' for p in sorted(_OK)] + [f'(subpath "{d}")' for d in _OK_DIRS])
    return f"(version 1)\n(allow default)\n(deny file-read* file-write* {deny})\n(allow file-read* {allow})\n"


if __name__ == "__main__":
    if sys.argv[1:] == ["profile"]:
        sys.stdout.write(sandbox_profile())
    elif sys.argv[1:] == ["where"]:
        print(json.dumps(dict(set=SET, root=str(ROOT), fresh=FRESH)))
    else:
        raise SystemExit("usage: python benchmark/dataset.py profile | where")
