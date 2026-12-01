#!/usr/bin/env python3
"""T2 fresh-set static check (reports/stepT2_freshset_plan.md §4a). [model: Claude Opus 5.5]

In every step-6 module, a path into the tuning trees (data/, state/, results/, submissions/, manifest.json,
injections.csv built from the benchmark root) must go through benchmark/dataset.py, or be on a line marked
`# tuning-only` (code that step 6 never runs). Exit 0 = clean, 1 = violations (listed).
The plant (--plant) copies one module, adds an unrouted path, and requires the check to FAIL on it, then requires the
clean copy to pass, so the check is shown able to fail and able to pass.
    python3 -I tools/t2_paths_test.py [--plant]
"""
import re
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BM = REPO / "primordial_blackhole_search" / "benchmark"
STEP6 = ["coh2t_drive.py", "coh2c_local.py", "coh2t.py", "coh2t_reduce.py", "coh2t_full.py", "coh2t_c11true.py",
         "coh2t_k1mt.py", "realbg_cascade.py", "realbg_drive.py", "y1_bank.py", "y1_fgdrive.py", "oracle_snr.py",
         "injections.py", "fetch.py", "coh2t_queue_L128.py", "evaluate.py", "lowmem_psd.py",
         "t2_fresh.py", "t2_verdict.py", "coh2c_grid.py", "coh2c_verify.py"]
PAT = re.compile(r'\b[A-Za-z_.]*\bB\s*/\s*"(data|state|results|submissions|manifest\.json|injections\.csv)"'
                 r'|"manifest\.json"|"injections\.csv"')


def violations(files):
    out = []
    for f in files:
        for n, line in enumerate(Path(f).read_text().split("\n"), 1):
            if PAT.search(line) and "tuning-only" not in line:
                out.append(f"{Path(f).name}:{n}: {line.strip()[:120]}")
    return out


ENTRY_TOOLS = [REPO / "tools" / "t2_n1_test.py", REPO / "tools" / "t2_rebuild_test.py", BM / "t2_grids.py",
               BM / "t2_stub.py", BM / "t2_transients.py"]


def guard_order(files):
    """The -O refusal lives in dataset.py, so it protects only processes that import dataset before any of their own
    gates run (the Bridge, 2026-12-01). A module CARRIES the guard if a top-level import of dataset, or of a benchmark
    module that carries it, comes before its first top-level assert. Every step-6 module and tool must carry it."""
    import ast
    srcs = {f.stem: ast.parse(f.read_text()) for f in BM.glob("*.py")}
    memo = {}

    def carries(name, seen=()):
        if name == "dataset":
            return True
        if name in memo:
            return memo[name]
        if name not in srcs or name in seen:
            return False
        ok = False
        for node in srcs[name].body:
            if isinstance(node, ast.Assert):
                break
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            if any(carries(m.split(".")[0], seen + (name,)) for m in mods):
                ok = True
                break
        memo[name] = ok
        return ok
    bad = []
    for f in files:
        tree = ast.parse(Path(f).read_text())
        ok = False
        for node in tree.body:
            if isinstance(node, ast.Assert):
                break
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            if any(carries(m.split(".")[0]) for m in mods):
                ok = True
                break
        print(f"GUARD {'ok ' if ok else 'BAD'} {Path(f).name}")
        if not ok:
            bad.append(f"{Path(f).name}: does not import dataset (directly or via a carrier) before its own gates")
    return bad


def main():
    files = [BM / f for f in STEP6]
    missing = [str(f) for f in files if not f.exists()]
    assert not missing, f"step-6 modules missing: {missing}"
    if "--plant" in sys.argv:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "planted.py"
            shutil.copy(BM / "coh2t_full.py", src)
            ok_clean = not violations([src])
            src.write_text(src.read_text() + '\nX = np.load(B / "data" / "H1_1249001472.npy")\n')
            caught = violations([src])
            print(f"plant: clean copy passes {ok_clean}; planted path caught {bool(caught)} {caught[-1:] if caught else ''}")
            g_src = Path(td) / "planted_guard.py"
            shutil.copy(BM / "coh2t_full.py", g_src)
            g_clean = not guard_order([g_src])
            g_src.write_text('assert True, "a gate before any import of dataset"\n' + g_src.read_text())
            g_caught = bool(guard_order([g_src]))
            print(f"plant: guard order clean copy passes {g_clean}; an assert before the dataset import caught {g_caught}")
            sys.exit(0 if ok_clean and caught and g_clean and g_caught else 1)
    v = violations(files)
    v += guard_order(files + ENTRY_TOOLS)
    for f in files:                       # stub caps (plan §4c): every call site marked as a count cap, listed for review
        for n, line in enumerate(f.read_text().split("\n"), 1):
            if "stub_cap(" in line:
                ok = "# stub count cap" in line
                print(f"STUB_CAP {'ok ' if ok else 'BAD'} {f.name}:{n}: {line.strip()[:110]}")
                if not ok:
                    v.append(f"{f.name}:{n}: stub_cap call without the '# stub count cap' marker")
    import os
    os.environ["T2_SET"] = "fresh_o3b"
    sys.path.insert(0, str(BM))
    import dataset as _ds
    caps = {k: _ds.stub_cap(k) for k in _ds.STUB_CAPS}
    print(f"stub_cap under T2_SET=fresh_o3b: {caps}")
    if any(c is not None for c in caps.values()):
        v.append("stub_cap returns a cap outside fresh_stub")
    for x in v:
        print("VIOLATION", x)
    print(f"t2 static path check: {len(files)} step-6 modules, {len(v)} violations")
    sys.exit(1 if v else 0)


if __name__ == "__main__":
    main()
