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
            sys.exit(0 if ok_clean and caught else 1)
    v = violations(files)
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
