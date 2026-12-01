#!/usr/bin/env python3
"""T2 fetch under the sandbox (stub attempt 13 F2 failure, the Bridge's GO 2026-12-02): fetch.regression_fetch_running()
must work inside the real fresh-set sandbox-exec profile and must SEE a process started outside the sandbox (a check that
cannot see it returns False silently, the dangerous direction).
  (a) dummy fetch_test_segments.py started OUTSIDE the sandbox -> the sandboxed call returns True
  (b) no such process -> the sandboxed call returns False
  (c) the old `ps -axo command` line under the same profile -> PermissionError (the test can see the original bug)
No data, no network.
    primordial_blackhole_search/.venv/bin/python tools/t2_fetch_sandbox_test.py"""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PB = Path(__file__).resolve().parent.parent / "primordial_blackhole_search"
PY = str(PB / ".venv" / "bin" / "python")
ENV = {**os.environ, "T2_SET": "fresh_stub", "T2_TEST": "1"}
PATTERN = "fetch_test_segments.py"
results = []


def report(name, ok, detail):
    results.append(ok)
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}")


def outside_running():
    r = subprocess.run(["/usr/bin/pgrep", "-f", PATTERN], capture_output=True, text=True)
    assert r.returncode in (0, 1), r
    return r.returncode == 0


def sandboxed(prof, code):
    assert PATTERN not in code
    return subprocess.run(["sandbox-exec", "-f", prof, PY, "-c", code], cwd=PB, env=ENV, capture_output=True, text=True)


CALL = "import sys; sys.path.insert(0, 'benchmark'); import fetch; print('RESULT', fetch.regression_fetch_running())"
OLD = "import subprocess; subprocess.run(['ps', '-axo', 'command'], capture_output=True, text=True); print('RESULT ran')"

if outside_running():
    sys.exit("refusing: a real fetch_test_segments.py is running; (b) cannot be tested now")
with tempfile.TemporaryDirectory() as td:
    prof = Path(td) / "fresh.sb"
    prof.write_text(subprocess.run(["/usr/bin/python3", "-I", str(PB / "benchmark" / "dataset.py"), "profile"], env=ENV,
                                   capture_output=True, text=True, check=True).stdout)
    assert "(deny file-read* file-write*" in prof.read_text(), "not the fresh profile"
    dummy = Path(td) / PATTERN
    dummy.write_text("import time\ntime.sleep(300)\n")
    p = subprocess.Popen(["/usr/bin/python3", str(dummy)])
    try:
        for _ in range(50):
            if outside_running():
                break
            time.sleep(0.1)
        report("control: dummy visible to pgrep outside the sandbox", outside_running(), f"pid {p.pid}")
        r = sandboxed(prof, CALL)
        report("(a) sandboxed regression_fetch_running() sees the outside dummy", "RESULT True" in r.stdout,
               (r.stdout + r.stderr).strip().splitlines()[-1:] or ["no output"])
    finally:
        p.kill()
        p.wait()
    time.sleep(0.5)
    r = sandboxed(prof, CALL)
    report("(b) no such process -> False", not outside_running() and "RESULT False" in r.stdout,
           (r.stdout + r.stderr).strip().splitlines()[-1:] or ["no output"])
    r = sandboxed(prof, OLD)
    report("(c) old ps line under the same profile -> PermissionError",
           r.returncode != 0 and "PermissionError" in r.stderr and "RESULT" not in r.stdout,
           (r.stderr.strip().splitlines() or ["no stderr"])[-1])
print(f"{sum(results)} passed, {len(results) - sum(results)} failed (of {len(results)})")
sys.exit(0 if all(results) else 1)
