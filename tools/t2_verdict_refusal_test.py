#!/usr/bin/env python3
"""T2 verdict refusals (the Bridge, 2026-12-01). Runs `t2_verdict.py verdict` in its own test stub tree (T2_SET=fresh_stub,
T2_TEST=1; created and removed here) on a minimal failed-gates t2_gates.json:
  1. WITHOUT T2_STUB_NOCOMMIT (the real-mode branch): must refuse on 't2_gates.json is not committed', no verdict file;
  2. WITH T2_STUB_NOCOMMIT=1 (the stub branch): must print the expected-refusal line and get past the §7 gate
     (it then stops on the absent stub inputs; reaching the line is the check);
  3. with t2_verdict.json already present: must refuse on write-once.
The 'T2 NOT PASSED' refusal itself needs a COMMITTED t2_gates.json, which a test must not create; it is the same line as
case 2's branch, taken when the stub flag is absent (t2_verdict.py, verdict()).
    T2_SET=fresh_stub T2_TEST=1 primordial_blackhole_search/.venv/bin/python tools/t2_verdict_refusal_test.py"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

BM = Path(__file__).resolve().parent.parent / "primordial_blackhole_search" / "benchmark"
sys.path.insert(0, str(BM))
assert os.environ.get("T2_SET") == "fresh_stub" and os.environ.get("T2_TEST") == "1", "run in the test stub"
import dataset as DS  # noqa: E402
import coh2t_drive as D  # noqa: E402

assert not DS.ROOT.exists(), f"{DS.ROOT} exists (another stub run?): refusing to touch it"
T2 = D.OUT / "t2"
GATES, VERDICT = T2 / "t2_gates.json", T2 / "t2_verdict.json"
res, ok = [], True


def run(nocommit):
    env = {k: v for k, v in os.environ.items() if k != "T2_STUB_NOCOMMIT"}
    if nocommit:
        env["T2_STUB_NOCOMMIT"] = "1"
    r = subprocess.run([sys.executable, "-u", str(BM / "t2_verdict.py"), "verdict"], cwd=BM.parent, env=env,
                       capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    res.append(dict(case=name, passed=bool(cond), detail=detail))
    print(f"{'ok  ' if cond else 'FAIL'} {name} {detail}", flush=True)


try:
    T2.mkdir(parents=True)
    GATES.write_text(json.dumps(dict(all_gates_passed=False, passed_by_gate=dict(main=False))))
    rc, out = run(False)
    check("1 real mode refuses: not committed", rc != 0 and "t2_gates.json is not committed" in out and not VERDICT.exists(),
          out.strip().splitlines()[-1][-120:])
    rc, out = run(True)
    check("2 stub mode: expected-refusal line, past the §7 gate", "STUB: the gates failed" in out and
          "T2 NOT PASSED" not in out.split("STUB:")[0] and not VERDICT.exists(), out.strip().splitlines()[-1][-120:])
    VERDICT.write_text("{}")
    rc, out = run(True)
    check("3 write-once refuses", rc != 0 and "write-once" in out, out.strip().splitlines()[-1][-120:])
finally:
    assert DS.ROOT.name == "fresh_stub" and DS.ROOT.parent == DS.B
    shutil.rmtree(DS.ROOT, ignore_errors=True)
print(f"{sum(r['passed'] for r in res)} passed, {sum(not r['passed'] for r in res)} failed (of {len(res)})")
sys.exit(0 if ok else 1)
