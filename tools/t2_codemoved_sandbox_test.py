#!/usr/bin/env python3
"""T2 code_moved inside the real fresh-set sandbox, with git's fsmonitor forced OFF (review 2 MAJOR 1, the Bridge's
GO 2026-12-02). Before the fix, `git diff` under the profile listed every tracked file in a denied tuning path as
changed (192 files, rc 0) whenever no fsmonitor daemon vouched for them. Both halves, each able to fail:
  control  under the profile with fsmonitor off, the OLD unexcluded diff lists denied tuning files (the failure mode)
  (a)      code_moved(HEAD) under the profile with fsmonitor off -> [] (no spurious refusal)
  (b)      an untracked .py planted under benchmark/ -> listed
  (c)      a tracked code file modified (one byte appended, restored after) -> listed
  (d)      an allowlisted tracked file inside the deny list (results/coh2/T_cost.json) modified -> listed (review 3 m-c)
  (e)      (a) again WITHOUT the fsmonitor override, i.e. under the repo's own config (core.fsmonitor=true here) -> []
Run at a clean HEAD with no stub running: it writes into the code dirs for a moment.
    primordial_blackhole_search/.venv/bin/python tools/t2_codemoved_sandbox_test.py"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

R = Path(__file__).resolve().parent.parent
PB = R / "primordial_blackhole_search"
PY = str(PB / ".venv" / "bin" / "python")
OFF = dict(GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="core.fsmonitor", GIT_CONFIG_VALUE_0="false")
HEAD = subprocess.run(["git", "-C", str(R), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
ENV = {**os.environ, "T2_SET": "fresh_stub", "T2_TEST": "1", **OFF}
ENV_REPO = {k: v for k, v in ENV.items() if not k.startswith("GIT_CONFIG_")}     # (e): the repo's own git config
assert not (PB / "benchmark" / "fresh_stub").exists(), "a stub tree exists (a stub running?): refusing"
assert not subprocess.run(["git", "-C", str(R), "status", "--porcelain", "--untracked-files=no", "--", "primordial_blackhole_search/benchmark",
                           "primordial_blackhole_search/pbh", "primordial_blackhole_search/scripts", "tools"],
                          capture_output=True, text=True).stdout.strip(), "the code dirs are not clean: run at a clean HEAD"
results = []


def report(name, ok, detail):
    results.append(ok)
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {str(detail)[:220]}", flush=True)


def boxed(prof, code, env=None):
    return subprocess.run(["sandbox-exec", "-f", prof, PY, "-B", "-c", code], cwd=PB, env=env or ENV, capture_output=True,
                          text=True)


CALL = f"import sys; sys.path.insert(0, 'benchmark'); import t2_lock as LK; print('RESULT', LK.code_moved({HEAD!r}))"
with tempfile.TemporaryDirectory() as td:
    prof = Path(td) / "fresh.sb"
    prof.write_text(subprocess.run(["/usr/bin/python3", "-I", str(PB / "benchmark" / "dataset.py"), "profile"], env=ENV,
                                   capture_output=True, text=True, check=True).stdout)
    assert "(deny file-read* file-write*" in prof.read_text(), "not the fresh profile"
    r = subprocess.run(["sandbox-exec", "-f", str(prof), "git", "-C", str(R), "diff", "--name-only", "HEAD", "--",
                        "primordial_blackhole_search/benchmark"], env=ENV, capture_output=True, text=True)
    n = len(r.stdout.split())
    report("control: under the profile, fsmonitor off, the OLD unexcluded diff lists denied tuning files", n > 0,
           f"{n} files listed, rc {r.returncode}, e.g. {r.stdout.split()[:2]}")
    r = boxed(prof, CALL)
    report("(a) code_moved(HEAD) under the profile, fsmonitor off -> []", "RESULT []" in r.stdout,
           (r.stdout + r.stderr).strip().splitlines()[-1:])
    probe = PB / "benchmark" / "zz_codemoved_probe.py"
    try:
        probe.write_text("x = 1\n")
        r = boxed(prof, CALL)
        report("(b) an untracked .py under benchmark/ -> listed", "zz_codemoved_probe.py" in r.stdout,
               (r.stdout + r.stderr).strip().splitlines()[-1:])
    finally:
        probe.unlink(missing_ok=True)
    tgt = R / "tools" / "t2_paths_test.py"
    orig = tgt.read_bytes()
    try:
        tgt.write_bytes(orig + b"\n")
        r = boxed(prof, CALL)
        report("(c) a tracked code file modified -> listed", "tools/t2_paths_test.py" in r.stdout,
               (r.stdout + r.stderr).strip().splitlines()[-1:])
    finally:
        tgt.write_bytes(orig)
    tgt = PB / "benchmark" / "results" / "coh2" / "T_cost.json"
    orig = tgt.read_bytes()
    try:
        tgt.write_bytes(orig + b"\n")
        r = boxed(prof, CALL)
        report("(d) an allowlisted tracked file inside the deny list modified -> listed",
               "benchmark/results/coh2/T_cost.json" in r.stdout, (r.stdout + r.stderr).strip().splitlines()[-1:])
    finally:
        tgt.write_bytes(orig)
    cfg = subprocess.run(["git", "-C", str(R), "config", "--get", "core.fsmonitor"], capture_output=True, text=True).stdout.strip()
    r = boxed(prof, CALL, env=ENV_REPO)
    report(f"(e) code_moved(HEAD) under the profile with the repo's own git config (core.fsmonitor={cfg or 'unset'}) -> []",
           "RESULT []" in r.stdout, (r.stdout + r.stderr).strip().splitlines()[-1:])
clean = not subprocess.run(["git", "-C", str(R), "status", "--porcelain", "--untracked-files=no", "--", "tools",
                            "primordial_blackhole_search/benchmark"], capture_output=True, text=True).stdout.strip()
report("the code dirs are clean again (tracked files unchanged, probe removed)", clean and not probe.exists(),
       "git status --porcelain --untracked-files=no")
print(f"{sum(results)} passed, {len(results) - sum(results)} failed (of {len(results)})")
sys.exit(0 if all(results) else 1)
