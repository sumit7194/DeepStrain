#!/bin/bash
# T2 -O refusal (the Bridge, 2026-12-01): dataset.py, imported first by every step-6 process, refuses python -O and
# PYTHONOPTIMIZE (the step-6 gates are asserts); a normal import still succeeds (the can-pass half).
PB=$(cd "$(dirname "$0")/../primordial_blackhole_search" && pwd); cd "$PB/benchmark" || exit 1; PY=$PB/.venv/bin/python
PASS=0; FAIL=0
t() { if [ "$2" = "$3" ]; then PASS=$((PASS + 1)); echo "ok   $1: $3"; else FAIL=$((FAIL + 1)); echo "FAIL $1: wanted $2, got $3"; fi; }
"$PY" -O -c "import dataset" >/dev/null 2>&1; [ $? -ne 0 ] && r=refused || r=ran; t "python -O import dataset" refused $r
PYTHONOPTIMIZE=1 "$PY" -c "import dataset" >/dev/null 2>&1; [ $? -ne 0 ] && r=refused || r=ran; t "PYTHONOPTIMIZE=1 import dataset" refused $r
"$PY" -OO -c "import coh2t_drive" >/dev/null 2>&1; [ $? -ne 0 ] && r=refused || r=ran; t "python -OO import coh2t_drive (via dataset)" refused $r
"$PY" -c "import dataset" >/dev/null 2>&1; [ $? -eq 0 ] && r=ran || r=refused; t "normal import dataset" ran $r
"$PY" -c "import coh2t_drive" >/dev/null 2>&1; [ $? -eq 0 ] && r=ran || r=refused; t "normal import coh2t_drive" ran $r
echo "$PASS passed, $FAIL failed (of $((PASS + FAIL)))"
[ $FAIL -eq 0 ]
