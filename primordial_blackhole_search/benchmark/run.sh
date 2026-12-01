#!/bin/bash
# Launch one benchmark step detached, under the Bridge limits (PLAN.md): nice 15, 2 threads, a pause-and-alert guard
# (job_guard.sh: never kills; memory footprint (top MEM, not RSS) > ~4 GB is inform only; disk < 5 GB or memory pressure pauses, then auto-resumes). Usage: benchmark/run.sh <name> <python args...>   e.g. benchmark/run.sh fetch benchmark/fetch.py fetch
# Writes state/<name>.pid and state/<name>.log. Stop with benchmark/stop.sh <name> (or touch state/PAUSE).
cd "$(dirname "$0")/.." || exit 1
NAME=$1; shift
S=benchmark/state; mkdir -p $S
# Memory-footprint guide value (top MEM / phys_footprint, not RSS) of the job's process group, KB (INFORM only since 2026-11-25). Default 4 GB; override with
# BENCH_RSS_CAP_KB. Validated here so a typo cannot silently disable or zero it.
CAP=${BENCH_RSS_CAP_KB:-4194304}
case "$CAP" in ''|*[!0-9]*) echo "refusing BENCH_RSS_CAP_KB='$CAP' (positive integer KB)"; exit 2;; esac
[ "$CAP" -gt 0 ] || { echo "refusing BENCH_RSS_CAP_KB=0"; exit 2; }
[ -f $S/$NAME.pid ] && kill -0 "$(cat $S/$NAME.pid)" 2>/dev/null && { echo "$NAME already running (pid $(cat $S/$NAME.pid))"; exit 1; }
# Launch guard (the Bridge's fleet rule, 2026-11-30): refuse unless LAUNCH_HASH names HEAD and the code is committed.
# tools/guarded_launch.sh exports LAUNCH_HASH; a driver launched through it passes it on, so every step re-checks.
[ -n "${LAUNCH_HASH:-}" ] || { echo "refusing $NAME: LAUNCH_HASH unset (launch through tools/guarded_launch.sh)"; exit 7; }
/usr/bin/python3 -I ../tools/launch_guard.py --rundir . --head "$LAUNCH_HASH" --log $S/launch_guard.log \
  -- .venv/bin/python -u "$@" >/dev/null || { echo "refusing $NAME: launch guard (see $S/launch_guard.log)"; exit 7; }
export OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
# Fresh sets (T2_SET other than tuning): the job runs under macOS sandbox-exec (deprecated by Apple, functional here) with
# a profile from benchmark/dataset.py that denies reads and writes under the tuning trees except the allowlist (the
# Bridge's outer, kernel-level layer; dataset.py's audit hook is the inner one).
SBX=()
if [ -n "${T2_SET:-}" ] && [ "$T2_SET" != tuning ]; then
  SB=$S/t2_sandbox_$NAME.sb
  /usr/bin/python3 -I benchmark/dataset.py profile > "$SB" || { echo "refusing $NAME: no sandbox profile for T2_SET=$T2_SET"; exit 7; }
  SBX=(sandbox-exec -f "$SB")
fi
nohup perl -MPOSIX -e 'setsid(); exec @ARGV' nice -n 15 "${SBX[@]}" .venv/bin/python -u "$@" >> $S/$NAME.log 2>&1 &
PID=$!; echo $PID > $S/$NAME.pid
# guard: PAUSE + ALERT under box pressure, auto-RESUME; RSS above the cap is INFORM only. Never kills (fleet rule
# 2026-11-25: no hard cap may end a job). See benchmark/job_guard.sh.
BENCH_RSS_CAP_KB=$CAP nohup benchmark/job_guard.sh "$NAME" >/dev/null 2>&1 &
echo "started $NAME pid $PID (footprint inform above ${CAP} KB; pause-and-alert guard)"
