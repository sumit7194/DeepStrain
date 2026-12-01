#!/bin/bash
# Launch one benchmark step detached, under the Bridge limits (PLAN.md): nice 15, 2 threads, a pause-and-alert guard
# (job_guard.sh: never kills; memory footprint (top MEM, not RSS) > ~4 GB is inform only; disk < 5 GB or memory pressure pauses, then auto-resumes). Usage: benchmark/run.sh <name> <python args...>   e.g. benchmark/run.sh fetch benchmark/fetch.py fetch
# Writes state/<name>.pid and state/<name>.log. Stop with benchmark/stop.sh <name>, or for a clean stop between fetch units
# touch the SET's own PAUSE flag: benchmark/state/PAUSE (tuning), benchmark/fresh_o3b/state/PAUSE (T2_SET=fresh_o3b),
# benchmark/fresh_stub/state/PAUSE (the stub). A fresh-set job runs in the sandbox and cannot read the tuning tree, so
# it sees only its own set's flag (T2 A6.8); fetch.py reads exactly DS.STATE / "PAUSE".
#
# T2 fresh stage, operator procedure after a pause, a power loss or any interrupted stage (T2 A6.4; §7: not an abort):
#   1. Do not delete or edit anything under benchmark/fresh_o3b/ by hand.
#   2. Re-launch the SAME stage through tools/guarded_launch.sh, at a clean HEAD, exactly as it was first launched
#      (benchmark/t2_fresh.py <stage> [args]).
#   3. t2_fresh.py logs "RESUME stage", then per step either "RESUME skip" (marker present, its recorded outputs hash
#      unchanged), "RESUME adopted" (a complete write-once output without a marker, written after the stage started),
#      or runs the step. Box loops and per-segment steps skip their own completed work.
#   4. A "STOP (resume)" line names the step and the output that cannot be verified or adopted. That is a question for
#      the Bridge, not something to fix by hand: report it before doing anything else.
# BINDING ON EVERY SESSION (T2 A6.6, A6.10): from the step-4 lock commit until T2 ends, commit NOTHING under
# primordial_blackhole_search/{benchmark,pbh,scripts} or tools/, except step 6's own registered records under the fresh
# root. Every fresh stage refuses to start if any such file differs from the lock commit, committed or not.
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
  # Disk (the Bridge, 2026-12-01): a fresh-set launch carries DISK_NEED_GB (benchmark/t2_fresh.py need <stage>) and is
  # refused (exit 8) when free space is below need x 1.2.
  case "${DISK_NEED_GB:-}" in ''|*[!0-9.]*) echo "refusing $NAME: fresh-set launch needs a numeric DISK_NEED_GB"; exit 8;; esac
  FREE_GB=$(df -k "$PWD" | awk 'NR==2{printf "%.2f", $4 * 1024 / 1e9}')
  awk -v f="$FREE_GB" -v n="$DISK_NEED_GB" 'BEGIN{exit !(f >= n * 1.2)}' || \
    { echo "refusing $NAME: free disk ${FREE_GB} GB < DISK_NEED_GB ${DISK_NEED_GB} x 1.2"; exit 8; }
  # the test stub only (the Bridge, 2026-12-01): also refuse if the stage would leave < 6 GB free on the shared disk
  if [ "$T2_SET" = fresh_stub ]; then
    awk -v f="$FREE_GB" -v n="$DISK_NEED_GB" 'BEGIN{exit !(f - n >= 6)}' || \
      { echo "refusing $NAME: stub stage would leave < 6 GB free (free ${FREE_GB}, need ${DISK_NEED_GB})"; exit 8; }
  fi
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
