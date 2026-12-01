#!/bin/bash
# Launch only through the guard (tools/launch_guard.py, the Bridge's fleet rule 2026-11-30): refuse unless HEAD is HASH
# and the code the command runs is committed. On OK, cd RUNDIR and exec the command (the launched PID is the command's
# own); on refusal, exit 7 and run nothing. Never chain a launch behind a commit; name the hash here instead.
#   usage: tools/guarded_launch.sh RUNDIR HASH LOG -- command ...
#   e.g.   tools/guarded_launch.sh primordial_blackhole_search 4d29040 primordial_blackhole_search/benchmark/state/launch_guard.log \
#            -- benchmark/run.sh k1mt_gate benchmark/coh2t_k1mt.py gate
[ $# -ge 5 ] || { echo "usage: $0 RUNDIR HASH LOG -- command ..."; exit 7; }
RUNDIR=$1; HASH=$2; LOG=$3; shift 3
[ "$1" = -- ] && shift
/usr/bin/python3 -I "$(cd "$(dirname "$0")" && pwd)/launch_guard.py" --rundir "$RUNDIR" --head "$HASH" --log "$LOG" -- "$@" || exit 7
cd "$RUNDIR" || exit 7
export LAUNCH_HASH="$HASH"           # run.sh re-checks the guard at every step it launches
exec "$@"
