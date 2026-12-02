#!/bin/bash
# T2 A6.13: the ONLY way a fresh O3b stage is launched. Boot check and record first (ops/t2_powerloss.py; exit 8 = refused,
# nothing launched), then the launch guard and run.sh exactly as before. Outside the frozen code dirs; calls frozen code only.
#   usage: ops/t2_launch.sh <stage> <HEAD hash> [stage args...]      e.g. ops/t2_launch.sh inject <hash> <lock hash>
cd "$(dirname "$0")/.." || exit 9
[ $# -ge 2 ] || { echo "usage: $0 STAGE HASH [args]"; exit 9; }
ST=$1 H=$2; shift 2
PB=primordial_blackhole_search; NAME=t2o3b_$ST
case "$ST" in init|fetch|inject|y1bg|stage1bg|s2bg|k1|fg|gates|verdict) ;; *) echo "unknown stage $ST"; exit 9;; esac
[ -z "$(git status --porcelain -- ops)" ] || { echo "REFUSED (T2 A6.13): ops/ has uncommitted or untracked changes"; exit 8; }
unset T2_TEST T2_STUB_LOCK T2_STUB_VENV T2_STUB_NOCOMMIT
export T2_SET=fresh_o3b
/usr/bin/python3 -I ops/t2_powerloss.py start "$ST" "$NAME" || exit $?
DISK_NEED_GB=$($PB/.venv/bin/python $PB/benchmark/t2_fresh.py need "$ST") || exit 9
export DISK_NEED_GB
exec tools/guarded_launch.sh $PB "$H" $PB/benchmark/state/launch_guard.log -- benchmark/run.sh "$NAME" benchmark/t2_fresh.py "$ST" "$@"
