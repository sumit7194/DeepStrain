#!/bin/bash
# T2 disk refusal (the Bridge, 2026-12-01): run.sh refuses a fresh-set launch (exit 8, nothing started) without a numeric
# DISK_NEED_GB, or when free space < DISK_NEED_GB x 1.2; a small need starts. Uses the test stub set only.
PB=$(cd "$(dirname "$0")/../primordial_blackhole_search" && pwd); cd "$PB" || exit 1
export T2_SET=fresh_stub T2_TEST=1 LAUNCH_HASH=$(git rev-parse HEAD)
PASS=0; FAIL=0
t() { local name=$1 want=$2 got=$3; if [ "$got" = "$want" ]; then PASS=$((PASS + 1)); echo "ok   $name: exit $got"; else FAIL=$((FAIL + 1)); echo "FAIL $name: wanted $want, got $got"; fi; }
env -u DISK_NEED_GB benchmark/run.sh t2disk_a benchmark/dataset.py where >/dev/null; t "no DISK_NEED_GB refused" 8 $?
DISK_NEED_GB=abc benchmark/run.sh t2disk_b benchmark/dataset.py where >/dev/null; t "non-numeric DISK_NEED_GB refused" 8 $?
DISK_NEED_GB=100000 benchmark/run.sh t2disk_c benchmark/dataset.py where >/dev/null; t "need 100000 GB x 1.2 > free refused" 8 $?
for n in a b c; do [ -f benchmark/state/t2disk_$n.pid ] && { echo "FAIL t2disk_$n started"; FAIL=$((FAIL + 1)); }; done
DISK_NEED_GB=0.01 benchmark/run.sh t2disk_d benchmark/dataset.py where >/dev/null; t "need 0.01 GB starts" 0 $?
sleep 3; grep -q '"set": "fresh_stub"' benchmark/state/t2disk_d.log && t "the started job ran in the stub set" 0 0 || t "the started job ran in the stub set" 0 1
rm -f benchmark/state/t2disk_*.pid benchmark/state/t2disk_*.log benchmark/state/t2_sandbox_t2disk_*.sb
# the started job leaves an EMPTY fresh_stub/state/ behind (found 2026-12-02: it made the next stub tests refuse);
# rmdir removes only empty directories, so a real stub tree is never touched
rmdir benchmark/fresh_stub/state benchmark/fresh_stub 2>/dev/null
echo "$PASS passed, $FAIL failed (of $((PASS + FAIL)))"
[ $FAIL -eq 0 ]
