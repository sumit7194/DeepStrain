#!/bin/bash
# T2 fresh-set outer layer (the Bridge's ruling 4, reports/stepT2_freshset_plan.md §7): under the sandbox-exec profile from
# benchmark/dataset.py, C-level reads of tuning files must FAIL (numpy.fromfile in a Python that never imports dataset, so
# the audit hook is not involved; a subprocess cat), writes into a tuning tree must FAIL, the allowlist must stay readable,
# and writes into the fresh tree must work. Every must-fail case has an unsandboxed control that must SUCCEED, so a pass
# shows the profile doing the refusing. sandbox-exec is deprecated by Apple but functional on this macOS.
PB=$(cd "$(dirname "$0")/../primordial_blackhole_search" && pwd); BM=$PB/benchmark; PY=$PB/.venv/bin/python
[ -e "$BM/fresh_stub" ] && { echo "refusing: $BM/fresh_stub exists (another stub run?)"; exit 1; }
T=$(mktemp -d); trap 'rm -rf "$T"; rmdir "$BM/fresh_stub/state" "$BM/fresh_stub" 2>/dev/null' EXIT   # EMPTY dirs only
export T2_SET=fresh_stub T2_TEST=1
/usr/bin/python3 -I "$BM/dataset.py" profile > "$T/p.sb" || { echo "FAIL: no profile"; exit 1; }
DATAF=$(ls "$BM"/data/H1_*.npy | head -1); MAN=$BM/manifest.json; E1=$BM/results/coh2c/E1_phase_model.json
mkdir -p "$BM/fresh_stub/state"
PASS=0; FAIL=0
t() {  # $1 name, $2 expect ok|fail, rest: command
  local name=$1 want=$2; shift 2
  "$@" >/dev/null 2>&1; local rc=$?; local got=ok; [ $rc -ne 0 ] && got=fail
  if [ "$got" = "$want" ]; then PASS=$((PASS + 1)); echo "ok   $name: $got"; else FAIL=$((FAIL + 1)); echo "FAIL $name: wanted $want, got $got (rc $rc)"; fi
}
FROM="import numpy as np, sys; np.fromfile(sys.argv[1], dtype=np.uint8, count=16)"
t "control: unsandboxed numpy.fromfile of tuning data"   ok   env -u T2_SET "$PY" -I -c "$FROM" "$DATAF"
t "sandboxed numpy.fromfile of the allowlisted E1"      ok   sandbox-exec -f "$T/p.sb" "$PY" -I -c "$FROM" "$E1"
t "sandboxed numpy.fromfile of tuning data (C-level)"    fail sandbox-exec -f "$T/p.sb" "$PY" -I -c "$FROM" "$DATAF"
t "control: unsandboxed cat of the tuning manifest"      ok   /bin/cat "$MAN"
t "sandboxed subprocess cat of the tuning manifest"      fail sandbox-exec -f "$T/p.sb" "$PY" -I -c "import subprocess, sys; sys.exit(subprocess.run(['/bin/cat', sys.argv[1]]).returncode)" "$MAN"
t "sandboxed write into the tuning state tree"           fail sandbox-exec -f "$T/p.sb" /bin/sh -c "echo x > '$BM/state/t2_sandbox_probe.txt'"
t "sandboxed read of the allowlisted E1"                 ok   sandbox-exec -f "$T/p.sb" /bin/cat "$E1"
t "sandboxed write into the fresh tree"                  ok   sandbox-exec -f "$T/p.sb" /bin/sh -c "echo x > '$BM/fresh_stub/state/t2_sandbox_probe.txt'"
rm -f "$BM/fresh_stub/state/t2_sandbox_probe.txt" "$BM/state/t2_sandbox_probe.txt"
echo "$PASS passed, $FAIL failed (of $((PASS + FAIL)))"
[ $FAIL -eq 0 ]
