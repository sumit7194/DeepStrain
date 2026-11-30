#!/bin/bash
# Must-fail / must-pass tests for tools/guarded_launch.sh in a throwaway repo (nothing in BlackHole is touched).
# A refused launch must exit 7 AND not run the command (its marker file must not appear).
G=$(cd "$(dirname "$0")" && pwd)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
R=$T/repo; mkdir -p $R/tools $R/primordial_blackhole_search/benchmark/state
cp $G/launch_guard.py $G/guarded_launch.sh $R/tools/
cd $R && git init -q && git config user.email t@t && git config user.name t
B=primordial_blackhole_search/benchmark
printf 'touch "$1"\n' > $B/job.sh; echo 'X = 1' > $B/lib.py; echo state/ > $B/.gitignore; echo '*.pyc' > .gitignore
git add -A && git commit -qm base
H=$(git rev-parse HEAD); M=$T/ran; PASS=0; FAIL=0
run() { rm -f $M; tools/guarded_launch.sh primordial_blackhole_search "$1" $T/guard.log -- bash benchmark/job.sh $M >/dev/null; echo $?; }
expect() {  # $1 name, $2 OK|REFUSED, $3 exit code
  local ran=no; [ -f $M ] && ran=yes
  if { [ "$2" = OK ] && [ "$3" = 0 ] && [ $ran = yes ]; } || { [ "$2" = REFUSED ] && [ "$3" = 7 ] && [ $ran = no ]; }; then
    PASS=$((PASS + 1)); echo "ok   $1: expected $2, exit $3, ran $ran"
  else FAIL=$((FAIL + 1)); echo "FAIL $1: expected $2, exit $3, ran $ran"; fi; }
reset() { git reset -q --hard $H; git clean -qfdx; }

expect "clean tree, right hash"            OK      "$(run $H)"
expect "clean tree, 12-char hash"          OK      "$(run ${H:0:12})"
expect "wrong hash"                        REFUSED "$(run 0000000000000000000000000000000000000000)"
expect "6-char hash"                       REFUSED "$(run ${H:0:6})"
expect "non-hex hash"                      REFUSED "$(run HEAD)"
echo 'echo x' >> $B/job.sh;            expect "unstaged change, command file"   REFUSED "$(run $H)"; reset
echo 'echo x' >> $B/job.sh; git add -A; expect "staged change, command file"    REFUSED "$(run $H)"; reset
printf 'touch "$1"\n' > $B/new.sh
rm -f $M; tools/guarded_launch.sh primordial_blackhole_search $H $T/guard.log -- bash benchmark/new.sh $M >/dev/null
expect "untracked command file"            REFUSED "$?"; reset
echo 'X = 2' >> $B/lib.py;             expect "changed module in code dir"     REFUSED "$(run $H)"; reset
echo 'Y = 1' > $B/stray.py;            expect "untracked code in code dir"     REFUSED "$(run $H)"; reset
echo 'Y = 1' > $B/x.pyc.py; echo 'primordial_blackhole_search/benchmark/x.pyc.py' >> .git/info/exclude
expect "ignored code in code dir"          REFUSED "$(run $H)"; reset; sed -i '' '/x.pyc.py/d' .git/info/exclude
echo 'echo x' >> $B/job.sh; git commit -qm "nothing staged" >/dev/null 2>&1 && echo unexpected
expect "failed commit chain, old hash"     REFUSED "$(run $H)"; reset
mkdir -p $B/state; echo 'Y = 1' > $B/state/scratch.py;    expect "scratch code under state/"      OK      "$(run $H)"; reset
echo '{}' > $B/result.json;            expect "untracked non-code (result)"    OK      "$(run $H)"; reset
echo "$PASS passed, $FAIL failed (of $((PASS + FAIL)))"
[ $FAIL -eq 0 ]
