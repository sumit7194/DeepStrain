#!/bin/bash
# T2 §3.2 K1 full run (the Bridge's GO, 2026-11-30): waiting launcher, then r = 10..21 back to back (each via run.sh,
# so job_guard as usual), then the gate once. Terms written in reports/stepT_runnotes.md before launch.
#   LAUNCH   (the Bridge's ruling, 2026-11-30 06:2x; replaces the vm_stat rule, under which the waiter sat at ~7.3 GiB
#            "free" with the OS reporting ~79 % free) on the SECOND CONSECUTIVE 300-s check where (a) Cuspis's W2 waiter
#            (pid 9868) has launched or exited, AND (b) avail - PEAK >= FLOOR; avail = memory_pressure -Q "free
#            percentage" x 16 GiB (the OS's own availability, counting reclaimable memory), PEAK 3.8 GiB (the pilot's
#            measured peak footprint, 3,803 MiB, rounded up), FLOOR 4.0 GiB  =>  free % >= 48.75. job_guard's pressure
#            pause is the live backstop.
#   PAUSE    (SIGSTOP of the realisation's process group; never kill) and alert when a realisation's RUNNING time
#            (stopped intervals excluded) > 2.96 h, or its group footprint (top MEM) > 4,710 MiB, or at the stop date
#            Tue 1 Dec 12:00 IST. Held until state/k1mt_full.resume is touched (re-stopped if anything continues it).
#   CHECK-IN alert after r = 12. Any realisation that ends without "all boxes done" = STOP and alert.
# Never edit this file while it runs: copy, edit the copy, relaunch at a realisation boundary (loop is resumable).
cd "$(dirname "$0")/.." || exit 1
S=benchmark/state; LOG=$S/k1mt_full.log; RES=$S/k1mt_full.resume
INBOX=/Users/sumit/Github/.claude-coordination/inbox/bridge
PEAK=3.8; FLOOR=4.0; RAM_GIB=16; NEED=2; TMAX_S=10656; FPMAX_KB=$((4710 * 1024)); POLL=30
STOP_EPOCH=$(date -j -f "%Y-%m-%d %H:%M:%S" "2026-12-01 12:00:00" +%s)
CU_PID=9868; CU_LOG=/Users/sumit/Github/corner_function/scripts/exp081d_results/exp102/G4_W2_wait.log

say() { echo "$(date '+%F %T') K1FULL: $*" >> "$LOG"; }
alert() { mkdir -p "$INBOX"; printf '# deepstrain -> Bridge: K1 full run %s at %s\n- %s\n' "$1" "$(date '+%F %T %Z')" "$2" \
  > "$INBOX/$(date +%F_%H%M%S)_deepstrain_k1mt_full_$1.md"; say "ALERT $1: $2"; }
free_gib() { memory_pressure -Q | awk -v m=$RAM_GIB '/free percentage/ {sub(/%/,"",$NF); printf "%.2f", $NF / 100 * m}'; }
group_mem_kb() { top -l 1 -stats pgrp,mem 2>/dev/null | awk -v g="$1" '$1==g{v=$2; sub(/[+-]$/,"",v); u=substr(v,length(v)); n=v+0;
  if(u=="G")n*=1048576; else if(u=="M")n*=1024; else if(u=="B")n/=1024; s+=n} END{printf "%d", s}'; }

say "driver started (pid $$); PEAK ${PEAK} GiB FLOOR ${FLOOR} GiB; TMAX ${TMAX_S} s; FPMAX ${FPMAX_KB} KB; stop $(date -r $STOP_EPOCH '+%F %T')"
STOPPED_AT_DATE=0; OKS=0
while :; do
  F=$(free_gib)
  CU=ready; if kill -0 $CU_PID 2>/dev/null && ! grep -q LAUNCH "$CU_LOG" 2>/dev/null; then CU=waiting; fi
  if [ "$(date +%s)" -ge "$STOP_EPOCH" ]; then
    alert stopdate_hold "stop date reached before launch (avail $F GiB, cuspis $CU); K1 NOT launched; holding"; exit 0
  fi
  if [ $CU = ready ] && awk -v f="$F" -v p=$PEAK -v fl=$FLOOR 'BEGIN{exit !(f - p >= fl)}'; then OKS=$((OKS + 1)); else OKS=0; fi
  case "$F" in ''|*[!0-9.]*) OKS=0; F="unreadable($F)";; esac
  if [ $OKS -ge $NEED ]; then
    say "LAUNCH: avail $F GiB (free - peak = $(awk -v f=$F -v p=$PEAK 'BEGIN{printf "%.2f", f-p}') GiB), cuspis $CU"
    alert launched "r = 10 launching: avail $F GiB at launch (memory_pressure free % x $RAM_GIB, 2nd consecutive pass) (needs >= $(awk -v p=$PEAK -v fl=$FLOOR 'BEGIN{print p+fl}') GiB)"
    break
  fi
  say "wait: avail $F GiB (memory_pressure free % x $RAM_GIB), cuspis $CU, consecutive passes $OKS of $NEED"; sleep 300
done

hold() {  # $1 pid, $2 pgid, $3 tag, $4 text: stop the group, alert, hold until the resume file appears
  kill -STOP -- -"$2"; alert "$3" "$4 | PAUSED (SIGSTOP pgid $2, not killed); resume: touch $RES"
  rm -f "$RES"
  while kill -0 "$1" 2>/dev/null && [ ! -f "$RES" ]; do
    case "$(ps -o stat= -p "$1")" in *T*) ;; *) kill -STOP -- -"$2"; say "re-stopped pgid $2 (continued by something else)";; esac
    sleep $POLL
  done
  rm -f "$RES"; kill -CONT -- -"$2" 2>/dev/null; say "resumed pgid $2 by resume file"
}

SUMMARY=""
for r in 10 11 12 13 14 15 16 17 18 19 20 21; do
  N=k1mt_r$r; T0=$(date +%s)
  benchmark/run.sh $N benchmark/coh2t_k1mt.py loop $r >> "$LOG" 2>&1
  sleep 3; PID=$(cat $S/$N.pid); PG=$(ps -o pgid= -p "$PID" | tr -d ' ')
  say "r$r started pid $PID pgid $PG"
  RUN=0; LAST=$(date +%s); PFP=0; TF=0; FF=0
  while kill -0 "$PID" 2>/dev/null; do
    sleep $POLL; NOW=$(date +%s)
    case "$(ps -o stat= -p "$PID" 2>/dev/null)" in *T*) ;; *) RUN=$((RUN + NOW - LAST));; esac; LAST=$NOW
    FP=$(group_mem_kb "$PG"); case "$FP" in ''|*[!0-9]*) FP=0;; esac; [ "$FP" -gt "$PFP" ] && PFP=$FP
    if [ $TF -eq 0 ] && [ $RUN -gt $TMAX_S ]; then TF=1
      hold "$PID" "$PG" paused_time "r$r running time ${RUN} s > ${TMAX_S} s (1.5 x pilot)"; LAST=$(date +%s); fi
    if [ $FF -eq 0 ] && [ "$FP" -gt $FPMAX_KB ]; then FF=1
      hold "$PID" "$PG" paused_footprint "r$r group footprint $((FP / 1024)) MiB > 4,710 MiB"; LAST=$(date +%s); fi
    if [ $STOPPED_AT_DATE -eq 0 ] && [ "$NOW" -ge "$STOP_EPOCH" ]; then STOPPED_AT_DATE=1
      hold "$PID" "$PG" paused_stopdate "stop date Tue 1 Dec 12:00 IST reached during r$r"; LAST=$(date +%s); fi
  done
  WALL=$(( $(date +%s) - T0 ))
  LINE="r$r: running $(awk -v s=$RUN 'BEGIN{printf "%.3f", s/3600}') h (pilot 1.976), wall $(awk -v s=$WALL 'BEGIN{printf "%.3f", s/3600}') h, peak group footprint $((PFP / 1024)) MiB"
  say "$LINE"; SUMMARY="$SUMMARY; $LINE"
  if ! grep -q "k1mt r$r: all boxes done" $S/$N.log; then
    alert failed "r$r ended without 'all boxes done' (see $S/$N.log); STOPPED before r$((r + 1))$SUMMARY"; exit 1
  fi
  [ $r -eq 12 ] && alert checkin "25 % check-in (3 of 12)$SUMMARY"
done

alert realisations_done "all 12 realisations done$SUMMARY; running the gate"
benchmark/run.sh k1mt_gate benchmark/coh2t_k1mt.py gate >> "$LOG" 2>&1
sleep 3; GP=$(cat $S/k1mt_gate.pid)
while kill -0 "$GP" 2>/dev/null; do sleep $POLL; done
alert gate_done "gate exited; result in results/coh2t/t2/k1mt_gate.json (log $S/k1mt_gate.log)"
say "driver done"
