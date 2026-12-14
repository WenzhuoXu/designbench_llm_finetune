#!/bin/bash
# Local watcher (ssh only; nothing runs on the Orchard login node between checks). Every 5 min: all375_done.sh on
# Orchard; when every unit of the 375 states is done (Orchard run/run_drc or drc's Drive copy), touch lab27/t1c/run/STOP
# so stage 84 ends (its wrapper stops the chain, units checkpointed, exit 0) and stage 85 starts; once stage 84's log
# shows the stop, remove run/STOP again. coordinator 12-13 19:0x.
SP=C:/Users/xuwen/AppData/Local/Temp/claude/734d0bf752b1b29b/e55a382c-c3ce-49f2-9953-c875c7e81eb9/scratchpad
W=/project/community/wxu2; X=$W/dopt_b1_9b/lab27/t1c; F=$W/dopt_b1_9b/lab27/s6fill; LOG84=$W/dopt_sft/logs/84_lab27t1c_9b.185460.log
out=""
for i in $(seq 1 96); do
  out=$(timeout 150 $SP/orch.sh "bash $F/all375_done.sh" 2>/dev/null | grep "^MISSING")
  echo "$(date +%T) ${out:-no answer}"
  case "$out" in "MISSING 0"*) break ;; esac
  sleep 300
done
case "$out" in "MISSING 0"*) ;; *) echo "375 not complete after 8 h: no STOP"; exit 1 ;; esac
timeout 100 $SP/orch.sh "touch $X/run/STOP && echo \"\$(date '+%F %T') run/STOP: every unit of the 375 states is done (s6fill/all375_done.sh); stage 84 ends, extra-state units keep their checkpoints (coordinator 12-13 19:0x)\" >> $X/logs/resplit.log && echo STOP_SET" 2>/dev/null | grep STOP_SET
for i in $(seq 1 40); do
  sleep 60
  if timeout 100 $SP/orch.sh "grep -q 'run/STOP: stopping' $LOG84 && echo STOPPED_84" 2>/dev/null | grep -q STOPPED_84; then
    timeout 100 $SP/orch.sh "rm -f $X/run/STOP && echo \"\$(date '+%F %T') run/STOP removed: stage 84 ended\" >> $X/logs/resplit.log && echo STOP_REMOVED; tail -2 $LOG84" 2>/dev/null | grep -v -i "iap\|numpy\|tunnel\|stdin\|Traceback\|reraise\|six\|conn\|return self\|raise\|~~~\|WARNING\|OSError"
    exit 0
  fi
done
echo "stage 84 log shows no stop 40 min after STOP"; exit 2
