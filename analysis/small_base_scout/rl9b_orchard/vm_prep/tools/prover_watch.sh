#!/bin/bash
# Prover report watcher on the Orchard login node (coordinator decision 12-10 02:30). Started detached:
#   setsid nohup bash prover_watch.sh > $W/watch.log 2>&1 < /dev/null &
# Every 60 s:
#   (a) stage 64 has started ($R9/cap4v exists) -> scancel every vm_prover job (job name vm_prover only; the stage's
#       companions are vm_prov_cap4v and are never touched).
#   (b) every 5 min: rl T1 complete (ok + error-only = total; trace results are synced into run/ by the session)
#       and $R9/cap4v/prover_report.state absent -> prover_fit writes the complete run/prover_report.json (temp + rename)
#       and appends fit_report.md -> COMPLETE; scancel vm_prover.
#   (c) 08:00 Orchard clock and no run/prover_report.json -> prover_fit from the units done by then -> PARTIAL_0800.
# Ends after COMPLETE, or once the stage's prover_report.state exists and the vm_prover jobs are cancelled.
R9=/project/community/wxu2/dopt_b1_9b
W=$R9/vm_data/prover
VPY=/project/community/wxu2/envs/verl/bin/python
source /project/community/wxu2/dopt/solvers/env.sh
T0800=$(date -d '2026-12-10 08:00:00' +%s)
log() { echo "$(date '+%F %T') [prover_watch] $*"; }
fit() {
  PYTHONPATH=$R9/vm_prep:$R9/harness $VPY -m dopt_vm.prover_fit --prover $W/run --vf $R9/vm_data/V_F_v4 \
    --work $W/work.jsonl --report $R9/vm_data/V_F_v4/fit_report.md > $W/fit_$1.log 2>&1
}
t1_left() {   # rl T1 units with neither an ok nor an error line
  "$DOPT_PYTHON" -I $W/status.py 2>/dev/null | awk '/to run by shard/ {print $NF}'
}
log "start pid $$"
n=0
while true; do
  now=$(date +%s)
  if [ -d $R9/cap4v ] && [ ! -f $W/watch_cancelled ]; then
    scancel -u wxu2 -n vm_prover && touch $W/watch_cancelled && log "stage 64 started (cap4v exists): vm_prover jobs cancelled"
  fi
  if [ $((n % 5)) -eq 0 ] && [ ! -f $W/COMPLETE ]; then
    left=$(t1_left)
    if [ "$left" = "0" ]; then
      if [ -f $R9/cap4v/prover_report.state ]; then
        log "T1 complete, but the stage already copied the report ($(cat $R9/cap4v/prover_report.state)): not replaced"
      else
        fit complete && log "T1 complete: run/prover_report.json written (complete)" || log "T1 complete: prover_fit FAILED rc=$?"
      fi
      touch $W/COMPLETE
      scancel -u wxu2 -n vm_prover && log "T1 complete: vm_prover jobs cancelled"
    fi
  fi
  if [ $now -ge $T0800 ] && [ ! -s $W/run/prover_report.json ] && [ ! -f $W/PARTIAL_0800 ]; then
    fit 0800 && touch $W/PARTIAL_0800 && log "08:00: run/prover_report.json written from the units done ($(t1_left) rl T1 left)" \
      || log "08:00: prover_fit FAILED rc=$?"
  fi
  if [ -f $W/COMPLETE ]; then log "end (complete)"; exit 0; fi
  if [ -f $R9/cap4v/prover_report.state ] && [ -f $W/watch_cancelled ]; then log "end (stage copied the report)"; exit 0; fi
  n=$((n + 1))
  sleep 60
done
