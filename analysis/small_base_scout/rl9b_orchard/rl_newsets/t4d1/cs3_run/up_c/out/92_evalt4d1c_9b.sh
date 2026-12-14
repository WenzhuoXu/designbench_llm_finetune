#!/bin/bash
# 92_evalt4d1c_9b = stage 90 (header below) for the cs3-start run t4d1c (91_t4d1c_9b); file list MD5SUMS_stage_c.
# Chain stage (dopt_sft/chain_v3.sh): t4d1's one held-out measurement at the stop (PLAN_t4disc_20261214.md "Held-out":
# T4 v4.2, 10 problems x 3 seeds, paired with cs3's stored episodes rescored on CPU; target = the after-both-feasible
# part of the best-class finished S_40; beside it the final-incumbent finish and raw S_40 with the before / after split,
# sheets left, finishes and uncharged solves per episode per arm) on this chain job's 4 H100s right after 91_t4d1c_9b.
# Runs dopt_b1_9b/t4d1_prep/eval_t4d1c.sh; tables in dopt_b1_9b/t4d1c_eval/tables.
# Stop: touch dopt_b1_9b/t4d1c_eval/STOP (measurement stopped, per-decision checkpoints kept, exit 0).
# Exit codes: 0 measured (+ tables), or STOP; 2 files changed (MD5SUMS_stage_c) / usr1_boundary.sh missing; 3 t4d1 not
# stopped / GPUs not free; 75 chain USR1 (the rerun resumes); other = eval_t4d1c.sh's rc.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/t4d1_prep; EVD=$R9/t4d1c_eval; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
ME=92_evalt4d1c_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; exit 2; }
. $UB
ub_guard $ME
[ -e $EVD/STOP ] && { log "t4d1c_eval/STOP present: nothing to do"; exit 0; }
(cd $P && md5sum -c --quiet MD5SUMS_stage_c) || { log "ABORT: MD5SUMS_stage_c check failed"; exit 2; }
[ -e $R9/t4d1c/DONE ] || { log "ABORT: $R9/t4d1c/DONE missing; stage 91 has not stopped"; exit 3; }
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || { log "ABORT: $busy GPU(s) still hold >= 5 GB after 10 min: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; exit 3; }
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START
mkdir -p $EVD
log "start: eval_t4d1c.sh on GPUs ${CUDA_VISIBLE_DEVICES:-?}"
setsid bash $P/eval_t4d1c.sh &
EP=$!
stop_ep() { ub_stop_tree $ME $EP; rm -f $START; }
while kill -0 $EP 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping the measurement (resumable)"
    ub_fix_marker $ME; stop_ep; ub_fix_marker $ME; exit 75
  fi
  if [ -e $EVD/STOP ]; then
    log "t4d1c_eval/STOP: stopping the measurement (checkpoints kept)"
    stop_ep; exit 0
  fi
  sleep 30
done
wait $EP; rc=$?
rm -f $START
log "eval_t4d1c.sh rc=$rc"
exit $rc
