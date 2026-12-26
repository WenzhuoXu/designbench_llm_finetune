#!/bin/bash
# 98zt_evalcs4_9b: the one held-out reading of merged_cs4 (path stage 16), four families (cs4/eval/eval_cs4.sh, output dopt_b1_9b/cs4_eval,
# reading tables/READING_cs4.json). Runs after 98zs_cs4fit_9b (needs cs4/fit/DONE).
# Exit codes: 0 measured, stopped, or aborted (cs4_eval/ABORTED and a line in the chain LOG.txt); 75 chain USR1 (resumable).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; EVD=$R9/cs4_eval; X=$R9/cs4/eval; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
ME=98zt_evalcs4_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
abort() { log "ABORT: $*"; mkdir -p $EVD; echo "$(date '+%F %T') $*" > $EVD/ABORTED; echo "$(date '+%F %T') stage $ME ABORT: $* (exit 0; cs4_eval/ABORTED)" >> $CHAIN_DIR/LOG.txt; exit 0; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || abort "$UB missing"
. $UB
ub_guard $ME
[ -e $EVD/STOP ] && { log "cs4_eval/STOP present: nothing to do"; exit 0; }
(cd $X && md5sum -c --quiet MD5_stage.txt) || abort "$X fails MD5_stage.txt"
[ -e $R9/cs4/fit/DONE ] || abort "$R9/cs4/fit/DONE missing; stage 98zs_cs4fit_9b has not finished"
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || abort "$busy GPU(s) still hold >= 5 GB after 10 min"
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START
mkdir -p $EVD
log "start: eval_cs4.sh on GPUs ${CUDA_VISIBLE_DEVICES:-?}"
setsid bash $X/eval_cs4.sh &
EP=$!
stop_ep() { ub_stop_tree $ME $EP; rm -f $START; }
while kill -0 $EP 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping the measurement (resumable)"
    ub_fix_marker $ME; stop_ep; ub_fix_marker $ME; exit 75
  fi
  if [ -e $EVD/STOP ]; then log "cs4_eval/STOP: stopping the measurement (checkpoints kept)"; stop_ep; exit 0; fi
  sleep 30
done
wait $EP; rc=$?
rm -f $START
log "eval_cs4.sh rc=$rc"
[ $rc -eq 0 ] || [ $rc -eq 75 ] || abort "eval_cs4.sh rc=$rc ($(tail -2 $EVD/LOG.txt 2>/dev/null | tr '\n' ' ' | cut -c1-300))"
exit $rc
