#!/bin/bash
# 98zz_zj2pub_9b: held-out T1pub (fixed stack lab27/t1w, t1pubw interface), seeds 0-20, lab27 step 8 and rs1k2 step 17: j2pub/run_j2pub.sh, output dopt_b1_9b/j2pub_eval. Review of 12-29, Job 2.
# Stop: touch dopt_b1_9b/j2pub_eval/STOP (per-decision checkpoints kept, exit 0).
# Exit codes: 0 done, stopped, or aborted (j2pub_eval/ABORTED and a line in the chain LOG.txt); 75 chain USR1 (resumable).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; OUT=$R9/j2pub_eval; X=$R9/j2pub; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
ME=98zz_zj2pub_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
abort() { log "ABORT: $*"; mkdir -p $OUT; echo "$(date '+%F %T') $*" > $OUT/ABORTED; echo "$(date '+%F %T') stage $ME ABORT: $* (exit 0; j2pub_eval/ABORTED)" >> $CHAIN_DIR/LOG.txt; exit 0; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || abort "$UB missing"
. $UB
ub_guard $ME
[ -e $OUT/STOP ] && { log "j2pub_eval/STOP present: nothing to do"; exit 0; }
(cd $X && md5sum -c --quiet MD5_stage.txt) || abort "$X fails MD5_stage.txt"
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || abort "$busy GPU(s) still hold >= 5 GB after 10 min"
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START
mkdir -p $OUT
log "start: run_j2pub.sh on GPUs ${CUDA_VISIBLE_DEVICES:-?}"
setsid bash $X/run_j2pub.sh &
EP=$!
stop_ep() { ub_stop_tree $ME $EP; rm -f $START; }
while kill -0 $EP 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping (resumable)"
    ub_fix_marker $ME; stop_ep; ub_fix_marker $ME; exit 75
  fi
  if [ -e $OUT/STOP ]; then log "j2pub_eval/STOP: stopping (checkpoints kept)"; stop_ep; exit 0; fi
  sleep 30
done
wait $EP; rc=$?
rm -f $START
log "run_j2pub.sh rc=$rc"
[ $rc -eq 0 ] || [ $rc -eq 75 ] || abort "run_j2pub.sh rc=$rc ($(tail -2 $OUT/RUN_LOG.txt 2>/dev/null | tr '\n' ' ' | cut -c1-300))"
exit $rc
