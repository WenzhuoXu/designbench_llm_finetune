#!/bin/bash
# 98zz_w1pub_9b: held-out T1pub, seeds 0-20, for tlc17b step 112, fcr1g17 and cs3 on the solver stack with the per-thread waveform (t1pubw/run_t1pubw.sh, output dopt_b1_9b/t1pubw_eval). Coordinator order 12-29 00:45, part 2.
# Stop: touch dopt_b1_9b/t1pubw_eval/STOP (per-decision checkpoints kept, exit 0).
# Exit codes: 0 done, stopped, or aborted (t1pubw_eval/ABORTED and a line in the chain LOG.txt); 75 chain USR1 (resumable).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; OUT=$R9/t1pubw_eval; X=$R9/t1pubw; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
ME=98zz_w1pub_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
abort() { log "ABORT: $*"; mkdir -p $OUT; echo "$(date '+%F %T') $*" > $OUT/ABORTED; echo "$(date '+%F %T') stage $ME ABORT: $* (exit 0; t1pubw_eval/ABORTED)" >> $CHAIN_DIR/LOG.txt; exit 0; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || abort "$UB missing"
. $UB
ub_guard $ME
[ -e $OUT/STOP ] && { log "t1pubw_eval/STOP present: nothing to do"; exit 0; }
(cd $X && md5sum -c --quiet MD5_stage.txt) || abort "$X fails MD5_stage.txt"
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || abort "$busy GPU(s) still hold >= 5 GB after 10 min"
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START
mkdir -p $OUT
log "start: run_t1pubw.sh on GPUs ${CUDA_VISIBLE_DEVICES:-?}"
setsid bash $X/run_t1pubw.sh &
EP=$!
stop_ep() { ub_stop_tree $ME $EP; rm -f $START; }
while kill -0 $EP 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping (resumable)"
    ub_fix_marker $ME; stop_ep; ub_fix_marker $ME; exit 75
  fi
  if [ -e $OUT/STOP ]; then log "t1pubw_eval/STOP: stopping (checkpoints kept)"; stop_ep; exit 0; fi
  sleep 30
done
wait $EP; rc=$?
rm -f $START
log "run_t1pubw.sh rc=$rc"
[ $rc -eq 0 ] || [ $rc -eq 75 ] || abort "run_t1pubw.sh rc=$rc ($(tail -2 $OUT/RUN_LOG.txt 2>/dev/null | tr '\n' ' ' | cut -c1-300))"
exit $rc
