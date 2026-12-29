#!/bin/bash
# 98zz_t3s1220_9b: held-out T3 seeds 12-20 for cs3 and fcr1g17 on the 4 GPUs (t3s1220/run_t3s1220.sh, output dopt_b1_9b/seeds_ext). Coordinator order 12-28 22:40, part B.
# Stop: touch dopt_b1_9b/seeds_ext/STOP (per-decision checkpoints kept, exit 0).
# Exit codes: 0 done, stopped, or aborted (seeds_ext/ABORTED and a line in the chain LOG.txt); 75 chain USR1 (resumable).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; OUT=$R9/seeds_ext; X=$R9/t3s1220; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
ME=98zz_t3s1220_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
abort() { log "ABORT: $*"; mkdir -p $OUT; echo "$(date '+%F %T') $*" > $OUT/ABORTED; echo "$(date '+%F %T') stage $ME ABORT: $* (exit 0; seeds_ext/ABORTED)" >> $CHAIN_DIR/LOG.txt; exit 0; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || abort "$UB missing"
. $UB
ub_guard $ME
[ -e $OUT/STOP ] && { log "seeds_ext/STOP present: nothing to do"; exit 0; }
(cd $X && md5sum -c --quiet MD5_stage.txt) || abort "$X fails MD5_stage.txt"
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || abort "$busy GPU(s) still hold >= 5 GB after 10 min"
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START
mkdir -p $OUT
log "start: run_t3s1220.sh on GPUs ${CUDA_VISIBLE_DEVICES:-?}"
setsid bash $X/run_t3s1220.sh &
EP=$!
stop_ep() { ub_stop_tree $ME $EP; rm -f $START; }
while kill -0 $EP 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping (resumable)"
    ub_fix_marker $ME; stop_ep; ub_fix_marker $ME; exit 75
  fi
  if [ -e $OUT/STOP ]; then log "seeds_ext/STOP: stopping (checkpoints kept)"; stop_ep; exit 0; fi
  sleep 30
done
wait $EP; rc=$?
rm -f $START
log "run_t3s1220.sh rc=$rc"
[ $rc -eq 0 ] || [ $rc -eq 75 ] || abort "run_t3s1220.sh rc=$rc ($(tail -2 $OUT/RUN_LOG_T3_s12-20.txt 2>/dev/null | tr '\n' ' ' | cut -c1-300))"
exit $rc
