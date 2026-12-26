#!/bin/bash
# 98zs_cs4fit_9b: path stage 16, the supervised fit of cs4 from base Qwen3.5-9B on the four H100s, then merged_cs4 (cs4/fit/cs4_fit.sh; coordinator 12-26).
# Needs cs4/fit/ROWS.env (written when the corpus is vetted). Stop: touch cs4/fit/STOP (checkpoints kept, exit 0).
# Exit codes: 0 done, stopped, or aborted (cs4/fit/ABORTED + chain LOG line); 75 chain USR1 (resumes from the newest checkpoint).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; F=$R9/cs4/fit; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}; ME=98zs_cs4fit_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
abort() { log "ABORT: $*"; echo "$(date '+%F %T') $*" > $F/ABORTED; echo "$(date '+%F %T') stage $ME ABORT: $* (exit 0; cs4/fit/ABORTED)" >> $CHAIN_DIR/LOG.txt; exit 0; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || abort "$UB missing"
. $UB
ub_guard $ME
[ -e $F/STOP ] && { log "cs4/fit/STOP present: nothing to do"; exit 0; }
[ -s $F/ROWS.env ] || abort "cs4/fit/ROWS.env missing"
(cd $F && md5sum -c --quiet MD5_stage.txt) || abort "$F fails MD5_stage.txt"
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || abort "$busy GPU(s) still hold >= 5 GB after 10 min"
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START
setsid bash $F/cs4_fit.sh &
EP=$!
stop_ep() { ub_stop_tree $ME $EP; rm -f $START; }
while kill -0 $EP 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping (resumable)"; ub_fix_marker $ME; stop_ep; ub_fix_marker $ME; exit 75
  fi
  if [ -e $F/STOP ]; then log "cs4/fit/STOP: stopping (checkpoints kept)"; stop_ep; exit 0; fi
  sleep 15
done
wait $EP; rc=$?
rm -f $START
[ $rc -eq 0 ] || abort "cs4_fit.sh rc=$rc ($(tail -1 $F/LOG.txt 2>/dev/null | cut -c1-300))"
exit 0
