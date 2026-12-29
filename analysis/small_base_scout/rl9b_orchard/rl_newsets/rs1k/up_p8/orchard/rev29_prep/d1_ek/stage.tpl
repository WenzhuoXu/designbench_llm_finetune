#!/bin/bash
# @ME@: held-out reading of @RUN@ (review of 12-29, Job 1): @A@_ek/eval_d1.sh, output dopt_b1_9b/@A@_eval. Runs after @TRAIN@ (needs @RUN@/DONE).
# diag1_unpin_rl: T1pub, T4, T3, T2pub. diag1_pinned_clean: T1pub; the other three (dopt_b1_9b/@A@_eval_ret) only when T1pub is above fcr1g17 by more than both se.
# Stop: touch dopt_b1_9b/@A@_eval/STOP (per-decision checkpoints kept, exit 0).
# Exit codes: 0 measured, stopped, or aborted (@A@_eval/ABORTED and a line in the chain LOG.txt); 75 chain USR1 (resumable).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; EVD=$R9/@A@_eval; X=$R9/@A@_ek; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
ME=@ME@
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
abort() { log "ABORT: $*"; mkdir -p $EVD; echo "$(date '+%F %T') $*" > $EVD/ABORTED; echo "$(date '+%F %T') stage $ME ABORT: $* (exit 0; @A@_eval/ABORTED)" >> $CHAIN_DIR/LOG.txt; exit 0; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || abort "$UB missing"
. $UB
ub_guard $ME
[ -e $EVD/STOP ] && { log "@A@_eval/STOP present: nothing to do"; exit 0; }
(cd $X && md5sum -c --quiet MD5_stage.txt) || abort "$X fails MD5_stage.txt"
[ -e $R9/@RUN@/DONE ] || abort "$R9/@RUN@/DONE missing; stage @TRAIN@ has not finished"
# a vLLM engine the ended training stage left behind (98zv left one at 07:09, 63 GB on one GPU): this run's own processes only
for p in $(pgrep -u "$(id -u)" -f "^VLLM::"); do
  tr "\0" "\n" < /proc/$p/environ 2>/dev/null | grep -qx "DOPT_B1_RUN=$R9/@RUN@" && { log "leftover engine of @RUN@: pid $p stopped"; kill -TERM $p; }
done
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || abort "$busy GPU(s) still hold >= 5 GB after 10 min"
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START
mkdir -p $EVD
EP=""
stop_ep() { ub_stop_tree $ME $EP; rm -f $START; }
run_eval() {   # OUTPUT_DIR "FAMILIES"
  local rc
  log "start: eval_d1.sh, families $2, output $1, GPUs ${CUDA_VISIBLE_DEVICES:-?}"
  D1_EVAL=$1 FAMS="$2" setsid bash $X/eval_d1.sh &
  EP=$!
  while kill -0 $EP 2>/dev/null; do
    if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
      log "chain USR1: stopping the measurement (resumable)"
      ub_fix_marker $ME; stop_ep; ub_fix_marker $ME; exit 75
    fi
    if [ -e $EVD/STOP ]; then log "@A@_eval/STOP: stopping the measurement (checkpoints kept)"; stop_ep; exit 0; fi
    sleep 30
  done
  wait $EP; rc=$?
  log "eval_d1.sh ($2) rc=$rc"
  [ $rc -ne 75 ] || { rm -f $START; exit 75; }
  [ $rc -eq 0 ] || { rm -f $START; abort "eval_d1.sh ($2) rc=$rc ($(tail -2 $1/LOG.txt 2>/dev/null | tr '\n' ' ' | cut -c1-300))"; }
}
run_eval $EVD "@FAMS@"
if [ @A@ = d1p ]; then
  PJ=$EVD/tables/pair3_d1p_vs_fcr1g17_T1pub.json
  [ -s $PJ ] || { rm -f $START; abort "$PJ missing: T1pub against fcr1g17 not read"; }
  if D=$(python3 $X/beats.py $PJ d1p); then
    log "T1pub against fcr1g17 $D: above both se; the other three families"; run_eval ${EVD}_ret "T4 T3 T2pub"
  else log "T1pub against fcr1g17 $D: not above both se; T4, T3, T2pub not measured"; fi
fi
rm -f $START
exit 0
