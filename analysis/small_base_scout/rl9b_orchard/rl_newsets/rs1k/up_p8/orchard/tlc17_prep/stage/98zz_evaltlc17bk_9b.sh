#!/bin/bash
# 98zz_evaltlc17bk_9b: the held-out measurement of path stage 17 (tlc17b), four families (T1pub on the seeds of tlc17b_ek/T1PUB_SEEDS, the others 0-2), with the A8 decision (tlc17b_ek/eval_tlc17b.sh, output
# dopt_b1_9b/tlc17b_eval, decision tables/A8_tlc17b.json). Runs after 98zx_tlc17b_9b (needs tlc17b/DONE).
# Stop: touch dopt_b1_9b/tlc17b_eval/STOP (per-decision checkpoints kept, exit 0).
# Exit codes: 0 measured, stopped, or aborted (tlc17b_eval/ABORTED and a line in the chain LOG.txt); 75 chain USR1 (resumable).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; EVD=$R9/tlc17b_eval; X=$R9/tlc17b_ek; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
ME=98zz_evaltlc17bk_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
abort() { log "ABORT: $*"; mkdir -p $EVD; echo "$(date '+%F %T') $*" > $EVD/ABORTED; echo "$(date '+%F %T') stage $ME ABORT: $* (exit 0; tlc17b_eval/ABORTED)" >> $CHAIN_DIR/LOG.txt; exit 0; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || abort "$UB missing"
. $UB
ub_guard $ME
[ -e $EVD/STOP ] && { log "tlc17b_eval/STOP present: nothing to do"; exit 0; }
(cd $X && md5sum -c --quiet MD5_stage.txt) || abort "$X fails MD5_stage.txt"
[ -e $R9/tlc17b/DONE ] || abort "$R9/tlc17b/DONE missing; stage 98zx_tlc17b_9b has not finished"
# a vLLM engine the ended training stage left behind (98zv left one at 07:09, 63 GB on one GPU): this run's own processes only
for p in $(pgrep -u "$(id -u)" -f "^VLLM::"); do
  tr "\0" "\n" < /proc/$p/environ 2>/dev/null | grep -qx "DOPT_B1_RUN=$R9/tlc17b" && { log "leftover engine of tlc17b: pid $p stopped"; kill -TERM $p; }
done
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || abort "$busy GPU(s) still hold >= 5 GB after 10 min"
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START
mkdir -p $EVD
log "start: eval_tlc17b.sh on GPUs ${CUDA_VISIBLE_DEVICES:-?}"
setsid bash $X/eval_tlc17b.sh &
EP=$!
stop_ep() { ub_stop_tree $ME $EP; rm -f $START; }
while kill -0 $EP 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping the measurement (resumable)"
    ub_fix_marker $ME; stop_ep; ub_fix_marker $ME; exit 75
  fi
  if [ -e $EVD/STOP ]; then log "tlc17b_eval/STOP: stopping the measurement (checkpoints kept)"; stop_ep; exit 0; fi
  sleep 30
done
wait $EP; rc=$?
rm -f $START
log "eval_tlc17b.sh rc=$rc"
[ $rc -eq 0 ] || [ $rc -eq 75 ] || abort "eval_tlc17b.sh rc=$rc ($(tail -2 $EVD/LOG.txt 2>/dev/null | tr '\n' ' ' | cut -c1-300))"
exit $rc
