#!/bin/bash
# 98e_evalpath_9b: the path's end-of-line reading (coordinator 12-15 18:30), behind 98d. The checkpoint path stage 3
# (98c_t4d1p_9b) stopped at, on the held-out families stage 3 did not train on: T1pub (4 x 3), T3 (10 x 3), T2pub
# (10 x 3), 3 seeds, B 40, by dopt_b1_9b/t4d1p_prep/eval_path.sh (= stage 98b's eval_rs1k2.sh for this run and these
# families; T2pub also measured on rs1k2 step 17 and lab27 step 8, which have no stored T2pub episodes), tables paired
# with cs3, lab27 step 8 and rs1k2 step 17 by t4d1p_prep/readouts_path.sh into dopt_b1_9b/path_eval/tables; episodes
# and tables to Drive. T4 is stage 98d's. = stage 98b_evalrs1k2_9b.sh with these names (up_p4/gen_p4.py); file list
# t4d1p_prep/MD5SUMS_path.
# Stop: touch dopt_b1_9b/path_eval/STOP (measurement stopped, per-decision checkpoints kept, exit 0).
# Exit codes: 0 measured (+ tables), or STOP; 2 files changed (MD5SUMS_path) / usr1_boundary.sh missing; 3 t4d1p not
# stopped (t4d1p/DONE missing) / GPUs not free; 75 chain USR1 (resumable: the rerun resumes the measurement from its
# checkpoints); other = eval_path.sh's rc.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/rs1_prep; EVD=$R9/path_eval; TP=$R9/t4d1p_prep; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
ME=98e_evalpath_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; exit 2; }
. $UB
ub_guard $ME
[ -e $EVD/STOP ] && { log "path_eval/STOP present: nothing to do"; exit 0; }
(cd $TP && md5sum -c --quiet MD5SUMS_path) || { log "ABORT: MD5SUMS_path check failed"; exit 2; }
[ -e $R9/t4d1p/DONE ] || { log "ABORT: $R9/t4d1p/DONE missing; stage 98c has not stopped"; exit 3; }
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || { log "ABORT: $busy GPU(s) still hold >= 5 GB after 10 min: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; exit 3; }
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START
mkdir -p $EVD
log "start: eval_path.sh on GPUs ${CUDA_VISIBLE_DEVICES:-?}"
setsid bash $TP/eval_path.sh &
EP=$!
stop_ep() { ub_stop_tree $ME $EP; rm -f $START; }
while kill -0 $EP 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping the measurement (resumable)"
    ub_fix_marker $ME; stop_ep; ub_fix_marker $ME; exit 75
  fi
  if [ -e $EVD/STOP ]; then
    log "path_eval/STOP: stopping the measurement (checkpoints kept)"
    stop_ep; exit 0
  fi
  sleep 30
done
wait $EP; rc=$?
rm -f $START
log "eval_path.sh rc=$rc"
exit $rc
