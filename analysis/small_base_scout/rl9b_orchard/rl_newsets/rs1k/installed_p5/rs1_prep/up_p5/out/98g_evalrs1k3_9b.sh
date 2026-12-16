#!/bin/bash
# 98g_evalrs1k3_9b: held-out evaluation of path stage 4 (rs1k3, 98f_rs1k3_9b), the stage-98b form unchanged
# (coordinator 12-15 19:20): the checkpoint the run stops at, held-out T1pub (4 x 3), T4 v4.2 (10 x 3), T3 (10 x 3),
# B 40, by dopt_b1_9b/rs1k3_prep/eval_rs1k3.sh (= rs1_prep/eval_rs1k2.sh for this run), output dopt_b1_9b/rs1k3_eval.
# Tables (rs1k3_eval/tables, readouts_rs1k3.sh = readouts_rs1k2.sh): paired with the stage's actual start's stored
# episodes, named in rs1k3/START_USED.env (t4d1p's: T1pub and T3 from stage 98e, T4 from stage 98d; on the fallback
# rs1k2 step 17's from rs1k2_eval; a family without a stored set is measured on the start by this stage), and with
# cs3's (rs1k3_prep/REF_cs3_rs1k3.env). The stage's reading is T1pub (a); T4 and T3 stand beside it.
# = stage 98b_evalrs1k2_9b.sh with these names (up_p5/gen_p5.py); file list rs1k3_prep/MD5SUMS_evalk3.
# Stop: touch dopt_b1_9b/rs1k3_eval/STOP (measurement stopped, per-decision checkpoints kept, exit 0).
# Exit codes: 0 measured (+ tables), or STOP; 2 files changed (MD5SUMS_evalk3) / usr1_boundary.sh missing; 3 rs1k3
# not stopped (rs1k3/DONE missing) / GPUs not free; 75 chain USR1 (resumable); other = eval_rs1k3.sh's rc.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/rs1_prep; EVD=$R9/rs1k3_eval; K3=$R9/rs1k3_prep; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
ME=98g_evalrs1k3_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; exit 2; }
. $UB
ub_guard $ME
[ -e $EVD/STOP ] && { log "rs1k3_eval/STOP present: nothing to do"; exit 0; }
(cd $K3 && md5sum -c --quiet MD5SUMS_evalk3) || { log "ABORT: MD5SUMS_evalk3 check failed"; exit 2; }
[ -e $R9/rs1k3/DONE ] || { log "ABORT: $R9/rs1k3/DONE missing; stage 98f has not stopped"; exit 3; }
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || { log "ABORT: $busy GPU(s) still hold >= 5 GB after 10 min: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; exit 3; }
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START
mkdir -p $EVD
log "start: eval_rs1k3.sh on GPUs ${CUDA_VISIBLE_DEVICES:-?}"
setsid bash $K3/eval_rs1k3.sh &
EP=$!
stop_ep() { ub_stop_tree $ME $EP; rm -f $START; }
while kill -0 $EP 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping the measurement (resumable)"
    ub_fix_marker $ME; stop_ep; ub_fix_marker $ME; exit 75
  fi
  if [ -e $EVD/STOP ]; then
    log "rs1k3_eval/STOP: stopping the measurement (checkpoints kept)"
    stop_ep; exit 0
  fi
  sleep 30
done
wait $EP; rc=$?
rm -f $START
log "eval_rs1k3.sh rc=$rc"
exit $rc
