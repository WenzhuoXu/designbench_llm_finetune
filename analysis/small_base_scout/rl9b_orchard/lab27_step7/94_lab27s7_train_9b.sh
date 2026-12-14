#!/bin/bash
# Chain stage (dopt_sft/chain_v3.sh): lab27 step 7, scoring + rows + training (coordinator 12-14 10:0x: "step 7 = step-6
# rows + all new T1pub rows that pass the screen (same row format, same weighting rule as step 6, init cs3)"); stage 85 with
# the step-7 paths. Runs dopt_b1_9b/lab27/step7/lab27s7_train.sh (collection of the 237 extra T1pub states complete -> T1pub
# score -> rows (build_rows_t1c.py, R5 against the step-6 rows) -> train from cs3's adapter -> Drive copy of the adapter and
# the rows; every step skips when its output exists; the training resumes from its newest COMPLETE checkpoint, every 10 steps).
# Stop: touch lab27/step7/STOP; within 30 s the running step is stopped (TERM; checkpoints kept) and the stage exits 0.
# Exit codes: 0 trained (adapter on Drive), or STOP; 2 files changed (MD5SUMS_s2 / MD5SUMS_s7 / step-6 rows sha1); 3 GPUs not
# free after 10 min; 4 T1pub collection incomplete after 120 min, or score / row build failed; 75 chain USR1 (resumable);
# other = lab27s7_train.sh's rc.
set -uo pipefail
W=/project/community/wxu2; S7=$W/dopt_b1_9b/lab27/step7; S2=$W/dopt_b1_9b/lab27/step2; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
log() { echo "=== $(date '+%F %T') [94_lab27s7_train_9b] $*"; }
# chain USR1 boundary (dopt_sft/code/usr1_boundary.sh, coordinator 12-12): a stage started after this job's USR1 exits 75 at once
# (the chain ends); this stage's own rc=138 marker of the boundary becomes an rc=75 marker (resumable); stop_ep ends every
# process of the work before the stage exits
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; exit 2; }
. $UB
ub_guard 94_lab27s7_train_9b
[ -e $S7/STOP ] && { log "lab27/step7/STOP present: nothing to do"; exit 0; }
(cd $S2 && md5sum -c --quiet MD5SUMS_s2) && (cd $S7 && md5sum -c --quiet MD5SUMS_s7) || { log "ABORT: MD5SUMS_s2 / MD5SUMS_s7 check failed"; exit 2; }
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || { log "ABORT: $busy GPU(s) still hold >= 5 GB after 10 min: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; exit 3; }
START=/tmp/94_lab27s7_start_${SLURM_JOB_ID:-$$}; touch $START
log "start: lab27s7_train.sh on GPUs ${CUDA_VISIBLE_DEVICES:-?}"
setsid bash $S7/lab27s7_train.sh &
EP=$!
stop_ep() {   # usr1_boundary.sh: TERM to the work, then to every process below it (torchrun's training processes run in sessions
               # of their own), KILL leftovers; returns when none is left and no process of ours holds a GPU of this job
  ub_stop_tree 94_lab27s7_train_9b $EP
  rm -f $START
}
while kill -0 $EP 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping (resumable from the newest checkpoint)"
    ub_fix_marker 94_lab27s7_train_9b; stop_ep; ub_fix_marker 94_lab27s7_train_9b; exit 75
  fi
  if [ -e $S7/STOP ]; then
    log "lab27/step7/STOP: stopping (checkpoints kept; resumable)"
    stop_ep; exit 0
  fi
  sleep 30
done
wait $EP; rc=$?
rm -f $START
log "lab27s7_train.sh rc=$rc"
exit $rc
