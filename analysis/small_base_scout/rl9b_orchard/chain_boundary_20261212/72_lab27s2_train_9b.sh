#!/bin/bash
# Chain stage (dopt_sft/chain_v3.sh): lab27 step 2, training (coordinator order 12-11 23:10, amended and GO 12-12; recipe
# lab27_step2_recipe_20261211.md). One supervised round: ALL of cs3's round-3 rows (rows_r3, 13,578) plus the screened T4
# rows of lab27 rounds 1-2 (both 27B continuations above every cs3 sibling; PARENT-path replies; E1-E5, accept.py, hash
# rules), from cs3's adapter with round 3's settings, on this chain job's 4 H100s after stage 71. Runs
# dopt_b1_9b/lab27/step2/lab27s2_train.sh (round-2 score -> rows -> train -> Drive copy; every step skips when its output
# exists; the training resumes from its newest COMPLETE checkpoint, written every 10 steps).
# Stop: touch lab27/step2/STOP; within 30 s the running step is stopped (TERM; checkpoints kept) and the stage exits 0.
# Exit codes: 0 trained (adapter on Drive), or STOP; 2 files changed (MD5SUMS_s2); 3 GPUs not free after 10 min; 75 chain USR1
# (resumable: the successor chain job reruns this stage); other = lab27s2_train.sh's rc.
set -uo pipefail
W=/project/community/wxu2; S2=$W/dopt_b1_9b/lab27/step2; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
log() { echo "=== $(date '+%F %T') [72_lab27s2_train_9b] $*"; }
# chain USR1 boundary (dopt_sft/code/usr1_boundary.sh, coordinator 12-12): a stage started after this job's USR1 exits 75 at once
# (the chain ends); this stage's own rc=138 marker of the boundary becomes an rc=75 marker (resumable); stop_ep ends every
# process of the work before the stage exits
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; exit 2; }
. $UB
ub_guard 72_lab27s2_train_9b
[ -e $S2/STOP ] && { log "lab27/step2/STOP present: nothing to do"; exit 0; }
(cd $S2 && md5sum -c --quiet MD5SUMS_s2) || { log "ABORT: $S2/MD5SUMS_s2 check failed"; exit 2; }
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || { log "ABORT: $busy GPU(s) still hold >= 5 GB after 10 min: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; exit 3; }
START=/tmp/72_lab27s2_start_${SLURM_JOB_ID:-$$}; touch $START
log "start: lab27s2_train.sh on GPUs ${CUDA_VISIBLE_DEVICES:-?}"
setsid bash $S2/lab27s2_train.sh &
EP=$!
stop_ep() {   # usr1_boundary.sh: TERM to the work, then to every process below it (torchrun's training processes run in sessions
               # of their own), KILL leftovers; returns when none is left and no process of ours holds a GPU of this job
  ub_stop_tree 72_lab27s2_train_9b $EP
  rm -f $START
}
while kill -0 $EP 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping (resumable from the newest checkpoint)"
    ub_fix_marker 72_lab27s2_train_9b; stop_ep; ub_fix_marker 72_lab27s2_train_9b; exit 75
  fi
  if [ -e $S2/STOP ]; then
    log "lab27/step2/STOP: stopping (checkpoints kept; resumable)"
    stop_ep; exit 0
  fi
  sleep 30
done
wait $EP; rc=$?
rm -f $START
log "lab27s2_train.sh rc=$rc"
exit $rc
