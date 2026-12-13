#!/bin/bash
# Chain stage (dopt_sft/chain_v3.sh): lab27 step 4, training (coordinator 12-12 19:0x: "step 4 on the same builder and
# trainer: rows = screened T4 rows of rounds 1-4 + the mix-in, init cs3, one pass"). One supervised round: the screened T4
# rows of lab27 rounds 1-4 (both 27B continuations above every 9B sibling - cs3 in rounds 1-3, the step-3 model in round 4;
# PARENT-path replies; E1-E5, accept.py, hash rules; build_rows_s2.py unchanged) plus ALL of cs3's round-3 rows (rows_r3,
# 13,578), from cs3's adapter (adapters/run3/final, sha1 072eadbc1d5d, as steps 2 and 3) with step 2's settings scaled to
# the row count, on this chain job's 4 H100s after the round-4 collection (stage 78). Runs
# dopt_b1_9b/lab27/step4/lab27s4_train.sh (round-4 score -> rows -> train -> Drive copy; every step skips when its output
# exists; the training resumes from its newest COMPLETE checkpoint, written every 10 steps).
# Stop: touch lab27/step4/STOP; within 30 s the running step is stopped (TERM; checkpoints kept) and the stage exits 0.
# Exit codes: 0 trained (adapter on Drive), or STOP; 2 files changed (MD5SUMS_s2 / MD5SUMS_s4); 3 GPUs not free after 10 min;
# 75 chain USR1 (resumable: the successor chain job reruns this stage); other = lab27s4_train.sh's rc.
set -uo pipefail
W=/project/community/wxu2; S4=$W/dopt_b1_9b/lab27/step4; S2=$W/dopt_b1_9b/lab27/step2; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
log() { echo "=== $(date '+%F %T') [79_lab27s4_train_9b] $*"; }
# chain USR1 boundary (dopt_sft/code/usr1_boundary.sh, coordinator 12-12): a stage started after this job's USR1 exits 75 at once
# (the chain ends); this stage's own rc=138 marker of the boundary becomes an rc=75 marker (resumable); stop_ep ends every
# process of the work before the stage exits
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; exit 2; }
. $UB
ub_guard 79_lab27s4_train_9b
[ -e $S4/STOP ] && { log "lab27/step4/STOP present: nothing to do"; exit 0; }
(cd $S2 && md5sum -c --quiet MD5SUMS_s2) && (cd $S4 && md5sum -c --quiet MD5SUMS_s4) || { log "ABORT: MD5SUMS_s2 / MD5SUMS_s4 check failed"; exit 2; }
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || { log "ABORT: $busy GPU(s) still hold >= 5 GB after 10 min: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; exit 3; }
START=/tmp/79_lab27s4_start_${SLURM_JOB_ID:-$$}; touch $START
log "start: lab27s4_train.sh on GPUs ${CUDA_VISIBLE_DEVICES:-?}"
setsid bash $S4/lab27s4_train.sh &
EP=$!
stop_ep() {   # usr1_boundary.sh: TERM to the work, then to every process below it (torchrun's training processes run in sessions
               # of their own), KILL leftovers; returns when none is left and no process of ours holds a GPU of this job
  ub_stop_tree 79_lab27s4_train_9b $EP
  rm -f $START
}
while kill -0 $EP 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping (resumable from the newest checkpoint)"
    ub_fix_marker 79_lab27s4_train_9b; stop_ep; ub_fix_marker 79_lab27s4_train_9b; exit 75
  fi
  if [ -e $S4/STOP ]; then
    log "lab27/step4/STOP: stopping (checkpoints kept; resumable)"
    stop_ep; exit 0
  fi
  sleep 30
done
wait $EP; rc=$?
rm -f $START
log "lab27s4_train.sh rc=$rc"
exit $rc
