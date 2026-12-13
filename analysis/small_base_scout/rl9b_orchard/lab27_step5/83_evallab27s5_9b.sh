#!/bin/bash
# Chain stage (dopt_sft/chain_v3.sh): lab27 step 5, held-out measurement (coordinator 12-13: "stage 83 = held-out on T4 v4.2
# and T2pub (10 problems x seeds 0/1/2 each, harness_r5), paired with cs3's episodes j3522 and the T2pub cs3 run") on this
# chain job's 4 H100s right after 82_lab27s5_train_9b. Runs dopt_b1_9b/lab27/step5/eval_lab27s5.sh: the step-5 model (base +
# step5/work/run/final, merged on node /tmp) on the 10 T4 v4.2 held-out and 10 T2pub held-out problems, seeds 0-2, harness_r5
# with cs3's settings; then readouts_s5.sh: per-episode readouts of step 5 and of cs3's stored episodes (drc j3522, j3517) and
# the paired step-5 minus cs3 raw quantities per family.
# Stop: touch lab27/step5/STOP (measurement stopped, per-decision checkpoints kept, exit 0).
# Exit codes: 0 measured (+ tables), or STOP; 2 files changed (MD5SUMS_s2 / MD5SUMS_s5); 3 step 5 not trained / GPUs not
# free; 75 chain USR1 (resumable: the rerun resumes the measurement from its checkpoints); other = eval_lab27s5.sh's rc.
set -uo pipefail
W=/project/community/wxu2; S5=$W/dopt_b1_9b/lab27/step5; S2=$W/dopt_b1_9b/lab27/step2; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}; T=$S5/work
log() { echo "=== $(date '+%F %T') [83_evallab27s5_9b] $*"; }
# chain USR1 boundary (dopt_sft/code/usr1_boundary.sh, coordinator 12-12): a stage started after this job's USR1 exits 75 at once
# (the chain ends); this stage's own rc=138 marker of the boundary becomes an rc=75 marker (resumable); stop_ep ends every
# process of the work before the stage exits
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; exit 2; }
. $UB
ub_guard 83_evallab27s5_9b
[ -e $S5/STOP ] && { log "lab27/step5/STOP present: nothing to do"; exit 0; }
(cd $S2 && md5sum -c --quiet MD5SUMS_s2) && (cd $S5 && md5sum -c --quiet MD5SUMS_s5) || { log "ABORT: MD5SUMS_s2 / MD5SUMS_s5 check failed"; exit 2; }
[ -e $T/TRAIN_DONE ] || { log "ABORT: $T/TRAIN_DONE missing; stage 82 has not finished"; exit 3; }
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || { log "ABORT: $busy GPU(s) still hold >= 5 GB after 10 min: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; exit 3; }
START=/tmp/83_evallab27s5_start_${SLURM_JOB_ID:-$$}; touch $START
log "start: eval_lab27s5.sh on GPUs ${CUDA_VISIBLE_DEVICES:-?}"
setsid bash $S5/eval_lab27s5.sh &
EP=$!
stop_ep() {   # usr1_boundary.sh: TERM to the work, then to every process below it (torchrun's training processes run in sessions
               # of their own), KILL leftovers; returns when none is left and no process of ours holds a GPU of this job
  ub_stop_tree 83_evallab27s5_9b $EP
  rm -f $START
}
while kill -0 $EP 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping the measurement (resumable)"
    ub_fix_marker 83_evallab27s5_9b; stop_ep; ub_fix_marker 83_evallab27s5_9b; exit 75
  fi
  if [ -e $S5/STOP ]; then
    log "lab27/step5/STOP: stopping the measurement (checkpoints kept)"
    stop_ep; exit 0
  fi
  sleep 30
done
wait $EP; rc=$?
rm -f $START
log "eval_lab27s5.sh rc=$rc"
exit $rc
