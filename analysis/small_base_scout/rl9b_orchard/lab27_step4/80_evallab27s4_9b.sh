#!/bin/bash
# Chain stage (dopt_sft/chain_v3.sh): lab27 step 4, held-out measurement (coordinator order 12-12 midday) on this chain
# job's 4 H100s right after 79_lab27s4_train_9b. Runs dopt_b1_9b/lab27/step4/eval_lab27s4.sh: the step-4 model (base +
# step4/work/run/final, merged on node /tmp) on the 10 held-out T4 problems, seeds 0-2, cs3's three-seed harness and
# settings; then tables_s4.sh: the three-seed paired table of steps 4, 3 and 2 (steps 3 and 2 from stored episodes) against cs3 (pair3_T4 format: d, (a), (b), per seed and per
# problem; all ten and without T4_board_0044) and the readout_seed3 restatement.
# Stop: touch lab27/step4/STOP (measurement stopped, per-decision checkpoints kept, exit 0).
# Exit codes: 0 measured (+ tables), or STOP; 2 files changed (MD5SUMS_s2 / MD5SUMS_s4); 3 step 4 not trained / GPUs not
# free; 75 chain USR1 (resumable: the rerun resumes the measurement from its checkpoints); other = eval_lab27s4.sh's rc.
set -uo pipefail
W=/project/community/wxu2; S4=$W/dopt_b1_9b/lab27/step4; S2=$W/dopt_b1_9b/lab27/step2; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}; T=$S4/work
log() { echo "=== $(date '+%F %T') [80_evallab27s4_9b] $*"; }
# chain USR1 boundary (dopt_sft/code/usr1_boundary.sh, coordinator 12-12): a stage started after this job's USR1 exits 75 at once
# (the chain ends); this stage's own rc=138 marker of the boundary becomes an rc=75 marker (resumable); stop_ep ends every
# process of the work before the stage exits
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; exit 2; }
. $UB
ub_guard 80_evallab27s4_9b
[ -e $S4/STOP ] && { log "lab27/step4/STOP present: nothing to do"; exit 0; }
(cd $S2 && md5sum -c --quiet MD5SUMS_s2) && (cd $S4 && md5sum -c --quiet MD5SUMS_s4) || { log "ABORT: MD5SUMS_s2 / MD5SUMS_s4 check failed"; exit 2; }
[ -e $T/TRAIN_DONE ] || { log "ABORT: $T/TRAIN_DONE missing; stage 79 has not finished"; exit 3; }
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || { log "ABORT: $busy GPU(s) still hold >= 5 GB after 10 min: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; exit 3; }
START=/tmp/80_evallab27s4_start_${SLURM_JOB_ID:-$$}; touch $START
log "start: eval_lab27s4.sh on GPUs ${CUDA_VISIBLE_DEVICES:-?}"
setsid bash $S4/eval_lab27s4.sh &
EP=$!
stop_ep() {   # usr1_boundary.sh: TERM to the work, then to every process below it (torchrun's training processes run in sessions
               # of their own), KILL leftovers; returns when none is left and no process of ours holds a GPU of this job
  ub_stop_tree 80_evallab27s4_9b $EP
  rm -f $START
}
while kill -0 $EP 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping the measurement (resumable)"
    ub_fix_marker 80_evallab27s4_9b; stop_ep; ub_fix_marker 80_evallab27s4_9b; exit 75
  fi
  if [ -e $S4/STOP ]; then
    log "lab27/step4/STOP: stopping the measurement (checkpoints kept)"
    stop_ep; exit 0
  fi
  sleep 30
done
wait $EP; rc=$?
rm -f $START
log "eval_lab27s4.sh rc=$rc"
exit $rc
