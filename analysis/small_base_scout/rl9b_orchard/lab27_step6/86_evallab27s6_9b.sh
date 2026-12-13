#!/bin/bash
# Chain stage (dopt_sft/chain_v3.sh): lab27 step 6, held-out measurement on T1pub only (coordinator 12-13 17:0x: "heldout.jsonl
# md5 0e77b22a, 4 circuits x 3 seeds, paired seed by seed with cs3's stored T1pub episodes, S_B with the before/after-both-
# feasible split") on this chain job's 4 H100s right after 85_lab27s6_train_9b. Runs dopt_b1_9b/lab27/step6/eval_lab27s6.sh:
# the step-6 model (base + step6/work/run/final, merged on node /tmp) on the 4 T1pub held-out circuits, seeds 0-2, harness
# lab27/t1c/harness_t1c and the T1pub solver stack with cs3's settings; then readouts_s6.sh: per-episode readouts of step 6
# and of cs3's stored episodes (drc j3525), the paired raw quantities and the three-seed paired S_B table step 6 - cs3.
# Stop: touch lab27/step6/STOP (measurement stopped, per-decision checkpoints kept, exit 0).
# Exit codes: 0 measured (+ tables), or STOP; 2 files changed (MD5SUMS_s2 / MD5SUMS_s6); 3 step 6 not trained / GPUs not
# free; 75 chain USR1 (resumable: the rerun resumes the measurement from its checkpoints); other = eval_lab27s6.sh's rc.
set -uo pipefail
W=/project/community/wxu2; S6=$W/dopt_b1_9b/lab27/step6; S2=$W/dopt_b1_9b/lab27/step2; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}; T=$S6/work
log() { echo "=== $(date '+%F %T') [86_evallab27s6_9b] $*"; }
# chain USR1 boundary (dopt_sft/code/usr1_boundary.sh, coordinator 12-12): a stage started after this job's USR1 exits 75 at once
# (the chain ends); this stage's own rc=138 marker of the boundary becomes an rc=75 marker (resumable); stop_ep ends every
# process of the work before the stage exits
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; exit 2; }
. $UB
ub_guard 86_evallab27s6_9b
[ -e $S6/STOP ] && { log "lab27/step6/STOP present: nothing to do"; exit 0; }
(cd $S2 && md5sum -c --quiet MD5SUMS_s2) && (cd $S6 && md5sum -c --quiet MD5SUMS_s6) || { log "ABORT: MD5SUMS_s2 / MD5SUMS_s6 check failed"; exit 2; }
[ -e $T/TRAIN_DONE ] || { log "ABORT: $T/TRAIN_DONE missing; stage 85 has not finished"; exit 3; }
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || { log "ABORT: $busy GPU(s) still hold >= 5 GB after 10 min: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; exit 3; }
START=/tmp/86_evallab27s6_start_${SLURM_JOB_ID:-$$}; touch $START
log "start: eval_lab27s6.sh on GPUs ${CUDA_VISIBLE_DEVICES:-?}"
setsid bash $S6/eval_lab27s6.sh &
EP=$!
stop_ep() {   # usr1_boundary.sh: TERM to the work, then to every process below it (torchrun's training processes run in sessions
               # of their own), KILL leftovers; returns when none is left and no process of ours holds a GPU of this job
  ub_stop_tree 86_evallab27s6_9b $EP
  rm -f $START
}
while kill -0 $EP 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping the measurement (resumable)"
    ub_fix_marker 86_evallab27s6_9b; stop_ep; ub_fix_marker 86_evallab27s6_9b; exit 75
  fi
  if [ -e $S6/STOP ]; then
    log "lab27/step6/STOP: stopping the measurement (checkpoints kept)"
    stop_ep; exit 0
  fi
  sleep 30
done
wait $EP; rc=$?
rm -f $START
log "eval_lab27s6.sh rc=$rc"
exit $rc
