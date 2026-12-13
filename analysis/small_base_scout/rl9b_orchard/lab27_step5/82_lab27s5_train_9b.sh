#!/bin/bash
# Chain stage (dopt_sft/chain_v3.sh): lab27 step 5, training (coordinator 12-13: "stage 82 = step-5 training on A + B + C";
# init cs3 adapter, trainer settings as step 4). A = round-5 screened rows (T4 on rev2, T2pub; round 4's rule), B = rounds 1-4
# screened T4 rows kept on rev2 (screening rule, PARENT path, parent feasibility + incumbent identity), C = rows_r3 mix-in
# (T3 all, T4 kept on rev2, T1 on the nine T1pub train circuits, old T2 none). Runs dopt_b1_9b/lab27/step5/lab27s5_train.sh
# (round-5 score -> rows -> [hold if A has < 100 T2pub rows] -> train -> Drive copy; every step skips when its output exists;
# the training resumes from its newest COMPLETE checkpoint, written every 10 steps).
# Stop: touch lab27/step5/STOP; within 30 s the running step is stopped (TERM; checkpoints kept) and the stage exits 0.
# Exit codes: 0 trained (adapter on Drive), or STOP; 2 files changed (MD5SUMS_s2 / MD5SUMS_s5 / SHA1SUMS_bc); 3 GPUs not
# free after 10 min; 4 round 5 not complete; 5 held for the T2pub yield; 75 chain USR1 (resumable); other = lab27s5_train.sh's rc.
set -uo pipefail
W=/project/community/wxu2; S5=$W/dopt_b1_9b/lab27/step5; S2=$W/dopt_b1_9b/lab27/step2; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
log() { echo "=== $(date '+%F %T') [82_lab27s5_train_9b] $*"; }
# chain USR1 boundary (dopt_sft/code/usr1_boundary.sh, coordinator 12-12): a stage started after this job's USR1 exits 75 at once
# (the chain ends); this stage's own rc=138 marker of the boundary becomes an rc=75 marker (resumable); stop_ep ends every
# process of the work before the stage exits
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; exit 2; }
. $UB
ub_guard 82_lab27s5_train_9b
[ -e $S5/STOP ] && { log "lab27/step5/STOP present: nothing to do"; exit 0; }
(cd $S2 && md5sum -c --quiet MD5SUMS_s2) && (cd $S5 && md5sum -c --quiet MD5SUMS_s5) || { log "ABORT: MD5SUMS_s2 / MD5SUMS_s5 check failed"; exit 2; }
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || { log "ABORT: $busy GPU(s) still hold >= 5 GB after 10 min: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; exit 3; }
START=/tmp/82_lab27s5_start_${SLURM_JOB_ID:-$$}; touch $START
log "start: lab27s5_train.sh on GPUs ${CUDA_VISIBLE_DEVICES:-?}"
setsid bash $S5/lab27s5_train.sh &
EP=$!
stop_ep() {   # usr1_boundary.sh: TERM to the work, then to every process below it (torchrun's training processes run in sessions
               # of their own), KILL leftovers; returns when none is left and no process of ours holds a GPU of this job
  ub_stop_tree 82_lab27s5_train_9b $EP
  rm -f $START
}
while kill -0 $EP 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping (resumable from the newest checkpoint)"
    ub_fix_marker 82_lab27s5_train_9b; stop_ep; ub_fix_marker 82_lab27s5_train_9b; exit 75
  fi
  if [ -e $S5/STOP ]; then
    log "lab27/step5/STOP: stopping (checkpoints kept; resumable)"
    stop_ep; exit 0
  fi
  sleep 30
done
wait $EP; rc=$?
rm -f $START
log "lab27s5_train.sh rc=$rc"
exit $rc
