#!/bin/bash
# Chain stage (dopt_sft/chain_v3.sh): lab27 step 8 training on the four H100 (training path of 12-14 23:55: cs3 -> lab27
# step 8 (SFT) -> rs1k (RL, start = step 8) -> t4d1). Stage 94's wrapper with the step-8 paths. Runs
# dopt_b1_9b/lab27/step8/lab27s8_train.sh: step 7's training step on the 11,416 step-8 rows (sha1 9b928884, built at
# install; no collection wait, no scoring, no row build, no held-out measurement), init cs3's adapter from step 0, 714
# steps of 16; a checkpoint every 10 steps, resumed from the newest COMPLETE one; every 50th to Drive. At its end: the
# final adapter and reports to Drive (lab27/step8/orchard_keep), the stored merged directory dopt_b1_9b/merged_lab27s8
# (MERGE.json, SHA1SUMS), and last rs1_prep/START_rs1k2.env, the file stage 98a waits for.
# Name: 98_0 sorts before 98a in the C locale and in a dictionary-order locale alike, so it is the first stage without
# a marker once stage 98 has ended.
# Stop: touch lab27/step8/STOP; within 30 s the running step is stopped (TERM; checkpoints kept) and the stage exits 0.
# Exit codes: 0 done (start file written), or STOP; 2 files changed (MD5SUMS_s2 / MD5SUMS_s8 / rows sha1); 3 GPUs not
# free after 10 min; 75 chain USR1 (resumable); other = lab27s8_train.sh's rc (4 init adapter, 5 merge or start file,
# 24 training).
set -uo pipefail
W=/project/community/wxu2; S8=$W/dopt_b1_9b/lab27/step8; S2=$W/dopt_b1_9b/lab27/step2; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
log() { echo "=== $(date '+%F %T') [98_0_lab27s8_train_9b] $*"; }
# chain USR1 boundary (dopt_sft/code/usr1_boundary.sh, coordinator 12-12): a stage started after this job's USR1 exits 75 at once
# (the chain ends); this stage's own rc=138 marker of the boundary becomes an rc=75 marker (resumable); stop_ep ends every
# process of the work before the stage exits
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; exit 2; }
. $UB
ub_guard 98_0_lab27s8_train_9b
[ -e $S8/STOP ] && { log "lab27/step8/STOP present: nothing to do"; exit 0; }
(cd $S2 && md5sum -c --quiet MD5SUMS_s2) && (cd $S8 && md5sum -c --quiet MD5SUMS_s8) || { log "ABORT: MD5SUMS_s2 / MD5SUMS_s8 check failed"; exit 2; }
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || { log "ABORT: $busy GPU(s) still hold >= 5 GB after 10 min: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; exit 3; }
START=/tmp/98_0_lab27s8_start_${SLURM_JOB_ID:-$$}; touch $START
log "start: lab27s8_train.sh on GPUs ${CUDA_VISIBLE_DEVICES:-?}"
setsid bash $S8/lab27s8_train.sh &
EP=$!
stop_ep() {   # usr1_boundary.sh: TERM to the work, then to every process below it (torchrun's training processes run in sessions
               # of their own), KILL leftovers; returns when none is left and no process of ours holds a GPU of this job
  ub_stop_tree 98_0_lab27s8_train_9b $EP
  rm -f $START
}
while kill -0 $EP 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping (resumable from the newest checkpoint)"
    ub_fix_marker 98_0_lab27s8_train_9b; stop_ep; ub_fix_marker 98_0_lab27s8_train_9b; exit 75
  fi
  if [ -e $S8/STOP ]; then
    log "lab27/step8/STOP: stopping (checkpoints kept; resumable)"
    stop_ep; exit 0
  fi
  sleep 30
done
wait $EP; rc=$?
rm -f $START
log "lab27s8_train.sh rc=$rc"
exit $rc
