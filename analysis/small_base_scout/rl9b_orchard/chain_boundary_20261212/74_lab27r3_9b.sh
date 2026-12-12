#!/bin/bash
# lab27 ROUND 3 (coordinator 12-12: after stage 73, shared with drc): 71_lab27r2_9b.sh with run2 -> run3, lab27_chain_r2.sh -> lab27_chain_r3.sh, 71 -> 74. Stop without loss: touch lab27/run3/STOP (the stage exits 0 and the chain moves on).
# Chain stage (dopt_sft/chain_v3.sh): lab27 round 2 collection on this chain job's 4 H100s after stage 70 (round 1)
# (coordinator order 12-11 17:10: "keep the chain's four H100s working when lab27 round 1 ends"). Runs
# dopt_b1_9b/lab27/lab27_chain_r3.sh: states_lab27_r2.jsonl (800 states, round 1's draw rule, disjoint from round 1) in the
# run dir lab27/run3, same collection as round 1 (27B 2 samples, cs3 4 samples, 6 calls). Units are claimed per file,
# run3/done is checked before each claim (drc's round-2 done markers arrive there), each decision is checkpointed.
# Stop without loss: touch lab27/run3/STOP. Within 30 s this stage stops the collection (TERM, as on chain USR1; every
# finished decision stays in its checkpoint, claims go stale and are taken over by the next run) and exits 0, so the
# chain moves on to the next stage. Rerunning the collection later resumes every unit from its checkpoint.
# Exit codes: 0 no unit left that is not held by another live job, or run3/STOP; 2 lab27_chain_r3.sh missing; 3 GPUs not
# free after 10 min; 75 chain USR1 (resumable: the successor chain job reruns this stage); other = lab27_chain_r3.sh's rc.
set -uo pipefail
W=/project/community/wxu2; L=$W/dopt_b1_9b/lab27; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
log() { echo "=== $(date '+%F %T') [74_lab27r3_9b] $*"; }
# chain USR1 boundary (dopt_sft/code/usr1_boundary.sh, coordinator 12-12): a stage started after this job's USR1 exits 75 at once
# (the chain ends); this stage's own rc=138 marker of the boundary becomes an rc=75 marker (resumable); stop_ep ends every
# process of the work before the stage exits
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; exit 2; }
. $UB
ub_guard 74_lab27r3_9b
[ -e $L/run3/STOP ] && { log "lab27 run3/STOP present: nothing to do"; exit 0; }
[ -s $L/lab27_chain_r3.sh ] || { log "ABORT: $L/lab27_chain_r3.sh missing"; exit 2; }
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || { log "ABORT: $busy GPU(s) still hold >= 5 GB after 10 min: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; exit 3; }
START=/tmp/74_lab27r3_start_${SLURM_JOB_ID:-$$}; touch $START
log "start: lab27_chain_r3.sh on GPUs ${CUDA_VISIBLE_DEVICES:-?}"
setsid bash $L/lab27_chain_r3.sh &
EP=$!
stop_ep() {   # usr1_boundary.sh: TERM to the work, then to every process below it (torchrun's training processes run in sessions
               # of their own), KILL leftovers; returns when none is left and no process of ours holds a GPU of this job
  ub_stop_tree 74_lab27r3_9b $EP
  rm -f $START
}
while kill -0 $EP 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping the collection (resumable)"
    ub_fix_marker 74_lab27r3_9b; stop_ep; ub_fix_marker 74_lab27r3_9b; exit 75
  fi
  if [ -e $L/run3/STOP ]; then
    log "run3/STOP: stopping the collection (per-decision checkpoints kept; resumable)"
    stop_ep; exit 0
  fi
  sleep 30
done
wait $EP; rc=$?
rm -f $START
log "lab27_chain_r3.sh rc=$rc"
exit $rc
