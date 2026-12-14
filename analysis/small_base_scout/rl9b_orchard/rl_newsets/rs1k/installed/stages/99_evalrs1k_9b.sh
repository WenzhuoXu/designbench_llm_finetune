#!/bin/bash
# 99_evalrs1k_9b = stage 88 (header below) for rs1k (98_rs1k_9b: rs1 with KL 0.05 to cs3): the checkpoint the run
# stops at, by rs1_prep/eval_rs1k.sh, output dopt_b1_9b/rs1k_eval, paired with cs3's stored held-out episodes
# (rs1_prep/start_ref/cs3/{T1pub,T4,T3}); file list MD5SUMS_evalk. Stop: touch dopt_b1_9b/rs1k_eval/STOP.
# Chain stage (dopt_sft/chain_v3.sh): rs1's one held-out measurement at the stop (coordinator's specification 12-13, item
# 7: "T1pub (4 circuits), T4 v4.2 (10 problems) and T3 held-out, 3 seeds, paired with the start model's stored episodes,
# S_B with the before/after-both-feasible split; the stage's target is the before part") on this chain job's 4 H100s
# right after 87_rs1_9b. Runs dopt_b1_9b/rs1_prep/eval_rs1k.sh: the last rs1 checkpoint merged on the run's start model
# (node /tmp), harness_rs1 and the T1pub solver stack with cs3's settings, seeds 0-2 of the 4 + 10 + 10 held-out
# problems; a family without stored start-model episodes is measured on the start model too; then readouts_rs1k.sh
# (per-episode readouts, paired raw quantities, three-seed paired S_B tables rs1 - start with the (a) / (b) split) into
# dopt_b1_9b/rs1k_eval/tables.
# Stop: touch dopt_b1_9b/rs1k_eval/STOP (measurement stopped, per-decision checkpoints kept, exit 0).
# Exit codes: 0 measured (+ tables), or STOP; 2 files changed (MD5SUMS_evalk) / usr1_boundary.sh missing; 3 rs1 not
# stopped (rs1k/DONE missing) / GPUs not free; 75 chain USR1 (resumable: the rerun resumes the measurement from its
# checkpoints); other = eval_rs1k.sh's rc.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/rs1_prep; EVD=$R9/rs1k_eval; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
ME=99_evalrs1k_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; exit 2; }
. $UB
ub_guard $ME
[ -e $EVD/STOP ] && { log "rs1k_eval/STOP present: nothing to do"; exit 0; }
(cd $P && md5sum -c --quiet MD5SUMS_evalk) || { log "ABORT: MD5SUMS_evalk check failed"; exit 2; }
[ -e $R9/rs1k/DONE ] || { log "ABORT: $R9/rs1k/DONE missing; stage 98 has not stopped"; exit 3; }
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || { log "ABORT: $busy GPU(s) still hold >= 5 GB after 10 min: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; exit 3; }
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START
mkdir -p $EVD
log "start: eval_rs1k.sh on GPUs ${CUDA_VISIBLE_DEVICES:-?}"
setsid bash $P/eval_rs1k.sh &
EP=$!
stop_ep() { ub_stop_tree $ME $EP; rm -f $START; }
while kill -0 $EP 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping the measurement (resumable)"
    ub_fix_marker $ME; stop_ep; ub_fix_marker $ME; exit 75
  fi
  if [ -e $EVD/STOP ]; then
    log "rs1k_eval/STOP: stopping the measurement (checkpoints kept)"
    stop_ep; exit 0
  fi
  sleep 30
done
wait $EP; rc=$?
rm -f $START
log "eval_rs1k.sh rc=$rc"
exit $rc
