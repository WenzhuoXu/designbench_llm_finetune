#!/bin/bash
# Chain stage (dopt_sft/chain_v3.sh): lab27 step 1 collection on this chain job's 4 H100s once stage 65 has ended (coordinator
# order 12-11 00:05: "prepare the lab27 Orchard collection to run on the chain's four H100s right after stage 65"). Runs
# dopt_b1_9b/lab27/lab27_chain.sh: the units of the preempt jobs 184816, 184817, 184818 and 184866 (Qwen3.8-27B TP2 and
# merged_run3 TP1 vLLM servers, lab27_collect.py clients) in the same run dir lab27/run. Units are claimed per file across every
# producer, run/done is checked before each claim (the drc run's done markers arrive there too), and each decision is
# checkpointed, so no producer repeats a unit that another has finished or holds. Chain order is by file name: a stage numbered
# 66-69 runs before this one.
# Exit codes: 0 no unit left that is not held by another live job; 2 lab27_chain.sh missing; 3 GPUs not free after 10 min;
# 75 chain USR1 (resumable: the successor chain job reruns this stage, which takes over this job's claims and resumes their
# per-decision checkpoints); other = lab27_chain.sh's rc (1 a client crashed with units left; 2/3/7 input or GPU checks).
set -uo pipefail
W=/project/community/wxu2; L=$W/dopt_b1_9b/lab27; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
log() { echo "=== $(date '+%F %T') [70_lab27_9b] $*"; }
[ -e $L/run/STOP ] && { log "lab27 run/STOP present: nothing to do"; exit 0; }
[ -s $L/lab27_chain.sh ] || { log "ABORT: $L/lab27_chain.sh missing"; exit 2; }
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || { log "ABORT: $busy GPU(s) still hold >= 5 GB after 10 min: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; exit 3; }
START=/tmp/70_lab27_start_${SLURM_JOB_ID:-$$}; touch $START
log "start: lab27_chain.sh on GPUs ${CUDA_VISIBLE_DEVICES:-?}"
setsid bash $L/lab27_chain.sh &
EP=$!
while kill -0 $EP 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping the collection (resumable)"
    kill -TERM $EP 2>/dev/null
    for i in $(seq 1 40); do kill -0 $EP 2>/dev/null || break; sleep 10; done
    kill -KILL -- -$EP 2>/dev/null
    rm -f $START; exit 75
  fi
  sleep 30
done
wait $EP; rc=$?
rm -f $START
log "lab27_chain.sh rc=$rc"
exit $rc
