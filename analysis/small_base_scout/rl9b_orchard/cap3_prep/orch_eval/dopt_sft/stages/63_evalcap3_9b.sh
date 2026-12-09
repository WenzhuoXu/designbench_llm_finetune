#!/bin/bash
# Chain stage (dopt_sft/chain_v3.sh). INSTALLED 12-09 (coordinator 10:50, item 3; owner: held-out evals move from drc to
# Orchard): the held-out measurement of cap3's final checkpoint on this chain job's 4 H100s, right after 62_cap3_9b ends,
# so it needs no queue. Runs dopt_b1_9b/rl9beval_orch/eval_orch_cap3.sh (= eval_orch_cap2.sh, the cap2 measurement in the
# general queue, with 4 TP1 vLLM servers, one per GPU, CONC 30 per family: seeds 0-2 of all 40 problems at once, least-loaded
# dispatch; drc's measure script with paths only; outputs compare_s3, seed3_vs_cs3, seed3_vs_cap2; Drive backup).
# Exit codes: 0 measured + tables; 3 cap3 not finished / GPUs not free; 75 chain USR1 (resumable: the rerun skips convert /
# merge and the measurement resumes from its per-decision checkpoints); other = eval_orch_cap3.sh's rc.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; E=$R9/rl9beval_orch; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
log() { echo "=== $(date '+%F %T') [63_evalcap3_9b] $*"; }
[ -f $R9/cap3/DONE ] || { log "ABORT: $R9/cap3/DONE missing; cap3 has not finished"; exit 3; }
N=$(tr -dc 0-9 < $R9/cap3/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null)
[ -n "$N" ] && [ "$N" -gt 44 ] && [ -d $R9/cap3/ckpt_gpg/global_step_$N/actor ] || { log "ABORT: cap3 final checkpoint '$N' missing"; exit 3; }
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || { log "ABORT: $busy GPU(s) still hold >= 5 GB after 10 min: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; exit 3; }
START=/tmp/63_evalcap3_start_${SLURM_JOB_ID:-$$}; touch $START
log "start: cap3 final checkpoint step $N; eval_orch_cap3.sh on GPUs ${CUDA_VISIBLE_DEVICES:-?}"
STAGE=cap3 N=$N NGPU=4 CONC=30 MAX_SEQS=64 WAIT_H=0 setsid bash $E/eval_orch_cap3.sh &
EP=$!
while kill -0 $EP 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping the measurement (resumable)"
    kill -TERM $EP 2>/dev/null
    for i in $(seq 1 40); do kill -0 $EP 2>/dev/null || break; sleep 10; done
    rm -f $START; exit 75
  fi
  sleep 30
done
wait $EP; rc=$?
rm -f $START
log "eval_orch_cap3.sh rc=$rc ($(tail -1 $E/LOG.txt | cut -c1-200))"
exit $rc
