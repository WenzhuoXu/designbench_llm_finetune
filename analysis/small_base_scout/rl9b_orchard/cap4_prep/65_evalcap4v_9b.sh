#!/bin/bash
# Chain stage (dopt_sft/chain_v3.sh): held-out measurement of cap4v's final checkpoint (stage 65; coordinator 12-09 build order
# edit 5: "held-out stage 65 (three seeds, as 63) follows"). 63_evalcap3_9b.sh with the stage cap3 -> cap4v: on this chain job's
# 4 H100s right after 64_cap4v_9b ends, rl9beval_orch/eval_orch_cap4v.sh (= eval_orch_cap3.sh; 4 TP1 vLLM servers, CONC 30 per
# family: seeds 0-2 of all 40 problems, least-loaded dispatch; tables seed3_vs_cs3 over cap1-cap4v and seed3_vs_cap3 by
# code/run_seed3_orch_cap4v.sh; Drive backup). Installed in dopt_sft/stages 12-09 22:35 (coordinator INSTALL CONFIRMED).
# The three cap4v eval files (made from cap3's by cap4_prep/eval_cap4v/make_eval_cap4v.sh; diffs beside them) are copied from
# cap4_prep/eval_cap4v into rl9beval_orch and rl9beval_orch/code when absent there (new names; nothing of cap3's is touched).
# Exit codes: 0 measured + tables; 3 cap4v not finished / GPUs not free; 4 an eval file differs from cap4_prep/eval_cap4v; 75 chain
# USR1 (resumable: the rerun skips convert / merge and the measurement resumes from its per-decision checkpoints); other =
# eval_orch_cap4v.sh's rc.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; E=$R9/rl9beval_orch; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}; P=$R9/cap4_prep/eval_cap4v
log() { echo "=== $(date '+%F %T') [65_evalcap4v_9b] $*"; }
[ -f $R9/cap4v/DONE ] || { log "ABORT: $R9/cap4v/DONE missing; cap4v has not finished"; exit 3; }
N3=$(tr -dc 0-9 < $R9/cap3/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null)
N=$(tr -dc 0-9 < $R9/cap4v/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null)
[ -n "$N" ] && [ -n "$N3" ] && [ "$N" -gt "$N3" ] && [ -d $R9/cap4v/ckpt_gpg/global_step_$N/actor ] \
  || { log "ABORT: cap4v final checkpoint '$N' missing or not past cap3's '$N3'"; exit 3; }
for f in eval_orch_cap4v.sh code/measure_orch_cap4v.sh code/measure_orch_cap4v.sh.md5 code/run_seed3_orch_cap4v.sh; do
  [ -e $E/$f ] || { cp $P/$(basename $f) $E/$f.tmp.$$ && mv $E/$f.tmp.$$ $E/$f; } || { log "ABORT: install of $f failed"; exit 4; }
  cmp -s $P/$(basename $f) $E/$f || { log "ABORT: $E/$f differs from $P/$(basename $f)"; exit 4; }
done
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || { log "ABORT: $busy GPU(s) still hold >= 5 GB after 10 min: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; exit 3; }
START=/tmp/65_evalcap4v_start_${SLURM_JOB_ID:-$$}; touch $START
log "start: cap4v final checkpoint step $N (cap3 final $N3); eval_orch_cap4v.sh on GPUs ${CUDA_VISIBLE_DEVICES:-?}"
STAGE=cap4v N=$N NGPU=4 CONC=30 MAX_SEQS=64 WAIT_H=0 setsid bash $E/eval_orch_cap4v.sh &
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
log "eval_orch_cap4v.sh rc=$rc ($(tail -1 $E/LOG.txt | cut -c1-200))"
exit $rc
