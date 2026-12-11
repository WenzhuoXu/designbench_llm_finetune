#!/bin/bash
# cap5fv2 = stage 69 (coordinator 12-11 late morning): 67_evalcap5fv_9b.sh with new names only (run dir cap5fv2, repo_meas_cap5fv2,
# eval files eval_cap5fv2, stage name cap5fv2). 67_evalcap5fv_9b.sh:
# DRAFT, NOT INSTALLED (coordinator 12-11 phase 2 item 8). Chain stage (dopt_sft/chain_v3.sh): held-out measurement of cap5fv2's
# final checkpoint (stage 69) = 65_evalcap4v_9b.sh with the stage cap4v -> cap5fv2: on the chain job's 4 H100s after
# 68_cap5fv2_9b ends, rl9beval_orch/eval_orch_cap5fv2.sh (4 TP1 vLLM servers, CONC 30 per family: seeds 0-2 of all 40 problems;
# the adapter converted and merged on the stage-68 start model from cap5fv2/SEEDED_FROM.json; T4 with the hand-off sentence
# through rl9beval_orch/drc/repo_meas_cap5fv2; tables seed3_vs_cs3 and seed3_vs_start by code/run_seed3_orch_cap5fv2.sh; Drive
# backup of the measurement and of the T4 episode bundle stage69_cap5fv2_<N> for the finished-value scoring on trace).
# The three eval files are copied from cap5fv_prep/eval_cap5fv2 into rl9beval_orch and rl9beval_orch/code when absent there (new
# names; nothing of stages 63/65 is touched); repo_meas_cap5fv2 must exist with its HARNESS_CAP5FV2.md5.
# Exit codes: 0 measured + tables + T4 bundle; 3 cap5fv2 not finished / GPUs not free; 4 an eval file differs from
# cap5fv_prep/eval_cap5fv2 or repo_meas_cap5fv2 fails its md5s; 75 chain USR1 (resumable: the rerun skips convert / merge and the
# measurement resumes from its per-decision checkpoints); other = eval_orch_cap5fv2.sh's rc.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; E=$R9/rl9beval_orch; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}; P=$R9/cap5fv_prep/eval_cap5fv2
HM=$E/drc/repo_meas_cap5fv2
log() { echo "=== $(date '+%F %T') [69_evalcap5fv2_9b] $*"; }
[ -f $R9/cap5fv2/DONE ] || { log "ABORT: $R9/cap5fv2/DONE missing; cap5fv2 has not finished"; exit 3; }
[ -s $R9/cap5fv2/SEEDED_FROM.json ] || { log "ABORT: $R9/cap5fv2/SEEDED_FROM.json (start pair) missing"; exit 3; }
N=$(tr -dc 0-9 < $R9/cap5fv2/ckpt_gpg/latest_checkpointed_iteration.txt 2>/dev/null)
[ -n "$N" ] && [ "$N" -gt 0 ] && [ -d $R9/cap5fv2/ckpt_gpg/global_step_$N/actor ] \
  || { log "ABORT: cap5fv2 final checkpoint '$N' missing"; exit 3; }
[ -f $HM/dopt/FORMAT_V2 ] && (cd $HM && md5sum -c --quiet HARNESS_CAP5FV2.md5) \
  || { log "ABORT: $HM missing or fails HARNESS_CAP5FV2.md5"; exit 4; }
for f in eval_orch_cap5fv2.sh code/measure_orch_cap5fv2.sh code/measure_orch_cap5fv2.sh.md5 code/run_seed3_orch_cap5fv2.sh; do
  [ -e $E/$f ] || { cp $P/$(basename $f) $E/$f.tmp.$$ && mv $E/$f.tmp.$$ $E/$f; } || { log "ABORT: install of $f failed"; exit 4; }
  cmp -s $P/$(basename $f) $E/$f || { log "ABORT: $E/$f differs from $P/$(basename $f)"; exit 4; }
done
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || { log "ABORT: $busy GPU(s) still hold >= 5 GB after 10 min: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"; exit 3; }
START=/tmp/69_evalcap5fv2_start_${SLURM_JOB_ID:-$$}; touch $START
log "start: cap5fv2 final checkpoint step $N; start pair $(tr -d '\n' < $R9/cap5fv2/SEEDED_FROM.json | cut -c1-300); eval_orch_cap5fv2.sh on GPUs ${CUDA_VISIBLE_DEVICES:-?}"
STAGE=cap5fv2 N=$N NGPU=4 CONC=30 MAX_SEQS=64 WAIT_H=0 setsid bash $E/eval_orch_cap5fv2.sh &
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
log "eval_orch_cap5fv2.sh rc=$rc ($(tail -1 $E/LOG.txt | cut -c1-200))"
exit $rc
