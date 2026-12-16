#!/bin/bash
# imp1: drc_pool_inc.py run --feasible-only on the chain node (srun --overlap --jobid <chain job> -n 1 -c N nice -n 19 bash drc_inc_step2.sh N)
set -uo pipefail
# problems: imp1_prep/drc_problems.jsonl = the problem records the drc episodes ran on (their headers; spec equal to
# lab27/t1c/data/train.jsonl; the scoring-only fields witnesses_private / ordinary_rule / better_previous differ)
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/imp1_prep; B=$W/dopt/solvers; H=$R9/harness_rs1; IMPL=$R9/impl_imp1
TOK=$W/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H:$IMPL PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export DOPT_POOL_CUT=result DOPT_POOL_PHASE=improve
TMPD=/tmp/imp1_drcinc_${SLURM_JOB_ID:-x}_$$; mkdir -p $TMPD/agf; export DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas AGF_TMP=$TMPD/agf
echo "=== $(date '+%F %T') drc inc on $(hostname -s)"
$DOPT_PYTHON $P/up2/drc_pool_inc.py run --problems $P/drc_problems.jsonl --runs $P/drc_src --tokenizer $TOK \
  --out $P/pool_drc_inc --workers ${1:-10} --feasible-only; rc=$?
rm -rf $TMPD; echo "=== $(date '+%F %T') drc inc rc=$rc"; exit $rc
