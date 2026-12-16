#!/bin/bash
# imp1: Flash-continuation prefixes on the chain node (srun --overlap --jobid <chain job> -n 1 -c 6 nice -n 19 bash flash_step.sh)
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/imp1_prep; B=$W/dopt/solvers; H=$R9/harness_rs1; IMPL=$R9/impl_imp1.tmp
TOK=$W/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
OUT=$P/pool_flash
[ -e $OUT ] && { echo "ABORT: $OUT exists"; exit 2; }
source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H:$IMPL PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 DOPT_POOL_PHASE=improve
TMPD=/tmp/imp1_flash_${SLURM_JOB_ID:-x}_$$; mkdir -p $TMPD/agf; export DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas AGF_TMP=$TMPD/agf
echo "=== $(date '+%F %T') flash prefixes on $(hostname -s)"
rm -rf $OUT.tmp
$DOPT_PYTHON $P/up2/flash_pool_imp1.py --problems $R9/lab27/t1c/data/train.jsonl --flash $P/flash/C --tokenizer $TOK \
  --out $OUT.tmp --workers ${IMP1_WORKERS:-6}; rc=$?
[ $rc -eq 0 ] && [ -s $OUT.tmp/pool.jsonl ] && mv $OUT.tmp $OUT
rm -rf $TMPD; echo "=== $(date '+%F %T') flash rc=$rc"; exit $rc
