#!/bin/bash
# imp1d: the pool-start local searches into imp1d_prep/lsearch_cache (same keys as the run cache: dopt_rl.lsearch of
# impl_imp1, identical to impl_imp1c's), detached on the chain node, nice 19:
#   (nohup srun --overlap --jobid <chain job> -n 1 -c N nice -n 19 bash pre_run.sh N > pre_run.log 2>&1 < /dev/null &)
# writes imp1d_prep/pre_out.jsonl, imp1d_prep/pre_run.ok on rc 0.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; D=$R9/imp1d_prep; B=$W/dopt/solvers; H=$R9/harness_rs1; IMPL=$R9/impl_imp1   # dopt_rl/lsearch.py identical to impl_imp1c's (only configs/s_table_imp1.json differs)
T1=$R9/lab27/t1c/data/train.jsonl
source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H:$IMPL PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
TMPD=/tmp/imp1d_pre_${SLURM_JOB_ID:-x}_$$; mkdir -p $TMPD/agf; export DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas AGF_TMP=$TMPD/agf
echo "=== $(date '+%F %T') [pre] on $(hostname -s), $1 workers"
python3 $D/up/pre_order.py $D/pre_in.jsonl $R9/imp1_prep/seed_in_a.jsonl $R9/imp1/lsearch_cache $R9/pool_imp1c/lsearch_seed $D/lsearch_cache
cd $IMPL && $DOPT_PYTHON -m dopt_rl.lsearch --harness $H --problems $T1 --in $D/pre_in.jsonl --out $D/pre_out.jsonl \
  --cache $D/lsearch_cache --workers ${1:-12}; rc=$?
rm -rf $TMPD; [ $rc -eq 0 ] && touch $D/pre_run.ok
echo "=== $(date '+%F %T') [pre] rc=$rc"; exit $rc
