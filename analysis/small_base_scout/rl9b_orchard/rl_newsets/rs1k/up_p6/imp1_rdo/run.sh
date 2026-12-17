#!/bin/bash
# imp1 reward readout (read only), detached on the chain node:
#   (nohup srun --overlap --jobid 187461 -n 1 -c 1 nice -n 19 bash run.sh > run.log 2>&1 < /dev/null &)
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; D=$R9/imp1_rdo; B=$W/dopt/solvers; H=$R9/harness_rs1; IMPL=$R9/impl_imp1d
source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H:$IMPL PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
TMPD=/tmp/imp1_rdo_${SLURM_JOB_ID:-x}_$$; mkdir -p $TMPD/agf; export DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas AGF_TMP=$TMPD/agf
export DOPT_LS_CACHE=$R9/imp1/lsearch_cache DOPT_LS_SEED=$R9/pool_imp1c/lsearch_seed:$R9/imp1d_prep/lsearch_cache
export DOPT_LS_STABLE=$IMPL/configs/s_table_imp1.json
echo "=== $(date '+%F %T') [rdo] on $(hostname -s)"
cd $D && $DOPT_PYTHON $D/readout.py $R9/imp1 $R9/pool_imp1c $D/readout.json ${1:-6}; rc=$?
rm -rf $TMPD; [ $rc -eq 0 ] && touch $D/readout.ok
echo "=== $(date '+%F %T') [rdo] rc=$rc"; exit $rc
