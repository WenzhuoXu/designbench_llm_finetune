#!/bin/bash
# imp1d build check of the spawn path (check_one.py), on the chain node, nice 19, one CPU.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; D=$R9/imp1d_prep; B=$W/dopt/solvers; H=$R9/harness_rs1; IMPL=$R9/impl_imp1d
source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H:$IMPL PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
TMPD=/tmp/imp1d_chk_${SLURM_JOB_ID:-x}_$$; mkdir -p $TMPD/agf; export DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas AGF_TMP=$TMPD/agf
export DOPT_LS_SLOTS=1 DOPT_LS_SLOT_DIR=$TMPD/slots
rm -rf $D/check_cache; mkdir -p $D/check_cache
echo "=== $(date '+%F %T') [check] on $(hostname -s)"
cd $IMPL && $DOPT_PYTHON $D/build/check_one.py $R9/pool_imp1c $R9/imp1/lsearch_cache $D/check_cache; rc=$?
rm -rf $TMPD; [ $rc -eq 0 ] && touch $D/check.ok
echo "=== $(date '+%F %T') [check] rc=$rc"; exit $rc
