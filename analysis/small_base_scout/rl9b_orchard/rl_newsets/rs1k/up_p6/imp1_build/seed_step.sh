#!/bin/bash
# imp1: seed-cache steps on the chain node (srun --overlap --jobid <chain job> -n 1 -c N nice -n 19 bash seed_step.sh STEP ...)
#   in   OUT.jsonl POOL_DIR...   mk_seed_in.py (restores only)
#   run  IN.jsonl OUT.jsonl CACHE WORKERS   dopt_rl.lsearch on the rows (uncounted ngspice calls)
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; B=$W/dopt/solvers; H=$R9/harness_rs1; IMPL=$R9/impl_imp1; T1=$R9/lab27/t1c/data/train.jsonl
source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H:$IMPL PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
TMPD=/tmp/imp1_seed_${SLURM_JOB_ID:-x}_$$; mkdir -p $TMPD/agf; export DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas AGF_TMP=$TMPD/agf
step=$1; shift
echo "=== $(date '+%F %T') [seed $step] on $(hostname -s): $*"
case $step in
in)  out=$1; shift; $DOPT_PYTHON $R9/imp1_prep/up2/mk_seed_in.py $out $T1 "$@"; rc=$? ;;
run) cd $IMPL && $DOPT_PYTHON -m dopt_rl.lsearch --harness $H --problems $T1 --in $1 --out $2 --cache $3 --workers ${4:-8}; rc=$? ;;
*) echo "unknown step"; rc=2 ;;
esac
rm -rf $TMPD; echo "=== $(date '+%F %T') [seed $step] rc=$rc"; exit $rc
