#!/bin/bash
# imp1 (path stage 5): the CPU steps of the build, run on the chain node beside the running stage:
#   srun --overlap --jobid <chain job> -n 1 -c 8 nice -n 19 bash node_steps.sh STEP [ARGS]
# At most 8 worker processes, no GPU, nothing written outside imp1_prep (and the pool directory named by `assemble`).
#   reward  [DRC_POOL]        check_reward.py on the improve starts of lab27/t1c/pool2 (T1pub), lab27/r5work/pool (T2pub)
#                             and DRC_POOL (T1pub) -> imp1_prep/check_reward.{json,no_prefix,log}
#   drcpool SRC_ROOT OUT PROBLEMS   the prefix pool of the drc shards' episodes (SRC_ROOT/<method>/<pid>__s<seed>.jsonl):
#                             every call re-solved with the T1pub stack, cut only on result differences (12-13 rule),
#                             improve prefixes only -> OUT (pool.jsonl last)
#   assemble OUT [DRC_POOL]   scripts/make_pool_rs1.py -> OUT (built as OUT.tmp, renamed when complete)
#   sampler POOL              check_sampler.py with the run's python on POOL -> imp1_prep/check_sampler.log
#   t2check                   the host solver line of the T2pub train file (dopt.solver_check --per source --n 1)
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/imp1_prep
IMPL=${IMP1_IMPL:-$R9/impl_imp1.tmp}; [ -d $IMPL ] || IMPL=$R9/impl_imp1
H=$R9/harness_rs1; B=$W/dopt/solvers; T1C=$R9/lab27/t1c
T1TRAIN=$T1C/data/train.jsonl; T2TRAIN=$R9/lab27/r5/data/T2pub_v1_train.jsonl; T4TRAIN=$R9/lab27/r5/data/T4_v42_train_prelim.jsonl
TOK=$W/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
export PYTHONDONTWRITEBYTECODE=1
bundle_env() {
  source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
  export DOPT_CODE=$H PYTHONPATH=$H:$IMPL PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
  TMPD=/tmp/imp1_prep_${SLURM_JOB_ID:-x}_$$; mkdir -p $TMPD/agf
  export DOPT_AGFEAS=$T1C/stack/agfeas AGF_TMP=$TMPD/agf
}
step=${1:-}; shift || true
echo "=== $(date '+%F %T') [imp1 $step] on $(hostname -s), impl $IMPL, args: $*"
case "$step" in
reward)
  bundle_env
  $DOPT_PYTHON -c "import dopt_rl.harness_worker, dopt_rl.reward as r; print('import ok under', __import__('sys').executable, sorted(r.LOG_IMPROVE))" || exit 6
  SRC="$T1C/pool2:T1pub $R9/lab27/r5work/pool:T2pub"; [ -n "${1:-}" ] && SRC="$SRC $1:T1pub"
  $DOPT_PYTHON $P/check_reward.py $P/check_reward ${IMP1_WORKERS:-8} $SRC; rc=$?
  rm -rf $TMPD; echo "=== $(date '+%F %T') [imp1 reward] rc=$rc"; exit $rc ;;
drcpool)
  bundle_env
  SRC=$1; OUT=$2; PROB=$3
  [ -e $OUT ] && { echo "ABORT: $OUT exists"; exit 2; }
  rm -rf $OUT.tmp; mkdir -p $OUT.tmp
  # IMP1_POOL_PHASE (default improve; "both" = no phase filter) and DOPT_POOL_ALLOW_UNFINISHED=1 (logs without a footer,
  # as the compact logs of a pool's episodes/ are) come from the caller's environment: the builder check on pool2's logs
  export DOPT_POOL_CUT=result DOPT_POOL_PHASE=${IMP1_POOL_PHASE:-improve}
  [ "$DOPT_POOL_PHASE" = both ] && unset DOPT_POOL_PHASE
  echo "cut $DOPT_POOL_CUT, phase ${DOPT_POOL_PHASE:-both}, allow unfinished ${DOPT_POOL_ALLOW_UNFINISHED:-0}"
  $DOPT_PYTHON $P/pool_build_imp1.py --problems $PROB --runs $SRC --tokenizer $TOK --out $OUT.tmp \
    --k-calls 2 --answer-cap 1024 --think-budget 8000 --k-recent 3 --workers ${IMP1_WORKERS:-8}; rc=$?
  [ $rc -eq 0 ] && [ -s $OUT.tmp/pool.jsonl ] && mv $OUT.tmp $OUT
  rm -rf $TMPD; echo "=== $(date '+%F %T') [imp1 drcpool] rc=$rc"; exit $rc ;;
assemble)
  OUT=$1; DRC=${2:-}
  ARGS=(--out $OUT --copy --src $R9/pool_rs1:T1pub/repair,T3/repair,T4/repair --src $T1C/pool2:T1pub/improve
        --src $R9/lab27/r5work/pool:T2pub/improve)
  [ -n "$DRC" ] && ARGS+=(--src $DRC:T1pub/improve)
  ARGS+=(--train T1pub=$T1TRAIN:09e6aa46 --train T4=$T4TRAIN:1e240211 --train T2pub=$T2TRAIN:8357afcf --asis T3
         --expect T1pub=9 --expect T2pub=50 --expect T4=38 --expect T3=146 --no-prefix-file $P/check_reward.no_prefix)
  echo "make_pool_rs1.py ${ARGS[*]}"
  python3 $IMPL/scripts/make_pool_rs1.py "${ARGS[@]}"; rc=$?
  echo "=== $(date '+%F %T') [imp1 assemble] rc=$rc"; exit $rc ;;
sampler)
  POOL=$1
  source $B/env.sh
  export PYTHONPATH=$H:$IMPL HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
  $W/envs/verl/bin/python $P/check_sampler.py $IMPL $POOL $R9/impl_rs1k $R9/pool_rs1; rc=$?
  echo "=== $(date '+%F %T') [imp1 sampler] rc=$rc"; exit $rc ;;
lsearch)
  # lsearch IN OUT CACHE [WORKERS] [PROBLEMS]: dopt_rl.lsearch on stored designs (uncounted ngspice calls, T1pub stack)
  bundle_env
  [ -n "${IMP1_HARNESS:-}" ] && { H=$IMP1_HARNESS; export DOPT_CODE=$H PYTHONPATH=$H:$IMPL; }
  cd $IMPL
  $DOPT_PYTHON -m dopt_rl.lsearch --harness $H --problems ${5:-$T1TRAIN} --in $1 --out $2 --cache $3 --workers ${4:-4}; rc=$?
  rm -rf $TMPD; echo "=== $(date '+%F %T') [imp1 lsearch] rc=$rc"; exit $rc ;;
t2check)
  bundle_env
  cd $H
  $DOPT_PYTHON -m dopt.solver_check $T2TRAIN --per source --n 1 --out $P/t2check_$(hostname -s).json; rc=$?
  rm -rf $TMPD; echo "=== $(date '+%F %T') [imp1 t2check] rc=$rc"; exit $rc ;;
*) echo "unknown step '$step'"; exit 2 ;;
esac
