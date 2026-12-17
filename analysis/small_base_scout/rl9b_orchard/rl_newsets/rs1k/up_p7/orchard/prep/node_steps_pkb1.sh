#!/bin/bash
# pkb1 (path stage 6): the CPU steps of the pool build, run on the chain node beside the running stage:
#   srun --overlap --jobid <chain job> -n 1 -c 8 nice -n 19 bash node_steps_pkb1.sh STEP [ARGS]
# At most 8 worker processes, no GPU, nothing written outside pkb1_prep and the pool directory named.
#   newpool SRC_ROOTS OUT   the prefix pool of the drc collection's episodes (SRC_ROOTS: space-separated
#                           episodes_<F> directories holding <method>/<pid>__s<seed>.jsonl), built by imp1's builder
#                           (imp1_prep/pool_build_imp1.py, read only): every call re-solved, cut only on result
#                           differences (the 12-13 rule, STAGE6_GEMINI.md 2.1), both phases, k_calls 2 (as the stored
#                           pools), problems = T4 v4.2 train (50) + the 40 admitted boards, T3 train (50), T1pub train (9)
#   assemble OUT NEWPOOL    impl_pkb1/scripts/make_pool_pkb1.py -> OUT (built as OUT.tmp, renamed when complete)
#   place BUILT             copy BUILT to dopt_b1_9b/pool_pkb1 (sha1 and every file checked), write pkb1_prep/SPEC.env
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; PK=$R9/pkb1_prep
IMPL=${PKB1_IMPL:-$R9/impl_pkb1}
H=$R9/harness_rs1; B=$W/dopt/solvers; T1C=$R9/lab27/t1c
T1TRAIN=$T1C/data/train.jsonl; T4TRAIN=$R9/lab27/r5/data/T4_v42_train_prelim.jsonl; T4NEW=$PK/data/T4_new40_train.jsonl
T3TRAIN=$W/dopt/data/families/v4/T3/train.jsonl
TOK=$W/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
export PYTHONDONTWRITEBYTECODE=1
bundle_env() {
  source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
  export DOPT_CODE=$H PYTHONPATH=$H:$IMPL PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
  TMPD=/tmp/pkb1_prep_${SLURM_JOB_ID:-x}_$$; mkdir -p $TMPD/agf
  export DOPT_AGFEAS=$T1C/stack/agfeas AGF_TMP=$TMPD/agf
  export DOPT_T4D1_KIT=$R9/t4d1_prep/kit DOPT_PKB1_T3_KIT=$PK/kit_t3
}
step=${1:-}; shift || true
echo "=== $(date '+%F %T') [pkb1 $step] on $(hostname -s), impl $IMPL, args: $*"
case "$step" in
newpool)
  bundle_env
  SRC=$1; OUT=$2
  [ -e $OUT ] && { echo "ABORT: $OUT exists"; exit 2; }
  for f in "$T4TRAIN:1e240211" "$T4NEW:$(cut -c1-8 $PK/data/T4_new40_train.md5)" "$T3TRAIN:f94d8cbf" "$T1TRAIN:09e6aa46"; do
    [ "$(md5sum < ${f%%:*} | cut -c1-8)" = "${f##*:}" ] || { echo "ABORT: ${f%%:*} md5 is not ${f##*:}"; exit 2; }
  done
  rm -rf $OUT.tmp; mkdir -p $OUT.tmp
  export DOPT_POOL_CUT=result; unset DOPT_POOL_PHASE
  echo "cut $DOPT_POOL_CUT, both phases, sources $SRC"
  $DOPT_PYTHON $R9/imp1_prep/pool_build_imp1.py --problems $T4TRAIN $T4NEW $T3TRAIN $T1TRAIN --runs $SRC --tokenizer $TOK \
    --out $OUT.tmp --k-calls 2 --answer-cap 1024 --think-budget 8000 --k-recent 3 --workers ${PKB1_WORKERS:-8}; rc=$?
  [ $rc -eq 0 ] && [ -s $OUT.tmp/pool.jsonl ] && mv $OUT.tmp $OUT
  rm -rf $TMPD; echo "=== $(date '+%F %T') [pkb1 newpool] rc=$rc"; exit $rc ;;
assemble)
  bundle_env
  OUT=$1; NEW=$2
  ARGS=(--out $OUT --src $R9/pool_t4d1:T4/improve,T4/repair --src $R9/pool_imp1c:T1pub/improve,T1pub/repair,T3/repair
        --src $NEW:T4/improve,T4/repair,T3/improve,T1pub/improve,T1pub/repair
        --drop-problem T4_board_0048 T4_board_0070 --workers ${PKB1_WORKERS:-8})
  echo "make_pool_pkb1.py ${ARGS[*]}"
  $DOPT_PYTHON $IMPL/scripts/make_pool_pkb1.py "${ARGS[@]}"; rc=$?
  rm -rf $TMPD; echo "=== $(date '+%F %T') [pkb1 assemble] rc=$rc"; exit $rc ;;
place)
  SRC=$1; OUT=$R9/pool_pkb1
  [ -e $OUT ] && { echo "ABORT: $OUT exists"; exit 2; }
  [ -s $SRC/pool.jsonl ] && [ -s $SRC/pool.sha1 ] || { echo "ABORT: $SRC is not a built pool"; exit 2; }
  SHA=$(sha1sum < $SRC/pool.jsonl | cut -c1-40)
  [ "$SHA" = "$(cut -c1-40 $SRC/pool.sha1)" ] || { echo "ABORT: $SRC/pool.jsonl does not match its pool.sha1"; exit 3; }
  rm -rf $OUT.placing; cp -r $SRC $OUT.placing
  (cd $SRC && find . -type f | sort | xargs md5sum) > $PK/pool_built.md5
  (cd $OUT.placing && md5sum -c --quiet $PK/pool_built.md5) || { echo "ABORT: a file of the copy differs"; exit 3; }
  python3 -c "
import json, os, sys
d = sys.argv[1]
rows = [json.loads(l) for l in open(d + '/pool.jsonl')]
miss = sorted({r['log'] for r in rows if not os.path.exists(os.path.join(d, r['log']))})
print(len(rows), 'entries,', len({r['log'] for r in rows}), 'logs named,', len(miss), 'missing')
sys.exit(1 if miss else 0)" $OUT.placing || { echo "ABORT: a log is missing in the copy"; exit 3; }
  mv $OUT.placing $OUT
  { cat $PK/SPEC.env.template; echo "POOL_SHA1=$SHA"; } > $PK/.SPEC.env.new
  n=$(grep -c $'\r' $PK/.SPEC.env.new || true); [ "$n" = 0 ] || { echo "ABORT: CR in SPEC.env"; exit 3; }
  mv $PK/.SPEC.env.new $PK/SPEC.env
  echo "placed $OUT ($(wc -l < $OUT/pool.jsonl) prefixes, sha1 $SHA); $PK/SPEC.env written" ;;
*) echo "unknown step '$step'"; exit 2 ;;
esac
