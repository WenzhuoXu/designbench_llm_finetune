#!/bin/bash
# exr1 (path stage 8, coordinator 12-19 05:45): the CPU steps of the stage-8 build, run on the chain node beside the
# running stage:   srun --overlap --jobid <chain job> -n 1 -c N nice -n 19 bash node_steps_exr1.sh STEP
# No GPU; nothing written outside exr1_prep, the impl being built ($IMPL), pool_exr1(.tmp), merged_txr1g19 and exr1/.
#   merge      exr1_prep/merge_txr1g19.sh (txr1 step 19 merged on merged_pkb1g18, CPU)
#   pool       impl's scripts/make_pool_pkb1.py -> pool_exr1: pool_pkb1 (every cell, classes re-read by the same
#              pkval.end_class) + lab27/r5work/pool's T2pub improve prefixes (training airfoils only: 50 of the 60
#              instances, split_of; the held-out files are never read)
#   tables     impl's scripts/tables_exr1.py -> $IMPL/configs/q_table_exr1.json, s_table_exr1.json
#   prewarm    impl's scripts/t2cd_prewarm.py on the 50 training airfoils' design 0 -> exr1/t2cd_cache, timing in
#              exr1_prep/t2cd_prewarm.json
#   spec       exr1_prep/SPEC.env (FAMILIES, POOL_TRAIN, HOST_CHECK_FILES, POOL_SHA1)
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; X=$R9/exr1_prep
IMPL=${EXR1_IMPL:-$R9/impl_exr1.build}
H=$R9/harness_rs1; B=$W/dopt/solvers; T1C=$R9/lab27/t1c; PK=$R9/pkb1_prep
T2TRAIN=$R9/lab27/r5/data/T2pub_v1_train.jsonl
export PYTHONDONTWRITEBYTECODE=1
bundle_env() {
  source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
  export DOPT_CODE=$H PYTHONPATH=$H:$IMPL PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
  TMPD=/tmp/exr1_prep_${SLURM_JOB_ID:-x}_$$; mkdir -p $TMPD/agf
  export DOPT_AGFEAS=$T1C/stack/agfeas AGF_TMP=$TMPD/agf
  export DOPT_T4D1_KIT=$R9/t4d1_prep/kit DOPT_PKB1_T3_KIT=$PK/kit_t3
}
step=${1:-}; shift || true
echo "=== $(date '+%F %T') [exr1 $step] on $(hostname -s), impl $IMPL, args: $*"
case "$step" in
merge)
  bash $X/merge_txr1g19.sh; exit $? ;;
pool)
  bundle_env
  OUT=$R9/pool_exr1
  [ -e $OUT ] && { echo "ABORT: $OUT exists"; exit 2; }
  rm -rf $OUT.tmp
  ARGS=(--out $OUT.tmp --src $R9/pool_pkb1:T4/improve,T4/repair,T3/improve,T3/repair,T1pub/improve,T1pub/repair
        --src $R9/lab27/r5work/pool:T2pub/improve --workers ${EXR1_WORKERS:-16})
  echo "make_pool_pkb1.py ${ARGS[*]}"
  $DOPT_PYTHON $IMPL/scripts/make_pool_pkb1.py "${ARGS[@]}"; rc=$?
  if [ $rc -eq 0 ] && [ -s $OUT.tmp/pool.jsonl ]; then
    python3 - $OUT.tmp $T2TRAIN <<'EOF' || rc=3
import json, sys
d, tr = sys.argv[1], sys.argv[2]
train = {json.loads(l)["problem_id"] for l in open(tr) if l.strip()}
rows = [json.loads(l) for l in open(d + "/pool.jsonl")]
bad = sorted({r["problem_id"] for r in rows if r["family_id"] == "T2pub" and r["problem_id"] not in train})
print("T2pub entries", sum(1 for r in rows if r["family_id"] == "T2pub"), "problems",
      len({r["problem_id"] for r in rows if r["family_id"] == "T2pub"}), "outside the training split", bad)
sys.exit(1 if bad else 0)
EOF
    [ $rc -eq 0 ] && mv $OUT.tmp $OUT
  fi
  rm -rf $TMPD; echo "=== $(date '+%F %T') [exr1 pool] rc=$rc"; exit $rc ;;
tables)
  python3 $IMPL/scripts/tables_exr1.py $IMPL/configs/q_table_txr1.json $IMPL/configs/q_table_exr1.json \
    $IMPL/configs/s_table_exr1.json $R9/pool_pkb1:T3 $R9/lab27/r5work/pool:T2pub; exit $? ;;
prewarm)
  bundle_env
  export DOPT_T2CD_CACHE=$R9/exr1/t2cd_cache DOPT_LS_SLOTS=${EXR1_WORKERS:-16}
  mkdir -p $DOPT_T2CD_CACHE
  $DOPT_PYTHON $IMPL/scripts/t2cd_prewarm.py $T2TRAIN $X/t2cd_prewarm.json ${EXR1_WORKERS:-16}; rc=$?
  rm -rf $TMPD; echo "=== $(date '+%F %T') [exr1 prewarm] rc=$rc"; exit $rc ;;
spec)
  P=$R9/pool_exr1
  SHA=$(sha1sum < $P/pool.jsonl | cut -c1-40)
  [ "$SHA" = "$(cut -c1-40 $P/pool.sha1)" ] || { echo "ABORT: pool_exr1/pool.jsonl does not match its pool.sha1"; exit 3; }
  { grep -v '^POOL_SHA1=\|^FAMILIES=\|^POOL_TRAIN=\|^HOST_CHECK_FILES=\|^#' $PK/SPEC.env
    echo "# exr1 (path stage 8) spec, read by exr1_prep/run_98n_exr1.sh (written by node_steps_exr1.sh spec)"
    echo 'FAMILIES="T1pub T2pub T3 T4"'
    echo "POOL_TRAIN=\"$(. $PK/SPEC.env; echo $POOL_TRAIN) T2pub=$T2TRAIN:$(md5sum < $T2TRAIN | cut -c1-8)\""
    echo "HOST_CHECK_FILES=\"$(. $PK/SPEC.env; echo $HOST_CHECK_FILES) $T2TRAIN\""
    echo "POOL_SHA1=$SHA"; } > $X/.SPEC.env.new
  n=$(grep -c $'\r' $X/.SPEC.env.new || true); [ "$n" = 0 ] || { echo "ABORT: CR in SPEC.env"; exit 3; }
  mv $X/.SPEC.env.new $X/SPEC.env; cat $X/SPEC.env ;;
*) echo "unknown step '$step'"; exit 2 ;;
esac
