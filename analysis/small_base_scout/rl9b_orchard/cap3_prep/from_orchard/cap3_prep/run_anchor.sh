#!/bin/bash
# cap3 item (4): T3 anchor search + reset bank on CPU (bundle pinned python = harness workers' numerics).
# ONLY="pid ..." restricts to some problems; OUT defaults to cap3_prep/anchor.
set -u
W=/project/community/wxu2
R9=$W/dopt_b1_9b
D=$R9/cap3_prep
OUT=${OUT:-$D/anchor}
sed -i 's/\r$//' $D/*.py
source $W/dopt/solvers/env.sh
[ -f $W/dopt/solvers/env_pinned.sh ] && source $W/dopt/solvers/env_pinned.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONNOUSERSITE=1
export PYTHONPATH=$R9/harness:$D
mkdir -p $OUT
echo "$(date '+%F %T') start host $(hostname) py $DOPT_PYTHON workers ${WORKERS:-50}" | tee -a $OUT/run.log
md5sum $D/cap3_anchor.py $D/witness_v41_d0684e2.py $R9/harness/dopt/families/t3_frame/env.py | tee -a $OUT/run.log
$DOPT_PYTHON $D/cap3_anchor.py search --episodes "$R9/pool_v1_9b/episodes/T3_*__cs3_qwen35_9b_merged__s0.jsonl" \
  --out $OUT --workers ${WORKERS:-50} ${ONLY:+--only $ONLY} >> $OUT/run.log 2>&1
rc=$?
echo "$(date '+%F %T') end rc=$rc" | tee -a $OUT/run.log
exit $rc
