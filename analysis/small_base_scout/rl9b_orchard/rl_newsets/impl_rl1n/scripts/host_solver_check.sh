#!/bin/bash
# rl1n: the collection chains' own per-host solver lines, run once per compute host before its solves pay rewards
# (lab27_chain_t1c.sh:231-232 for T1pub; lab27_chain_r5.sh:72-76 for the other files): design #0 of train records is
# re-solved on this host with the harness and solver stacks the RL stage uses and compared with the stored reading0.
#   T1pub   dopt.solver_check on the nine train circuits (--per source --n 9) judged by up/t1c_d0_ok.py (bitwise, or
#           NaN-vs-NaN / transient-diagnostic differences only), as stage 84
#   others  dopt.solver_check --per source --n 1 on each file given (T4 v4.2, T2pub, T3), exit status 0 = exact
#   host_solver_check.sh HARNESS OUT_DIR T1PUB_STACK T1PUB_TRAIN T1C_D0_OK_PY [FILE ...]
# Writes OUT_DIR/d0_<host>.ok when every part passes; OUT_DIR/d0_<host>.failed (one line) otherwise. Exit 0 / 1.
set -uo pipefail
H=$1; OUT=$2; T1S=$3; T1TRAIN=$4; D0OK=$5; shift 5
W=/project/community/wxu2; B=${DOPT_SOLVER_BUNDLE:-$W/dopt/solvers}
HOST=$(hostname -s); D0=$OUT/d0_$HOST
mkdir -p $OUT; rm -f $D0.failed $D0.json $D0.out
export DOPT_CODE=$H
source $B/env.sh
[ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
HPY=${DOPT_PYTHON:-$DOPT_PY}
TMP=/tmp/rl1n_d0_${SLURM_JOB_ID:-$$}; mkdir -p $TMP/agf
fail() { echo "$(date '+%F %T') $HOST: $*" > $D0.failed; rm -rf $TMP; exit 1; }
cd $H
if [ -n "$T1S" ] && [ "$T1S" != none ]; then
  export DOPT_AGFEAS=$T1S/agfeas AGF_TMP=$TMP/agf
  $HPY -m dopt.solver_check $T1TRAIN --per source --n 9 --out $D0.json > $D0.log 2>&1
  $HPY $D0OK $D0.json 9 > $D0.out 2>&1 || fail "T1pub design0: $(tail -1 $D0.out | cut -c1-300)"
fi
for f in "$@"; do
  n=$(basename $f .jsonl)
  $HPY -m dopt.solver_check $f --per source --n 1 --out $D0.$n.json > $D0.$n.log 2>&1 \
    || fail "$n: $(tail -1 $D0.$n.log | cut -c1-300)"
done
echo "$(date '+%F %T') $HOST: T1pub $(tail -1 $D0.out 2>/dev/null | cut -c1-160); files $*" > $D0.ok
rm -rf $TMP
exit 0
