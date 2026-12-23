#!/bin/bash
# run extract_gpk1.py (gpk1: build_sgo_pools.py admission + the 27B first decision) under the bundle python with the solver env of the collectors (T4 finishes, T1pub op1p), own caches.
# usage: run_pools.sh IMPL CODE_DIR OUT_DIR WORKERS ROOT_DIR [ROOT_DIR ...] [--path-map OLD=NEW ...]
#   IMPL = the impl directory holding dopt_rl/sgo_value.py; CODE_DIR = the directory of build_sgo_pools.py
set -euo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; H=$R9/harness_rs1; C1=$R9/cbd1_s1/code
I=$1; G=$2; OUT=$3; NW=$4; shift 4
SOLV=$W/dopt/solvers
export DOPT_CODE=$H; source $SOLV/env.sh; [ -f $SOLV/env_pinned.sh ] && source $SOLV/env_pinned.sh
export DOPT_PY=${DOPT_PY:-$SOLV/bin/python_pinned}
export DOPT_CODE=$H PYTHONPATH=$H:$I:$C1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
mkdir -p $OUT/cache/fin_t4 $OUT/cache/op1p $OUT/cache/agf
# finishes and L_20 values the collectors already computed (copies; the collectors' own caches are only read)
for c in $R9/cbd1_s1/s1/cache $R9/cbd1_s2/s2/cache $R9/sgo1_coll/s13/cache $R9/pool_sgo1/cache ${SGO_SEED_CACHES:-}; do
  for k in fin_t4 op1p; do [ -d $c/$k ] && cp -rn $c/$k/. $OUT/cache/$k/ 2>/dev/null || true; done
done
export DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas AGF_TMP=$OUT/cache/agf
export DOPT_T4D1_KIT=$R9/t4d1_prep/kit DOPT_T4D1_FIN_SITE=$R9/t4d1_prep/site DOPT_T4D1_FIN_PYTHON=$DOPT_PY
export DOPT_T4D1_FIN_CACHE=$OUT/cache/fin_t4
export DOPT_T1P_CACHE=$OUT/cache/op1p DOPT_T1P_QTABLE=$I/configs/q_table_fcr1.json DOPT_LS_STABLE=$I/configs/s_table_imp1.json
[ -n "${SGO_PROBE:-}" ] && { cd $G; exec $DOPT_PY $G/probe_pool_one.py "$@"; }   # timing readout of single windows
exec $DOPT_PY $G/extract_gpk1.py --out $OUT --workers $NW --roots "$@"
