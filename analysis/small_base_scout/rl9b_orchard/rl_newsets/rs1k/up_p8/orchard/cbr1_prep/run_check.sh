#!/bin/bash
# cbr1 build check (check_cbr1.py value, then pool); CPU only (srun --overlap on the chain job).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; X=$R9/cbr1_prep; IMPL=${IMPL:-$X/up/impl_cbr1}
HARN=$R9/harness_rs1; KIT3=$R9/pkb1_prep/kit_t3; SITE=$R9/t4d1_prep/site; FPY=$W/dopt/solvers/bin/python_pinned
( source $W/dopt/solvers/env.sh; [ -f $W/dopt/solvers/env_pinned.sh ] && source $W/dopt/solvers/env_pinned.sh
  export PYTHONNOUSERSITE=1 PYTHONPATH=$HARN:$IMPL DOPT_PKB1_T3_KIT=$KIT3 DOPT_T4D1_FIN_PYTHON=$FPY DOPT_T4D1_FIN_SITE=$SITE \
    DOPT_PKB1_T3_FIN_CACHE=$X/fin_cache_t3 OMP_NUM_THREADS=1
  $FPY $X/check_cbr1.py value $R9/fcr1 ${NV:-40} ) > $X/logs/check_value.log 2>&1
echo "value rc=$?"
if [ -s $X/arch_seed/arch_seed.jsonl ]; then
  PYTHONNOUSERSITE=1 PYTHONPATH=$IMPL $W/envs/verl/bin/python $X/check_cbr1.py pool $IMPL $R9/pool_pkb1/pool.jsonl \
    $X/up/QUOTAS_cbr1.json $X/arch_seed/arch_seed.jsonl > $X/logs/check_pool.log 2>&1
  echo "pool rc=$?"
fi
