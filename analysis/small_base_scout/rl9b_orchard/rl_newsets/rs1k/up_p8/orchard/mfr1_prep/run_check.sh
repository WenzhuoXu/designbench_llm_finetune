#!/bin/bash
# mfr1 build check (check_mfr1.py: one update's draws from the installed config); CPU only (srun --overlap on the chain job).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; X=$R9/mfr1_prep; IMPL=${IMPL:-$R9/impl_mfr1}
PYTHONNOUSERSITE=1 PYTHONPATH=$IMPL $W/envs/verl/bin/python $X/check_mfr1.py $IMPL $R9/pool_pkb1/pool.jsonl \
  $X/QUOTAS_mfr1.json $X/arch_seed/arch_seed.jsonl $X/anchor_t2pub/pool.jsonl > $X/logs/check_pool.log 2>&1
echo "pool rc=$?"
