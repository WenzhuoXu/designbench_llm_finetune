#!/bin/bash
# mfr1 build check: T2pub|anchor opens through the harness worker (check_anchor.py). CPU only (srun --overlap).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; X=$R9/mfr1_prep; IMPL=$R9/impl_mfr1; HARN=$R9/harness_rs1
PYTHONNOUSERSITE=1 PYTHONPATH=$IMPL $W/envs/verl/bin/python $X/check_anchor.py draw $IMPL $R9/pool_pkb1/pool.jsonl \
  $X/QUOTAS_mfr1.json $X/arch_seed/arch_seed.jsonl $X/anchor_t2pub/pool.jsonl $X/logs/anchor_req.jsonl || exit 3
source $W/dopt/solvers/env.sh; [ -f $W/dopt/solvers/env_pinned.sh ] && source $W/dopt/solvers/env_pinned.sh
export PYTHONNOUSERSITE=1 PYTHONPATH=$HARN:$IMPL HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo "DOPT_PYTHON=$DOPT_PYTHON"
$DOPT_PYTHON -m dopt_rl.harness_worker --tokenizer $R9/merged_fcr1g17 < $X/logs/anchor_req.jsonl > $X/logs/anchor_res.jsonl 2> $X/logs/anchor_err.log
echo "worker rc=$?"
$W/envs/verl/bin/python $X/check_anchor.py show $X/logs/anchor_res.jsonl
