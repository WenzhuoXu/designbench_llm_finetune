#!/bin/bash
# last_checks.sh: 1. the config composed as main_ppo does, against arm 1's; 2. the client's solver check on the 24-board file under the reading's harness
W=/project/community/wxu2; R9=$W/dopt_b1_9b; G=$R9/rev29_prep/diag2; I=$R9/impl_diag2
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export QWEN38_27B=$R9/merged_fcr1g17 DOPT_B1_RUN=$G/dry_a DOPT_B1_POOL=$R9/pool_pkb1 DOPT_B1_CKPT=$G/dry_a/ckpt DOPT_B1_ROLLOUT_DIR=$G/dry_a/ro DOPT_B1_EXP=b1_t4 DOPT_B1_INIT_STATE="" DOPT_B1_CONFIGS=$I/configs
export DOPT_DIAG2_T4_POOLS=$R9/pool_pkb1/pool.jsonl DOPT_DIAG2_T4_WITNESS=false DOPT_GPK_FIXED_PKB1=$R9/pool_pkb1/pool.jsonl DOPT_SGO_T2PUB_ANCHORS=$R9/mfr1_prep/anchor_t2pub/pool.jsonl DOPT_SGO_T3_ANCHORS=$R9/pool_pkb1/pool.jsonl DOPT_SGO_STOP_ID=248069 DOPT_SGO_EOS_IDS=248046
cat > /tmp/comp_$$.py <<'P'
import os, sys
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
def flat(c, p=""):
    o = {}
    for k, v in (c.items() if isinstance(c, dict) else enumerate(c)):
        q = f"{p}.{k}"
        if isinstance(v, (dict, list)) and v: o.update(flat(v, q))
        else: o[q] = v
    return o
R = "/project/community/wxu2/dopt_b1_9b/"
def get(d, n):
    from hydra.core.global_hydra import GlobalHydra
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=R + d + "/configs", version_base=None):
        c = compose(config_name=n, overrides=["trainer.total_training_steps=40"])
    return c, flat(OmegaConf.to_container(c, resolve=False))
c2, a = get("impl_diag2", "b1_9b_diag2_t4_unpin"); c1, b = get("impl_diag1b", sys.argv[1])
OmegaConf.to_container(c2, resolve=True)
print("composed and resolved,", len(a), "keys")
for k in sorted(set(a) | set(b)):
    if a.get(k, "-") != b.get(k, "-"): print("  ", k, "| arm 1:", b.get(k, "-"), "| T4 stage:", a.get(k, "-"))
print("compose ok")
P
PYTHONPATH=$R9/harness_rs1le:$I:$W/repo_verl $W/envs/verl/bin/python /tmp/comp_$$.py $(basename $(ls $R9/impl_diag1b/configs/b1_9b_diag1*unpin*.yaml | head -1) .yaml) 2>&1 | grep -v -i "warn\|vllm" | cut -c1-300
rm -f /tmp/comp_$$.py
source $W/dopt/solvers/env.sh; source $W/dopt/solvers/env_pinned.sh; export DOPT_CODE=$R9/harness_rs1 PYTHONPATH=$R9/harness_rs1 OMP_NUM_THREADS=1
$DOPT_PY -m dopt.solver_check $R9/d2u_ek/data/T4train24_run.jsonl --per source --n 1 --out $G/dry_a/tr24_check.json > $G/dry_a/tr24_check.log 2>&1; echo "solver check of the 24-board file rc $?"; tail -2 $G/dry_a/tr24_check.log | cut -c1-300
