#!/bin/bash
# walk_98v5e.sh X: the 98v5e launch path once on CPU (no GPU, no trainer start), with the interpreters and environment
# each step uses: (1) run_98v5e_cbd1.sh itself up to the GPU wait (every md5, import, config grep, data check) with
# RUN = $R9/cbd1e_walk; (2) cbd_stage_9b.sh's checks before the trainer start; (3) under the trainer Python, the
# Hydra config parse, the anchor dataset (pool.py DoptPrefixDataset with the real QUOTAS / anchor pool / pool) and the
# trainer's cbd plan / pairs loading and per-pair fields for every plan batch (walk_cbd.py).
set -uo pipefail
X=$1
W=/project/community/wxu2; R9=$W/dopt_b1_9b; P=$R9/rs1_prep; PK=$R9/pkb1_prep
DATA=$R9/cbd1_s5d/data; IMPL=$R9/impl_cbd1; HARN=$R9/harness_rs1; POOL=$R9/pool_pkb1; RUN=$R9/cbd1e_walk
KIT=$R9/t4d1_prep/kit; SITE=$R9/t4d1_prep/site; KIT3=$PK/kit_t3; T1C=$R9/lab27/t1c
FPY=$W/dopt/solvers/bin/python_pinned; VPY=$W/envs/verl/bin/python
echo "== 1. run_98v5e_cbd1.sh up to the GPU wait"
CBD1E_WALK_X=$X CBD1E_WALK_RUN=$RUN CHAIN_DIR=$W/dopt_sft bash $X/run_98v5e_cbd1.sh; rc=$?; echo "rc=$rc"; [ $rc -eq 0 ] && [ ! -e $RUN/ABORTED ] || { cat $RUN/ABORTED 2>/dev/null; exit 1; }
source $X/SPEC.env; source $X/START.env
Q=$RUN/QUOTAS.json
export DOPT_B1_9B_MODEL=$START_MODEL DOPT_B1_9B_IMPL=$IMPL DOPT_B1_9B_RUN=$RUN DOPT_B1_9B_POOL=$POOL DOPT_B1_9B_HARNESS=$HARN
export DOPT_B1_9B_FAMILIES="$FAMILIES" DOPT_B1_9B_CONFIG_NAME=b1_9b_cbd1 POOL_WAIT_MIN=0
export DOPT_B1_9B_T1PUB_STACK=$T1C/stack
export DOPT_T4D1_KIT=$KIT DOPT_T4D1_FIN_CACHE=$RUN/fin_cache DOPT_T4D1_FIN_PYTHON=$FPY DOPT_T4D1_FIN_SITE=$SITE
export DOPT_PKB1_T3_KIT=$KIT3 DOPT_PKB1_T3_FIN_CACHE=$RUN/fin_cache_t3 DOPT_PKB1_QUOTAS=$Q
export DOPT_CBD_PAIRS=$DATA/pairs.jsonl DOPT_CBD_PLAN=$DATA/plan.json DOPT_CBD_ANCHOR_POOL=$DATA/anchor_pool.jsonl
echo "== 2. cbd_stage_9b.sh checks before the trainer start (its own lines, RUN = $RUN)"
sed -n '1,/^log "phase \$M START/p' $IMPL/scripts/cbd_stage_9b.sh | grep -v '^log "phase \$M START' > $RUN/cbd_stage_head.sh
echo 'echo "stage checks passed: NB=$NB CONFIG=$CONFIG_NAME DOPT_PYTHON=$DOPT_PYTHON PYTHONPATH=$PYTHONPATH"' >> $RUN/cbd_stage_head.sh
echo 'echo "== 3. config, anchor dataset, cbd plan / pairs under $VPY in the stage shell (its environment, cwd $RUN)"' >> $RUN/cbd_stage_head.sh
echo 'cd $RUN && $VPY '$X'/walk_cbd.py $IMPL/configs $CONFIG_NAME 2>&1 | grep -v "Warning\|warn("; exit ${PIPESTATUS[0]}' >> $RUN/cbd_stage_head.sh
bash $RUN/cbd_stage_head.sh; rc=$?; echo "rc=$rc"; exit $rc
