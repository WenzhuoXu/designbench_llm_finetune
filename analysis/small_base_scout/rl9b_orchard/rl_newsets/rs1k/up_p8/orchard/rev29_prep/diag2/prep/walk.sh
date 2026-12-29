#!/bin/bash
# CPU walk of diag2 (srun --overlap); no GPU use. walk.sh IMPL TAG THREADS  (WALK_* from the caller)
W=/project/community/wxu2; R9=$W/dopt_b1_9b; B=$W/dopt/solvers
source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export IMPL=$1 H=$R9/harness_rs1le; export PYTHONPATH=$H:$IMPL DOPT_CODE=$H C=$IMPL/configs
source $R9/rev29_prep/diag2/diag2_s1/SPEC.env
export DOPT_B1_RUN=$R9/rev29_prep/diag2/walk_$2 DOPT_AGENT_THREADS=${3:-8} DOPT_MPR_PP=1.5 DOPT_SGO_STOP_ID=248069 DOPT_SGO_EOS_IDS=248046 DOPT_SGO_BC_DIR=$R9/cbd1_s1/code
export DOPT_DIAG2_T4_POOLS=$T4_POOLS DOPT_DIAG2_T4_WITNESS=$T4_WITNESS DOPT_GPK_FIXED_PKB1=$R9/pool_pkb1/pool.jsonl DOPT_SGO_T2PUB_ANCHORS=$R9/mfr1_prep/anchor_t2pub/pool.jsonl
export DOPT_T1P_QTABLE=$C/q_table_fcr1.json DOPT_EXR1_STABLE=$C/s_table_exr1.json DOPT_LS_STABLE=$C/s_table_imp1.json DOPT_TXR1_DEFER=1 DOPT_GPK_SGO_DEFER=1 DOPT_LS_ASYNC=1 DOPT_LS_SLOTS=8
export DOPT_T4D1_KIT=$R9/t4d1_prep/kit DOPT_T4D1_FIN_CACHE=$DOPT_B1_RUN/fin_cache DOPT_T4D1_FIN_PYTHON=$W/dopt/solvers/bin/python_pinned DOPT_T4D1_FIN_SITE=$R9/t4d1_prep/site
export DOPT_PKB1_T3_KIT=$R9/pkb1_prep/kit_t3 DOPT_PKB1_T3_FIN_CACHE=$DOPT_B1_RUN/fin_cache_t3 DOPT_LS_CACHE=$DOPT_B1_RUN/lsearch_cache DOPT_T1P_CACHE=$DOPT_B1_RUN/op1p_cache DOPT_LS_SPAWN_LOG=$DOPT_B1_RUN/logs/spawn.log
export DOPT_AGFEAS=$R9/lab27/t1we/stack/agfeas AGF_TMP=/tmp/wxu2_diag2walk; mkdir -p $AGF_TMP $DOPT_B1_RUN/fin_cache $DOPT_B1_RUN/fin_cache_t3 $DOPT_B1_RUN/logs
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
P=$R9/rev29_prep/diag2/prep; PY=$W/envs/verl/bin/python
$PY $P/adv_check.py > $DOPT_B1_RUN/adv_check.log 2>&1; echo "adv_check rc $?" >> $DOPT_B1_RUN/adv_check.log
$PY $P/walk_diag2.py > $DOPT_B1_RUN/walk.log 2>&1; echo "rc $?" >> $DOPT_B1_RUN/walk.log
