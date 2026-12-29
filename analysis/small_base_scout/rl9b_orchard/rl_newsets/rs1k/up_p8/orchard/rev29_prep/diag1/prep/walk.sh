#!/bin/bash
# CPU walk of diag1 (srun --overlap); no GPU use. walk.sh ARM THREADS
W=/project/community/wxu2; R9=$W/dopt_b1_9b; B=$W/dopt/solvers
source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export WALK_ARM=$1 H=$R9/harness_rs1le IMPL=$R9/impl_diag1; export PYTHONPATH=$H:$IMPL DOPT_CODE=$H
export DOPT_B1_RUN=$R9/rev29_prep/diag1/walk_$1 DOPT_AGENT_THREADS=${2:-6} DOPT_MPR_PP=1.5 DOPT_SGO_STOP_ID=248069 DOPT_SGO_EOS_IDS=248046 DOPT_SGO_BC_DIR=$R9/cbd1_s1/code
export DOPT_T1P_QTABLE=$IMPL/configs/q_table_fcr1.json DOPT_EXR1_STABLE=$IMPL/configs/s_table_exr1.json
export DOPT_AGFEAS=$R9/lab27/t1we/stack/agfeas AGF_TMP=/tmp/wxu2_diagwalk; mkdir -p $AGF_TMP $DOPT_B1_RUN
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=
$W/envs/verl/bin/python $R9/rev29_prep/diag1/prep/walk_diag1.py > $DOPT_B1_RUN/walk.log 2>&1; echo "rc $?" >> $DOPT_B1_RUN/walk.log
