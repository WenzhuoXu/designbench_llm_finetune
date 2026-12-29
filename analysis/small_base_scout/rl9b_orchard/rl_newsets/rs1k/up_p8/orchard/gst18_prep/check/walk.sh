#!/bin/bash
# CPU walk of gst18 on the chain's idle node (srun --overlap); no GPU use
W=/project/community/wxu2; R9=$W/dopt_b1_9b; B=$W/dopt/solvers
source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export H=$R9/harness_t1opw IMPL=${WALK_IMPL:-$R9/impl_gst18}; export PYTHONPATH=$H:$IMPL DOPT_CODE=$H
export DOPT_B1_RUN=${WALK_RUN:-$R9/gst18_walk} DOPT_AGENT_THREADS=${WALK_THREADS:-8} DOPT_MPR_PP=1.5 DOPT_SGO_STOP_ID=248069 DOPT_SGO_EOS_IDS=248046 DOPT_SGO_BC_DIR=$R9/cbd1_s1/code
export DOPT_T1P_QTABLE=$IMPL/configs/q_table_fcr1.json DOPT_EXR1_STABLE=$IMPL/configs/s_table_exr1.json
export DOPT_AGFEAS=$R9/lab27/t1ope/stack/agfeas AGF_TMP=/tmp/wxu2_gstwalk; mkdir -p $AGF_TMP $DOPT_B1_RUN
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=
$W/envs/verl/bin/python $R9/gst18_prep/check/walk_gst18.py > $DOPT_B1_RUN/walk.log 2>&1; echo "rc $?" >> $DOPT_B1_RUN/walk.log
