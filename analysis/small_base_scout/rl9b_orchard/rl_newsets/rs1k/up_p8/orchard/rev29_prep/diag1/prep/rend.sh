#!/bin/bash
R9=/project/community/wxu2/dopt_b1_9b; B=/project/community/wxu2/dopt/solvers
source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export DOPT_CODE=$R9/harness_rs1le PYTHONPATH=$R9/harness_rs1le:$R9/impl_diag1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 DOPT_AGFEAS=$R9/lab27/t1we/stack/agfeas DOPT_T1P_QTABLE=$R9/impl_diag1/configs/q_table_fcr1.json
$DOPT_PYTHON $R9/rev29_prep/diag1/prep/rend.py $1 2>&1 | grep -v Warn
