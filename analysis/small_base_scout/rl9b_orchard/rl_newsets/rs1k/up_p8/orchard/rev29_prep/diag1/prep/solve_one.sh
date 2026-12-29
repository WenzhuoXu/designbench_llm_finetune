#!/bin/bash
# solve_one.sh STACK HARNESS OUT N: one side of solve_check.sh
R9=/project/community/wxu2/dopt_b1_9b; B=/project/community/wxu2/dopt/solvers; P=$R9/rev29_prep/diag1/prep; O=$R9/rev29_prep/diag1/solve
source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 AGF_TMP=/tmp/wxu2_diag1b OMP_NUM_THREADS=1; mkdir -p $AGF_TMP
export DOPT_CODE=$R9/$2 PYTHONPATH=$R9/$2:$R9/impl_tlc17c DOPT_AGFEAS=$R9/lab27/$1/stack/agfeas
nice -n 5 $DOPT_PYTHON $P/solve_set.py $O/$3.jsonl $4 > $O/$3.log 2>&1; tail -1 $O/$3.log; touch $O/$3.done
