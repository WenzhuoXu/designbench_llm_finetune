#!/bin/bash
# solve_check.sh N: the same designs on lab27/t1w + harness_rs1 and on lab27/t1we + harness_rs1le; readings, results, late_err
R9=/project/community/wxu2/dopt_b1_9b; B=/project/community/wxu2/dopt/solvers; P=$R9/rev29_prep/diag1/prep; O=$R9/rev29_prep/diag1/solve; mkdir -p $O
source $B/env.sh; [ -f $B/env_pinned.sh ] && source $B/env_pinned.sh
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 AGF_TMP=/tmp/wxu2_diag1; mkdir -p $AGF_TMP
for k in "t1w harness_rs1" "t1we harness_rs1le"; do set -- $k "$1"
  ( export DOPT_CODE=$R9/$2 PYTHONPATH=$R9/$2:$R9/impl_tlc17c DOPT_AGFEAS=$R9/lab27/$1/stack/agfeas
    nice -n 5 $DOPT_PYTHON $P/solve_set.py $O/$1.jsonl ${N:-14} ) > $O/$1.log 2>&1; tail -1 $O/$1.log
done
$DOPT_PYTHON $P/solve_cmp.py $O/t1w.jsonl $O/t1we.jsonl | tee $O/CMP.txt
