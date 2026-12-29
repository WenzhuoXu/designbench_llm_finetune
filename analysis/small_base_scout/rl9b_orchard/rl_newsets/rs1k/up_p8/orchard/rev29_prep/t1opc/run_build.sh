#!/bin/bash
# build t1opc, solver check of the 4 design-0 readings (text equality on lab27/t1opw/stack), context check on stored t1op episodes. CPU only.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; G=$R9/rev29_prep/t1opc; T=/tmp/t1opc_$$; mkdir -p $T/agf; trap 'rm -rf $T' EXIT
[ -e $R9/harness_t1opc ] || python3 -B $G/build_t1opc.py $R9 || exit 1
H=$R9/harness_t1opc; source $W/dopt/solvers/env.sh; source $W/dopt/solvers/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H DOPT_AGFEAS=$R9/lab27/t1opw/stack/agfeas AGF_TMP=$T/agf TMPDIR=$T OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
$DOPT_PY -m dopt.solver_check $R9/t1opc_prep/heldout/T1pub_t1opc.jsonl --per source --n 4 --out $G/solver_check.json; echo "solver_check rc=$?"
$DOPT_PY $G/ctx_t1opc.py $R9/t1pubo_eval/meas_fcr1g17/runs/sft/episodes_T1pub/fcr1_qwen35_9b_g17 $W/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a 0,7,14; echo "ctx rc=$?"
echo BUILD_END
