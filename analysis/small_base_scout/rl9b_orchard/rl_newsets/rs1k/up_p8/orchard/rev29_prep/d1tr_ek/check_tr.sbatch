#!/bin/bash
#SBATCH -J d1tr_check
# CPU check of the training-circuit reading: stack_check.py on the 9 problems, then the readouts on stored stand-in episodes when CHECK_A / CHECK_B are given.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; X=$R9/d1tr_ek; H=$R9/harness_rs1; T=/tmp/d1tr_check_$$; mkdir -p $T/agf; trap 'rm -rf $T' EXIT
export DOPT_CODE=$H; source $W/dopt/solvers/env.sh; source $W/dopt/solvers/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H DOPT_AGFEAS=$R9/lab27/t1w/stack/agfeas AGF_TMP=$T/agf TMPDIR=$T OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore
$DOPT_PY $X/stack_check.py $X/T1pub_train.jsonl $T/c9.json; echo "stack_check rc=$?"
if [ -n "${CHECK_A:-}" ]; then
  mkdir -p $T/ev/meas/runs/sft/episodes_T1pub $T/ev/meas_start/runs/sft/episodes_T1pub
  cp -r $CHECK_A $T/ev/meas/runs/sft/episodes_T1pub/armA; cp -r $CHECK_B $T/ev/meas_start/runs/sft/episodes_T1pub/armB
  bash $X/readouts_tr.sh $T/ev armA armB 0; echo "readouts rc=$?"; ls $T/ev/tables; cat $T/ev/tables/pair3_*.md
fi
