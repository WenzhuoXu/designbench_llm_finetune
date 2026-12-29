#!/bin/bash
# environment of tlc17b_eval_par/par_verify_T1pub.sh; reads episodes, writes in st17_cause only
set -uo pipefail
R9=/project/community/wxu2/dopt_b1_9b; SOLV=/project/community/wxu2/dopt/solvers; H=$R9/harness_rs1; O=$R9/st17_cause
export TMPDIR=/tmp/st17c_$$; mkdir -p $TMPDIR; trap 'rm -rf $TMPDIR' EXIT
export DOPT_CODE=$H; source $SOLV/env.sh; source $SOLV/env_pinned.sh; export DOPT_CODE=$H PYTHONPATH=$H PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas AGF_TMP=$TMPDIR/agf OMP_NUM_THREADS=1; mkdir -p $AGF_TMP
$DOPT_PY $O/promptdiff.py ${1:-12} > $O/promptdiff.out 2>&1; echo "rc=$?" >> $O/promptdiff.out
