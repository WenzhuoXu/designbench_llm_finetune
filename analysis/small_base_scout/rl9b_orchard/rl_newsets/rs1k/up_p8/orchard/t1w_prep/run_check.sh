#!/bin/bash
# row checks of the two stacks (design 0 alone and in 84 threads), then the live verify of four stored tlc17b episodes on copy (i)
set -uo pipefail
R9=/project/community/wxu2/dopt_b1_9b; SOLV=/project/community/wxu2/dopt/solvers; P=$R9/t1w_prep
export TMPDIR=/tmp/t1w_$$; mkdir -p $TMPDIR/agf; trap 'rm -rf $TMPDIR' EXIT
run() {   # STACK HARNESS script args
  local S=$1 H=$2; shift 2
  ( export DOPT_CODE=$H; source $SOLV/env.sh; source $SOLV/env_pinned.sh
    export DOPT_CODE=$H PYTHONPATH=$H PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 DOPT_AGFEAS=$R9/lab27/$S/stack/agfeas AGF_TMP=$TMPDIR/agf OMP_NUM_THREADS=1
    nice -n 15 $DOPT_PY "$@" ); }
for S in t1w t1opw; do (cd $R9/lab27/$S && md5sum -c --quiet $P/STACK_$S.md5) || { echo "$S fails its md5 list"; exit 3; }; done
echo "== (i) t1w, harness_rs1, $(date '+%T')"; run t1w $R9/harness_rs1 $P/row_check.py $R9/rs1_prep/heldout/T1pub.jsonl $P/row_check_t1w.json; echo "rc $?"
echo "== (ii) t1opw, harness_t1op, $(date '+%T')"; run t1opw $R9/harness_t1op $P/row_check.py $R9/t1op_prep/heldout/T1pub_t1op.jsonl $P/row_check_t1opw.json; echo "rc $?"
echo "== verify of four stored tlc17b episodes on (i), $(date '+%T')"; run t1w $R9/harness_rs1 $P/verify4.py; echo "rc $?"
echo "CHECK END $(date '+%T')"
