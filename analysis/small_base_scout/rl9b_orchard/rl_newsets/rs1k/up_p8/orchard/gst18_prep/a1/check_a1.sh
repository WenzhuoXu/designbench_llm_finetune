#!/bin/bash
# A1 row check: prompts of stored episodes built by harness_t1op and by harness_t1opw; no solver runs
set -uo pipefail
R9=/project/community/wxu2/dopt_b1_9b; SOLV=/project/community/wxu2/dopt/solvers; P=$R9/gst18_prep/a1; T=/tmp/a1_$$; mkdir -p $T; trap 'rm -rf $T' EXIT
EPS=$(for c in Fan_SMC Peng_ACBC Peng_IAC Sau_CFCC; do for d in $R9/tlc17b_refs/T1pub/cs3 $R9/tlc17b_refs/T1pub/fcr1g17; do find $d -name "T1pub_${c}__s[01].jsonl"; done; done)
for H in harness_t1op harness_t1opw; do
  ( export DOPT_CODE=$R9/$H; source $SOLV/env.sh; source $SOLV/env_pinned.sh
    export DOPT_CODE=$R9/$H PYTHONPATH=$R9/$H PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 DOPT_AGFEAS=$R9/lab27/t1opw/stack/agfeas AGF_TMP=$T
    $DOPT_PY $P/prompts.py $T/$H.json $EPS ) || exit 1
done
python3 $P/compare.py $T/harness_t1op.json $T/harness_t1opw.json
