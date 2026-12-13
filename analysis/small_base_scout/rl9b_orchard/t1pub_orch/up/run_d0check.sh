#!/bin/bash
# T1pub design0 check on Orchard (login node, nice; 9 records, one ngspice call of 4 decks each): dopt.solver_check of
# data/train.jsonl with harness_t1c and the stack, then t1c_d0_ok.py (bitwise, or NaN-vs-NaN / transient-diagnostic fields
# only). Writes logs/d0check.{json,log,out} and D0CHECK_OK on success.
W=/project/community/wxu2; X=$W/dopt_b1_9b/lab27/t1c; B=$W/dopt/solvers
export DOPT_CODE=$X/harness_t1c; source $B/env.sh >/dev/null; source $B/env_pinned.sh >/dev/null
export DOPT_CODE=$X/harness_t1c PYTHONPATH=$X/harness_t1c DOPT_AGFEAS=$X/stack/agfeas AGF_TMP=$X/tmp/agf OMP_NUM_THREADS=1
cd $X; rm -f D0CHECK_OK
nice -n 10 $DOPT_PY -m dopt.solver_check data/train.jsonl --per source --n 9 --out logs/d0check.json > logs/d0check.log 2>&1
$DOPT_PY $X/up/t1c_d0_ok.py logs/d0check.json 9 > logs/d0check.out 2>&1 && touch D0CHECK_OK
tail -1 logs/d0check.out
