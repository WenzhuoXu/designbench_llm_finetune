#!/bin/bash
# T1pub train bitwise check on drc (as check_t1pub.sh / j3524, on data/train.jsonl): every train record's design0
# re-solved with the stack and compared with the record's reading0 (dopt.solver_check, timing fields excluded).
# Exit 0 only when all 9 rows match: bitwise, or text-equal with every differing field NaN in both readings (NaN != NaN
# in the comparison; T1pub_Alfio_RAFFC design0 has NaN slew rates, 07:09).
W=/home/wxu/dopt_9b; T=$W/t1pub
export DOPT_CODE=$T/repo; source /storage/wxu/dopt/solvers/env.sh >/dev/null; source /storage/wxu/dopt/solvers/env_pinned.sh >/dev/null
export DOPT_CODE=$T/repo PYTHONPATH=$T/repo DOPT_AGFEAS=$T/stack/agfeas AGF_TMP=$T/tmp/agf OMP_NUM_THREADS=1
cd $T; mkdir -p logs/check $AGF_TMP
$DOPT_PY -m dopt.solver_check data/train.jsonl --per source --n 9 --out logs/check/T1pub_train9.check.json > logs/check/T1pub_train9.log 2>&1
$DOPT_PY -c "
import json, math, sys
c = json.load(open('logs/check/T1pub_train9.check.json'))
isnan = lambda x: isinstance(x, float) and math.isnan(x)
nan2 = lambda r: bool(r['text_equal'] and r['diff'] and all(isnan(a) and isnan(b) for _, a, b in r['diff']))
for r in c['rows']: print(r['problem_id'], 'bitwise', r['bitwise'], 'text_equal', r['text_equal'], 'n_diff', r['n_diff'], r['diff'][:4])
nb = sum(bool(r['bitwise']) for r in c['rows']); nn = sum((not r['bitwise']) and nan2(r) for r in c['rows']); n = len(c['rows'])
print('%d/%d bitwise, %d more text-equal with only NaN-vs-NaN fields; max_rel_diff %s' % (nb, n, nn, c.get('max_rel_diff')))
sys.exit(0 if nb + nn == n == 9 else 1)
"
