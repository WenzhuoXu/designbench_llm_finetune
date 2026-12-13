#!/bin/bash
# T1pub bitwise check on drc: every held-out record's design0 re-solved with the stack and compared with the record's
# reading0 (dopt.solver_check, timing fields excluded: seconds, cpu_s, ...). Also prints problem ids, design0 feasibility and
# objective, and the better witness.
W=/home/wxu/dopt_9b; T=$W/t1pub
export DOPT_CODE=$T/repo; source /storage/wxu/dopt/solvers/env.sh >/dev/null; source /storage/wxu/dopt/solvers/env_pinned.sh >/dev/null
export DOPT_CODE=$T/repo PYTHONPATH=$T/repo DOPT_AGFEAS=$T/stack/agfeas AGF_TMP=$T/tmp/agf OMP_NUM_THREADS=1
cd $T
$DOPT_PY -c "
import json
from dopt.families import make_env, family_of
for l in open('data/heldout.jsonl'):
    r = json.loads(l); e = make_env(r['family']); e.load(r)
    w = r.get('witnesses_private'); ws = {x.get('name'): x for x in w} if isinstance(w, list) else (w or {})
    r0 = r['reading0']['result']
    print(r['problem_id'], r['family'], family_of(r['family']), type(e).__name__, e.solver_id().get('name'), e.solver_id().get('version'), 'B', r['budget_B'], r['objective'].get('direction'),
          'd0 feasible', r0.get('feasible'), 'obj', r0.get('objective'), 'witnesses', {k: (v.get('objective') if isinstance(v, dict) else None) for k, v in ws.items()})
" 2>&1 | grep -v PyTorch
mkdir -p logs/check
/usr/bin/time -v $DOPT_PY -m dopt.solver_check data/heldout.jsonl --per source --n 4 --out logs/check/T1pub_all4.check.json > logs/check/T1pub_all4.log 2>&1
tail -1 logs/check/T1pub_all4.log | cut -c1-300; grep "Elapsed\|Maximum resident" logs/check/T1pub_all4.log
$DOPT_PY -c "
import json; c = json.load(open('logs/check/T1pub_all4.check.json'))
for r in c['rows']: print(r['problem_id'], 'bitwise', r['bitwise'], 'text_equal', r['text_equal'], 'n_diff', r['n_diff'], r['diff'][:4])
print({k: c[k] for k in c if k != 'rows'})
"
