#!/bin/bash
# walk of the collection body's CPU path (no GPU): the body's import check, then beam_collect.start_value and a branch
# restore (Episode.from_log, branch=True) on the first start of each cell, under the body's own HENV.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; D1=$R9/cbd1_s1; C=$R9/cbd1_s2/code; C1=$D1/code; I=$R9/impl_mfr1
H=$R9/harness_rs1; SC=$R9/sgo1_build/s13c; O=$R9/sgo1_build/walk_s13c; mkdir -p $O/tmp/agf $O/cache
SOLV=$W/dopt/solvers
export DOPT_CODE=$H; source $SOLV/env.sh; [ -f $SOLV/env_pinned.sh ] && source $SOLV/env_pinned.sh
export DOPT_PY=${DOPT_PY:-$SOLV/bin/python_pinned}
export DOPT_CODE=$H PYTHONPATH=$H:$I:$C:$C1
export DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas AGF_TMP=$O/tmp/agf OMP_NUM_THREADS=1
export DOPT_T4D1_KIT=$R9/t4d1_prep/kit DOPT_T4D1_FIN_SITE=$R9/t4d1_prep/site DOPT_T4D1_FIN_PYTHON=$DOPT_PY
export DOPT_T4D1_FIN_CACHE=$O/cache/fin_t4 DOPT_PKB1_T3_KIT=$R9/pkb1_prep/kit_t3 DOPT_PKB1_T3_FIN_CACHE=$O/cache/fin_t3
export DOPT_T1P_CACHE=$O/cache/op1p DOPT_T1P_QTABLE=$I/configs/q_table_fcr1.json DOPT_LS_STABLE=$I/configs/s_table_imp1.json
K=$R9
PYTHONNOUSERSITE=1 PYTHONPATH=$K/t4d1_prep/site:$K/t4d1_prep/kit:$H:$I:$C:$C1 $DOPT_PY -c \
  "import quadprog, fin_t4d1, beam_collect, s2_collect, dopt_rl.fin_worker, dopt_rl.t4val, dopt_rl.t1tree; print('imports ok')" || exit 1
cd $O && $DOPT_PY -c "
import json, beam_collect as BC
from dopt.episode import Episode
from dopt.families import make_env
from dopt.replay import read_log
R = json.load(open('$SC/roots_s13.json'))['roots']
seen = set()
for r in R:
    if r['cell_kind'] in seen: continue
    seen.add(r['cell_kind'])
    p = '$SC/starts/' + r['log']
    recs = read_log(p)[0]
    ep, mm = Episode.from_log(recs, make_env(r['family']), resolve=False, branch=True, method='walk')
    sv = BC.start_value({'state_log': p}) if r['cell_kind'].endswith('improve') else None
    print(r['cell_kind'], r['root_id'], 'calls', ep.calls, 'mismatch', mm[:1], 'think', ep.think_budget, ep.context_cfg,
          'inc', None if ep.incumbent() is None else ep.incumbent().id, 'start_value', None if sv is None else {k: sv.get(k) for k in ('mode', 'value')})
"
