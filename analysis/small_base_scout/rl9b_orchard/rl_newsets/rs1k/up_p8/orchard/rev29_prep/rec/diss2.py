import json, sys, statistics as st
from collections import Counter
D = json.load(open(sys.argv[1])); P = sys.argv[2]; full = sys.argv[3].split(',')
r = lambda v: {k: '%.4g/%g' % tuple(x) for k, x in (v or {}).items()}
for lab, E in D.items():
    X = [e for e in E if e['p'] == P]
    print('##', lab, P)
    for e in X:
        nv = [n for _, n in e['nv_by_call']]
        base = 's%d' % e['s']
        if 'cross' in e:
            print(base, 'FEASIBLE call', e['cross'], 'q40 %.3f' % e['qB'], 'S %.3f' % e['S'], 'budget', e['think_end'].get('budget', 0), 'parent unmet', r(e['parent_viol']), '| last action', e['cross_action'][:260])
            if lab in full: print('     path', ' -> '.join('c%s[%d]%s' % (c, n, (a or 'design0')[:150]) for c, a, n in e['path']))
        else:
            print(base, 'no; fewest unmet', e.get('best_nv'), 'first at call', e.get('best_call'), 'readings there', e.get('best_n'), 'budget', e['think_end'].get('budget', 0), 'lost', e['budget_lost'], 'non-settling %d/%d' % (e['nonsettling'], e['readings']), r(e.get('best_viol')), 'depth', len(e['path']) - 1)
    f = lambda k, y: [e for e in y if (k == 1) == ('cross' in e)]
    for k in (1, 0):
        y = f(k, X)
        if y: print('   mean by outcome', 'feasible' if k else 'infeasible', 'n', len(y), 'budget-ended %.2f' % st.mean(e['think_end'].get('budget', 0) for e in y), 'non-settling share %.2f' % (sum(e['nonsettling'] for e in y) / sum(e['readings'] for e in y)), 'refused %.2f revisit %.2f' % tuple(st.mean(e['kinds'].get(q, 0) for e in y) for q in ('refused', 'revisit')))
    print('   verbs before the crossing (or all):', Counter({k: sum(e['verbs_before'].get(k, 0) for e in X) for k in {k for e in X for k in e['verbs_before']}}).most_common(12))
