"""Held-out T1pub episodes: crossing call, last infeasible profile, edits on the path, what stays unmet. OUT.json LABEL=GLOB [...]"""
import glob, json, statistics as st, sys
from collections import Counter, defaultdict
def viol(r):
    return [c['name'] for c in r['constraints'] if c['margin'] < 0]
def nonset(r):
    return any(c['name'] == 'Ts' and c['value'] >= 1e8 for c in r['constraints'])
out = {}
for a in sys.argv[2:]:
    lab, g = a.split('=', 1)
    fs = sorted(glob.glob(g)); E = []
    for f in fs:
        L = [json.loads(l) for l in open(f)]
        h, foot = L[0], L[-1]
        if foot['type'] != 'footer': print('no footer', f); continue
        N = {}; kinds = Counter(); bud = Counter(); nd = 0; reasons = Counter(); lens = {}; verbs = Counter()
        cross = None; nset = 0; ns = 0; prof = []; first_ns_ok = None; lost = 0
        for x in L[1:-1]:
            if x['type'] == 'supplied': N[x['node']['id']] = x['node']; continue
            if x['type'] != 'decision': continue
            nd += 1; o = x['outcome']; k = o['kind']; kinds[k] += 1; rp = x['reply']
            e = rp.get('think_end'); bud[e] += 1
            if e == 'budget' and k not in ('solve', 'divergence'): lost += 1
            if k == 'refused': reasons[str(o.get('reason'))[:60]] += 1
            c = o.get('call') if o.get('charged') else None
            if c in (1, 10, 20, 30, 40): lens[c] = (rp.get('prompt_tokens'), rp.get('think_tokens'), rp.get('answer_tokens'))
            n = x.get('node')
            if n and n.get('result') and n['result'].get('constraints'):
                N[n['id']] = n; r = n['result']; v = viol(r); ns += 1; nset += nonset(r)
                prof.append((c, n['id'], n.get('parent'), v, nonset(r), r['feasible']))
                if not nonset(r) and first_ns_ok is None: first_ns_ok = c
                if k == 'solve' and cross is None:
                    for ed in str(o.get('action_text') or '').split(')')[:-1]: verbs[ed.split('(')[0].strip(' ;,&[')] += 1
                if r['feasible'] and cross is None: cross = (c, n['id'])
        rec = {'p': h['problem_id'].replace('T1pub_', ''), 's': h['seed'], 'S': foot['score']['S_B'], 'qB': foot['score']['q_B'], 'q': foot['score'].get('q'), 'kinds': dict(kinds), 'think_end': dict(bud), 'budget_lost': lost, 'refused': dict(reasons),
               'decisions': nd, 'lens': lens, 'nonsettling': nset, 'readings': ns, 'first_settling_call': first_ns_ok, 'verbs_before': dict(verbs)}
        def path(i):
            p = []
            while i is not None and i in N:
                p.append((N[i].get('call'), N[i].get('action_text'), len(viol(N[i]['result'])))); i = N[i].get('parent')
            return p[::-1]
        if cross:
            nd_ = N[cross[1]]; par = N.get(nd_['parent'])
            rec.update(cross=cross[0], parent_viol={c['name']: [c['value'], c['limit']] for c in par['result']['constraints'] if c['margin'] < 0} if par else None, cross_action=nd_.get('action_text'), path=path(cross[1]))
        else:
            inf = [z for z in prof]
            if inf:
                m = min(len(z[3]) for z in inf); best = [z for z in inf if len(z[3]) == m]; z = best[-1]
                nn = N[z[1]]
                rec.update(best_nv=m, best_call=best[0][0], best_n=len(best), best_viol={c['name']: [c['value'], c['limit']] for c in nn['result']['constraints'] if c['margin'] < 0}, path=path(z[1]),
                           best_sets=Counter('+'.join(b[3]) for b in best).most_common(3))
            rec['last10'] = dict(Counter(n for z in prof[-10:] for n in z[3]))
        rec['nv_by_call'] = [(z[0], len(z[3])) for z in prof]
        E.append(rec)
    out[lab] = E
json.dump(out, open(sys.argv[1], 'w'))
P = sorted({e['p'] for E in out.values() for e in E})
for lab, E in out.items():
    print('##', lab, 'episodes', len(E))
    for p in P:
        X = [e for e in E if e['p'] == p]
        if not X: continue
        f = [e for e in X if 'cross' in e]; u = [e for e in X if 'cross' not in e]
        D = sum(e['decisions'] for e in X)
        print(p, 'n %d S %.4f feasible %d median crossing %s q_40 of feasible %.3f | per decision: budget %.3f refused %.3f revisit %.3f malformed %.3f; non-settling readings %.3f; first settling call median %s' % (
            len(X), st.mean(e['S'] for e in X), len(f), st.median([e['cross'] for e in f]) if f else None, st.mean(e['qB'] for e in f) if f else float('nan'),
            sum(e['think_end'].get('budget', 0) for e in X) / D, *[sum(e['kinds'].get(k, 0) for e in X) / D for k in ('refused', 'revisit', 'malformed')], sum(e['nonsettling'] for e in X) / max(1, sum(e['readings'] for e in X)),
            st.median([e['first_settling_call'] if e['first_settling_call'] is not None else 99 for e in X])))
        if f: print('    unmet in the design edited into the first feasible one:', Counter(k for e in f for k in (e['parent_viol'] or {})).most_common())
        if u:
            print('    infeasible: fewest unmet', sorted(e.get('best_nv', -1) for e in u), 'which:', Counter(k for e in u for k in e.get('best_viol', {})).most_common())
            print('    infeasible: share of last-10 readings with the spec unmet:', {k: round(v / sum(min(10, len(e['nv_by_call'])) for e in u), 2) for k, v in Counter({k: sum(e['last10'].get(k, 0) for e in u) for k in {k for e in u for k in e['last10']}}).most_common()})
