"""Task 4.2: source of the feasible designs, bases and generated starts of gen_gst18 against design 0; T1s inventory."""
import collections, glob, json, os, statistics as st
R = '/project/community/wxu2/dopt_b1_9b/'
B = R + 'gst18_prep/b/bank/'
HO = ['Fan_SMC', 'Peng_ACBC', 'Peng_IAC', 'Sau_CFCC']
def q(v):
    v = sorted(v); n = len(v)
    return '%.3g [%.3g, %.3g]' % (st.median(v), v[(n - 1) // 4], v[(3 * (n - 1) + 3) // 4]) if v else '-'
def viol(r): return [c for c in r['constraints'] if c['margin'] < 0]
def p(r): return sum(min(1.0, -c['margin']) if c['margin'] < 0 else 0.0 for c in r['constraints'])
def nons(r): return any(c['name'] == 'Ts' and c['value'] >= 1e8 for c in r['constraints'])
def desc(rs):
    c = collections.Counter(x['name'] for r in rs for x in viol(r))
    return 'n %d nv %s p %s non-settling %.2f unmet %s' % (len(rs), q([len(viol(r)) for r in rs]), q([p(r) for r in rs]), sum(map(nons, rs)) / len(rs), {k: round(v / len(rs), 2) for k, v in c.most_common()})
print('== scan of stored designs (b3/scan_designs.jsonl)')
f = R + 'gst18_prep/b3/scan_designs.jsonl'
D = [json.loads(l) for l in open(f)]
print(len(D), 'keys', list(D[0]))
fk = next((k for k in ('feasible', 'ok', 'feas', 'f') if k in D[0]), None); print('feasible key', fk)
tot, fe = collections.Counter(), collections.defaultdict(collections.Counter)
for d in D:
    tot[d['c']] += 1
    if fk and d[fk]: fe[d['c']][str(d.get('src') or d.get('stage') or d.get('file') or '?').split('/')[0]] += 1
for c in sorted(tot): print(c, 'designs', tot[c], 'feasible', sum(fe[c].values()), dict(fe[c].most_common(12)))
A = [json.loads(l) for l in open(B + 'bases.jsonl')]
print('== bases', len(A), collections.Counter(a['kind'] for a in A))
for c in sorted({a['c'] for a in A}):
    X = [a for a in A if a['c'] == c]; ok = [a for a in X if (a.get('result') or {}).get('feasible')]
    print(c, 'solved', len(X), 'feasible on t1ope', len(ok), 'source stage of the feasible:', dict(collections.Counter(a['src'].split('/')[0] for a in ok).most_common()), 'episodes', len({a['src'] for a in ok}))
S = [json.loads(l) for l in open(B + 'starts.jsonl')]
bad = [s for s in S if not (s.get('result') or {}).get('constraints')]
print('== starts solved', len(S), 'without a reading', len(bad))
idx = [json.loads(l) for l in open(R + 'gen_gst18/index.jsonl')]
print('pool index', len(idx), 'keys', list(idx[0]))
key = lambda d: d.get('id') or d.get('key')
ids = {key(d) for d in idx} | {d.get('key') for d in idx}
U = [s for s in S if s.get('result') and s['result'].get('constraints') and not s['result']['feasible']]
V = [s for s in U if s['id'] in ids or s.get('key') in ids]
print('valid and infeasible', len(U), 'of these found in the pool index', len(V))
V = V or U
for k in range(1, 7): print('k', k, desc([s['result'] for s in V if s['k'] == k]))
for c in sorted({s['c'] for s in V}):
    print(c, desc([s['result'] for s in V if s['c'] == c]), 'by k', dict(sorted(collections.Counter(s['k'] for s in V if s['c'] == c).items())))
print('== nv median by circuit and k')
for c in sorted({s['c'] for s in V}):
    print(c, {k: '%s / %s' % (st.median([len(viol(s['result'])) for s in V if s['c'] == c and s['k'] == k]), '%.2f' % (sum(nons(s['result']) for s in V if s['c'] == c and s['k'] == k) / sum(1 for s in V if s['c'] == c and s['k'] == k))) for k in range(1, 7) if any(s['c'] == c and s['k'] == k for s in V)})
print('== design 0, training circuits (pool_pkb1 headers, supplied reading)')
seen = {}
for l in open(R + 'pool_pkb1/pool.jsonl'):
    e = json.loads(l)
    if e['family_id'] == 'T1pub' and e.get('source') == 'initial' and int(e['upto']) == 0 and e['problem_id'] not in seen:
        for m in open(R + 'pool_pkb1/' + e['log']):
            x = json.loads(m)
            if x['type'] == 'supplied': seen[e['problem_id']] = x['node']['result']; break
for c, r in sorted(seen.items()): print(c, 'nv %d p %.3f non-settling %s' % (len(viol(r)), p(r), nons(r)), [x['name'] for x in viol(r)])
print('training design 0:', desc(list(seen.values())))
h = {}
for c in HO:
    f = glob.glob(R + 't1pubw_eval/meas_fcr1g17/runs/sft/episodes_T1pub/*/T1pub_%s__s0.jsonl' % c)[0]
    for m in open(f):
        x = json.loads(m)
        if x['type'] == 'supplied': h[c] = x['node']['result']; break
for c, r in h.items(): print('held-out', c, 'nv %d p %.3f non-settling %s' % (len(viol(r)), p(r), nons(r)), [x['name'] for x in viol(r)])
print('held-out design 0:', desc(list(h.values())))
print('== T1s')
for d in ('pool_t1s', 'pool_t1s8', 'pool_t1s8v'):
    P = [json.loads(l) for l in open(R + d + '/pool.jsonl')]
    print(d, len(P), 'problems', len({x['problem_id'] for x in P}), 'keys', list(P[0])[:14])
print(json.dumps(json.load(open(R + 'pool_t1s/report.json')))[:1800])
