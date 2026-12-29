import json, statistics as st
R = '/project/community/wxu2/dopt_b1_9b/'
v = []; ns = 0; n = 0
for l in open(R + 'gst18_prep/b/bank/starts.jsonl'):
    r = json.loads(l)['result']; n += 1
    ts = next((c for c in r['constraints'] if c['name'] == 'Ts'), None)
    if ts and ts['value'] >= 1e8:
        ns += 1; m = (r['diagnostics'].get('native') or {}).get('metrics') or {}
        if m.get('late_err') is not None: v.append(m['late_err'])
s = sorted(.005 * min(1, .01 / x) for x in v)
q = lambda a, p: a[int(p * (len(a) - 1))]
print('starts', n, 'non-settling', ns, 'with late_err', len(v)); v.sort()
print('late_err min/p25/median/p75/p95/max', ['%.3g' % q(v, p) for p in (0, .25, .5, .75, .95, 1)])
print('s_Ts stage 18 form', ['%.3g' % q(s, p) for p in (0, .25, .5, .75, .95, 1)], 'at the cap .005:', sum(x >= .005 for x in s))
print('contribution of s_Ts to p (one of 11 lines) median %.3g max %.3g' % (st.median(s) / 11, max(s) / 11))
b = json.load(open(R + 'gst18_prep/b/bank/../../../fcr1/START_USED.env')) if False else None
P = [json.loads(l) for l in open(R + 'pool_gst18/pool.jsonl')]
g = [x for x in P if x.get('source') == 'gen' or 'gen' in str(x.get('log'))]
print('pool_gst18', len(P), 'gen entries', len(g))
idx = [json.loads(l) for l in open(R + 'gen_gst18/index.jsonl')]
print(idx[0])
