"""Checks behind the answers of Tasks 4.2 and 5.1: Ts limits, q_table inputs, S_40 recomputed, T1s variables."""
import collections, glob, json, os
R = '/project/community/wxu2/dopt_b1_9b/'
hd = lambda f: json.loads(open(f).readline())
lim = {}
for l in open(R + 'lab27/t1op/data/train_t1op.jsonl'):
    p = json.loads(l); lim[p['problem_id'][6:]] = [c['limit'] for c in p['constraints'] if c['name'] == 'Ts'] + [c.get('units') for c in p['constraints'] if c['name'] == 'Ts'] + [len(p['constraints'])]
print('Ts limits, unit, number of constraints', lim)
P = [json.loads(l) for l in open(R + 'pool_pkb1/pool.jsonl')]
F = collections.defaultdict(dict)
for e in P:
    if e['family_id'] != 'T1pub': continue
    f = R + 'pool_pkb1/' + e['log']
    if f in F[e['problem_id']]: continue
    n = 0
    for l in open(f):
        x = json.loads(l)
        if x.get('node') and x['node'].get('result', {}).get('feasible'): n += 1
    F[e['problem_id']][f] = n
for c, v in sorted(F.items()): print('pool_pkb1', c, 'logs', len(v), 'logs with a feasible design', sum(n > 0 for n in v.values()))
n = 0; mx = 0; miss = 0
for d in ('t1pubw_eval', 't1pubo_eval'):
    fs = glob.glob(R + d + '/meas_*/runs/sft/episodes_T1pub/*/*.jsonl')
    print(d, len(fs), collections.Counter(f.split('/')[-6 + 1] for f in fs))
    for f in fs[:1]:
        last = [json.loads(l) for l in open(f)][-1]; print({k: (v if not isinstance(v, (list, dict)) else type(v).__name__) for k, v in last.items()})
f = json.loads(open(R + 'pool_t1s/' + json.loads(open(R + 'pool_t1s/pool.jsonl').readline())['log']).readline())['problem']
print({k: (v if k not in ('witnesses_private',) and len(str(v)) < 300 else '...') for k, v in f.items()})
V = collections.Counter()
for l in list(open(R + 'pool_t1s/pool.jsonl'))[::25]:
    e = json.loads(l); s = open(R + 'pool_t1s/' + e['log']).read().split('\n')[1]
    d = (json.loads(s).get('node') or {}).get('design') or {}
    V.update(set(str(k) for k in (d.get('params') or d)))
print('T1s design fields in 154 starts', V.most_common(25))
