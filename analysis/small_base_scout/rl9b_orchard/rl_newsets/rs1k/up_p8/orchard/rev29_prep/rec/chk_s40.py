"""S_40 of the 420 T1pub episodes recomputed with harness_t1opw's score.trajectory and compared with the stored footer score."""
import collections, glob, json, re, sys
R = '/project/community/wxu2/dopt_b1_9b/'
sys.path.insert(0, R + 'harness_t1opw')
from dopt import score as S
mx, n, out = 0.0, collections.Counter(), []
shown = False
for d in ('t1pubw_eval', 't1pubo_eval'):
    for f in sorted(glob.glob(R + d + '/meas_*/runs/sft/episodes_T1pub/*/*.jsonl')):
        r = [json.loads(l) for l in open(f)]
        st = r[-1].get('score') or {}
        if not shown: print('stored score keys', list(st)); shown = True
        q = S.trajectory(r)['q']
        s = .7 * sum(q[1:41]) / 40 + .3 * q[40]
        k = next((x for x in ('S_40', 'S_B', 'S') if x in st), None)
        n[(d, k)] += 1
        if k:
            e = abs(st[k] - s); mx = max(mx, e)
            if e > 1e-9: out.append((f.split('/')[-1], st[k], s))
print(dict(n), 'max difference', mx, 'above 1e-9:', len(out), out[:3])
m = collections.Counter(); names = collections.Counter(); seen = 0
for l in open(R + 'pool_t1s/pool.jsonl'):
    e = json.loads(l); x = json.loads(open(R + 'pool_t1s/' + e['log']).read().split('\n')[1])
    d = (x.get('node') or {}).get('design') or {}
    seen += 1
    for k in (d.get('params') or d):
        t = 'w' if re.search(r'(^w_|_w$)', k) else 'l' if re.search(r'(^l_|_l$)', k) else re.sub(r'\d+', '#', k)
        names[t] += 1
print('T1s starts', seen, 'design fields by kind', names.most_common(40))
