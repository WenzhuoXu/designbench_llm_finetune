"""Task 2.3: every stored episode set (footer scores) under the evaluation folders. One line a (folder, family, line): episodes, problems, seeds, mean raw S_40
(seeds within a problem, then problems), mean q_40, share feasible at 40."""
import collections, glob, json, os, re, sys
R = '/project/community/wxu2/dopt_b1_9b/'
roots = sorted(glob.glob(R + '*_eval')) + [R + 'rs1_prep/start_ref', R + 'eval', R + 'rs1_prep/heldout']
def last(f):
    n = os.path.getsize(f)
    with open(f, 'rb') as h:
        k = 1 << 16
        while True:
            h.seek(max(0, n - k)); b = h.read().rstrip(b'\n')
            i = b.rfind(b'\n')
            if i >= 0 or k >= n: return json.loads(b[i + 1:])
            k *= 4
out = []
for r in roots:
    if not os.path.isdir(r): continue
    for d, ds, fs in os.walk(r):
        ds[:] = [x for x in ds if x not in ('logs', 'tables', 'adapters') and not x.startswith('adapter_step')]
        e = [f for f in fs if f.endswith('.jsonl') and re.search(r'__s\d+\.jsonl$', f)]
        if not e: continue
        P = collections.defaultdict(list); bad = 0; q40 = collections.defaultdict(list); fe = []; seeds = set(); B = set()
        for f in e:
            try: x = last(d + '/' + f)
            except Exception: bad += 1; continue
            s = x.get('score') or {}
            if x.get('type') != 'footer' or 'S_B' not in s: bad += 1; continue
            p = f.split('__')[0]; P[p].append(s['S_B']); q40[p].append(s['q_B']); fe.append(bool(s['feasible_B'])); seeds.add(int(re.search(r'__s(\d+)\.jsonl$', f).group(1))); B.add(s['B'])
        if not P: continue
        m = lambda D: sum(sum(v) / len(v) for v in D.values()) / len(D)
        o = dict(dir=d[len(R):], n=len(fe), problems=len(P), seeds=len(seeds), seed_range=[min(seeds), max(seeds)], S=round(m(P), 4), q=round(m(q40), 4), feas=round(sum(fe) / len(fe), 3), B=sorted(B), no_footer=bad)
        out.append(o); print(o['dir'], o['n'], 'ep', o['problems'], 'prob', o['seeds'], 'seeds', o['seed_range'], 'S', o['S'], 'q', o['q'], 'feas', o['feas'], 'B', o['B'], 'bad', bad, flush=True)
json.dump(out, open(R + 'rev29_prep/rec/heldout.json', 'w'))
print('HELDOUT_DONE')
