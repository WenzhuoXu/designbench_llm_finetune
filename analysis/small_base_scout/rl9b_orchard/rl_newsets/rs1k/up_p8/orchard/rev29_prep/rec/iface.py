"""t1pubo minus t1pubw per circuit (paired by seed), (a)/(b) per circuit, token lengths at calls 1/10/20/30/40. Input: diss JSONs."""
import json, math, statistics as st, sys
W, O = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
se = lambda v: st.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else float('nan')
def S(e):
    q = e['q'][1:41]
    return .7 * sum(q) / 40 + .3 * q[-1]
def ck(E): return max(abs(S(e) - e['S']) for e in E)
print('S recomputed against stored, max difference', {(n, l): ck(E) for n, D in (('w', W), ('o', O)) for l, E in D.items()})
def idx(E): return {(e['p'], e['s']): e for e in E}
P = ['Fan_SMC', 'Peng_ACBC', 'Peng_IAC', 'Sau_CFCC']; SD = range(21)
def pair(A, B, f, name):
    a, b = idx(A), idx(B); d = {p: [f(a[p, s]) - f(b[p, s]) for s in SD] for p in P}
    pm = [st.mean(d[p]) for p in P]; sm = [st.mean(d[p][i] for p in P) for i in range(21)]
    print('%-34s' % name, ' '.join('%s %+.4f (%.4f)' % (p, st.mean(d[p]), se(d[p])) for p in P), '| mean %+.4f (SE_prob %.4f; SE_seed %.4f)' % (st.mean(pm), se(pm), se(sm)))
for l in ('cs3', 'fcr1g17'):
    pair(O[l], W[l], S, 't1pubo - t1pubw ' + l)
    pair(O[l], W[l], lambda e: float('cross' in e), '   feasible ' + l)
    a, b = idx(O[l]), idx(W[l]); print('     feasible counts of 21, t1pubo / t1pubw:', {p: (sum('cross' in a[p, s] for s in SD), sum('cross' in b[p, s] for s in SD)) for p in P})
d = {p: [(S(idx(O['fcr1g17'])[p, s]) - S(idx(O['cs3'])[p, s])) - (S(idx(W['fcr1g17'])[p, s]) - S(idx(W['cs3'])[p, s])) for s in SD] for p in P}
pm = [st.mean(d[p]) for p in P]; sm = [st.mean(d[p][i] for p in P) for i in range(21)]
print('interaction (fcr1g17 - cs3 on t1pubo) - (on t1pubw)', {p: '%+.4f (%.4f)' % (st.mean(d[p]), se(d[p])) for p in P}, '%+.4f (%.4f; %.4f)' % (st.mean(pm), se(pm), se(sm)))
print('== lengths: prompt mean/p95, think mean/p95 by call')
def pc(v, p):
    v = sorted(v); return v[min(len(v) - 1, int(math.ceil(p * len(v))) - 1)]
for n, D in (('t1pubw', W), ('t1pubo', O)):
    for l in D:
        for c in ('1', '10', '20', '30', '40'):
            x = [e['lens'][c] for e in D[l] if c in e['lens'] and e['lens'][c][0]]
            if not x: continue
            pr = [z[0] for z in x]; th = [z[1] or 0 for z in x]; an = [(z[1] or 0) + (z[2] or 0) for z in x]
            print(n, l, 'call', c, 'n', len(x), 'prompt %.0f / %d' % (st.mean(pr), pc(pr, .95)), 'think %.0f / %d' % (st.mean(th), pc(th, .95)), 'reply (think + answer) %.0f / %d' % (st.mean(an), pc(an, .95)))
