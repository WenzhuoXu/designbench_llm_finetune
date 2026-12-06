import json, math, sys
d = json.load(open(sys.argv[1]))
P = {}
for r in d['per_problem']:
    sc = r['scale_of_record']
    P.setdefault(r['method'], {})[r['problem_id']] = (r['family'], r['S_B_' + sc], r['S_20_' + sc], sc)
def pair(a, b, m, fam=None):
    k = 1 if m == 'S_B' else 2
    xs = [P[a][p][k] - P[b][p][k] for p in P[a] if p in P[b] and (fam is None or P[a][p][0] == fam)]
    n = len(xs); mu = sum(xs) / n
    se = math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1) / n)
    w = sum(x > 1e-9 for x in xs); l = sum(x < -1e-9 for x in xs)
    return '%+.3f (%.3f, %d/%d/%d)' % (mu, se, w, n - w - l, l)
def mean(a, fam, k=1):
    xs = [v[k] for p, v in P[a].items() if fam is None or v[0] == fam]
    return sum(xs) / len(xs)
B, R1, R2, R3, G = 'base_qwen35_9b', 'cs1_qwen35_9b', 'cs2_qwen35_9b', 'cs3_qwen35_9b', 'base_qwen38'
print('scales', {f: sorted({v[3] for v in P[R3].values() if v[0] == f}) for f in 'T1 T2 T3 T4'.split()})
print('| family | r3-base dS_B | r3-r2 dS_B | r3-r2 dS_20 | r3-r1 dS_B | 27B-r3 dS_B | gap closed r1/r2/r3 |')
for f in ['T1', 'T2', 'T3', 'T4', None]:
    gap = mean(G, f) - mean(B, f)
    gc = '/'.join('%d%%' % round(100 * (mean(x, f) - mean(B, f)) / gap) for x in (R1, R2, R3))
    print('|', f or 'all 40', '|', pair(R3, B, 'S_B', f), '|', pair(R3, R2, 'S_B', f), '|', pair(R3, R2, 'S_20', f), '|',
          pair(R3, R1, 'S_B', f), '|', pair(G, R3, 'S_B', f), '|', gc, '|')
print('| family | S_B base r1 r2 r3 27B | S_20 base r1 r2 r3 27B |')
for f in ['T1', 'T2', 'T3', 'T4', None]:
    print('|', f or 'all', '|', ' '.join('%.3f' % mean(x, f) for x in (B, R1, R2, R3, G)), '|',
          ' '.join('%.3f' % mean(x, f, 2) for x in (B, R1, R2, R3, G)), '|')
