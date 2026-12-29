"""tlc17b: per-cell scale and advantage quantities over updates 1-112, and the shares of sum |A|, sum A^2, sum think x |A| by kind of row, cell and circuit."""
import json, statistics as st
from collections import defaultdict
R = '/project/community/wxu2/dopt_b1_9b/tlc17b/'
rec = {}
for l in open(R + 'tlc17_records.jsonl'):
    r = json.loads(l); rec[r['step']] = r
rec = {s: r for s, r in rec.items() if s <= 112}
print('updates', len(rec), min(rec), max(rec))
def iqr(v):
    v = sorted(v); n = len(v); p = lambda q: v[min(n - 1, int(q * (n - 1) + .5))]
    return '%.4g [%.4g, %.4g] min %.4g max %.4g n %d' % (p(.5), p(.25), p(.75), v[0], v[-1], n)
for c in ('T1pub|repair', 'T1s|repair'):
    print('##', c)
    for k in ('S', 'div', 'A_L_abs_mean', 'u_abs_mean', 'A_abs_mean', 'clip_share', 'groups_on', 'designs', 'crossing', 'groups_crossing', 'invalid', 'budget', 'revisit', 'replies'):
        print('   %-16s' % k, iqr([rec[s]['cells'][c][k] for s in rec if rec[s]['cells'][c].get(k) is not None]))
print('ref', iqr([rec[s]['scale']['ref'] for s in rec if rec[s]['scale']['ref']]))
for k in ('N', 'Z_pg'):
    print(k, iqr([rec[s][k] for s in rec]))
for f in ('T2pub', 'T3', 'T4', 'T1pub'):
    print('Z_anc', f, iqr([rec[s]['Z_anc'].get(f, 0.0) for s in rec]))
NEW = {'solve', 'divergence'}
INV = {'refused', 'malformed', 'unfinished'}
kinds = defaultdict(int)
def cls(r):
    k, e = str(r['kind']), str(r['think_end'])
    kinds[(k, e, bool(r['valued']), bool(r['feas']))] += 1
    bud = e == 'budget'
    if k in NEW and not bud:
        return 'valued, crossing' if r['feas'] else 'valued, not crossing'
    if k in NEW and bud:
        return 'floor: budget-ended with a new design, crossing' if r['feas'] else 'floor: budget-ended with a new design, not crossing'
    if bud:
        return 'floor: budget-ended without a design'
    if k in INV:
        return 'floor: closed, invalid reply'
    return 'floor: closed, revisit'
T = defaultdict(lambda: defaultdict(lambda: [0, 0.0, 0.0, 0.0]))
tot = [0, 0.0, 0.0, 0.0]; U = [0.0, 0.0, 0.0]; AL = [0.0, 0.0, 0.0]; both = [0.0]
none = 0
for s, r in rec.items():
    for x in r['rows']:
        if x['A'] is None:
            none += 1; continue
        a, al, u, n = x['A'], x['aL'], x['u'], x['think'] or 0
        w = (1, abs(a), a * a, n * abs(a))
        for i in range(4): tot[i] += w[i]
        for i, v in enumerate((abs(u), u * u, n * abs(u))): U[i] += v
        for i, v in enumerate((abs(al), al * al, n * abs(al))): AL[i] += v
        both[0] += 2 * al * u
        cell = 'T1s' if x['problem_id'].startswith('T1s') else 'T1pub'
        for g, key in (('kind of row', cls(x)), ('cell', cell), ('kind x cell', cell + ' | ' + cls(x)), ('circuit', x['problem_id'].replace('T1pub_', '') if cell == 'T1pub' else 'T1s'), ('sign', 'A > 0' if a > 0 else 'A < 0')):
            for i in range(4): T[g][key][i] += w[i]
print('rows with a coefficient', tot[0], 'rows without (no contrast in the group or lost)', none)
for g in T:
    print('##', g)
    for k, v in sorted(T[g].items(), key=lambda z: -z[1][1]):
        print('   %-52s rows %6d (%.4f)  sum|A| %.4f  sum A^2 %.4f  sum think|A| %.4f  mean|A| %.5f' % (k, v[0], v[0] / tot[0], v[1] / tot[1], v[2] / tot[2], v[3] / tot[3], v[1] / v[0]))
print('length part u: sum|u| / sum|A| %.4f, sum u^2 / sum A^2 %.4f, think-weighted %.4f' % (U[0] / tot[1], U[1] / tot[2], U[2] / tot[3]))
print('level part A_L: sum|A_L| / sum|A| %.4f, sum A_L^2 / sum A^2 %.4f, think-weighted %.4f; cross term 2 A_L u / sum A^2 %.4f' % (AL[0] / tot[1], AL[1] / tot[2], AL[2] / tot[3], both[0] / tot[2]))
print('totals', tot)
print('kinds', {str(k): v for k, v in sorted(kinds.items(), key=lambda z: -z[1])})
