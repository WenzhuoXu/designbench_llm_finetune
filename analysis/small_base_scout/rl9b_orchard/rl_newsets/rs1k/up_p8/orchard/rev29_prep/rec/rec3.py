"""mpr1 / tlc17b token counts, coefficients and |A|; rows and tokens of the gaining stages."""
import json, statistics as st, sys, os, glob
sys.path.insert(0, '/project/community/wxu2/dopt_b1_9b/mpr1_cause')
from keys import steps
R = '/project/community/wxu2/dopt_b1_9b/'
def q(v):
    v = sorted(x for x in v if x is not None); n = len(v)
    return 'median %.5g, first-to-last range %.5g-%.5g, n %d' % (st.median(v), v[0], v[-1], n) if v else 'none'
M = [json.loads(l) for l in open(R + 'mpr1/mpr_records.jsonl')]
print('mpr1 records', len(M), sorted(M[0])[:60])
for k in ('N', 'Z_PG', 'Z_on', 'A_on_abs_mean', 'rows_on', 'rows_off', 'anchor_rows'):
    v = [m.get(k) for m in M]
    print('mpr1', k, q(v) if not isinstance(v[0], dict) else {x: q([y[x] for y in v]) for x in v[0]})
print('mpr1 Z_anchor', M[-1].get('Z_anchor'), {x: q([m['Z_anchor'][x] for m in M]) for x in M[0]['Z_anchor']} if isinstance(M[0].get('Z_anchor'), dict) else q([m.get('Z_anchor') for m in M]))
for d, f in (('mpr1', 'train_mpr.log'), ('tlc17b', 'train_tlc.log')):
    S = steps(R + d + '/logs/' + f); ks = sorted({k for s in S.values() for k in s if 'mpr/' in k or 'coef' in k})
    n = len(S); ss = sorted(S); a, b = ss[:n // 4], ss[-(n // 4):]
    for k in ks:
        g = lambda x: [S[s][k] for s in x if k in S[s]]
        print('  ', d, k, 'median all %.5g first quarter %.5g last quarter %.5g' % tuple(st.median(g(x)) if g(x) else float('nan') for x in (ss, a, b)))
for d in ('rs1k2', 't4d1c', 't4d1p', 'pkb1'):
    S = steps(R + d + '/logs/train_gpg.log')
    ks = [k for k in S[max(S)] if 'token' in k and 'timing' not in k or k in ('dopt/groups', 'dopt/groups_with_signal', 'dopt/update_minutes')]
    print(d, {k: round(st.median([s[k] for s in S.values() if k in s]), 5) for k in ks}, 'response tokens trained = rows x mean', q([s['dopt/rows_trained'] * s['response_length/mean'] for s in S.values()]))
for d in ('rs1k2', 't4d1c', 't4d1p', 'pkb1', 'mpr1', 'tlc17b'):
    fs = glob.glob(R + d + '/rollout_cache/*')
    print(d, 'rollout_cache entries', len(fs), sorted(os.path.basename(x) for x in fs)[-3:], '%.1f GB' % (sum(os.path.getsize(x) for x in fs if os.path.isfile(x)) / 1e9))
