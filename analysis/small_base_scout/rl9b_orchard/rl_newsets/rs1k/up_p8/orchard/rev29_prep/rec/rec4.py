"""Task 2.1/2.2: start, updates, replies and telemetry (median | first quarter | last quarter) of every RL stage from its trainer logs."""
import glob, os, re, statistics as st, sys
sys.path.insert(0, '/project/community/wxu2/dopt_b1_9b/mpr1_cause')
from keys import steps
R = '/project/community/wxu2/dopt_b1_9b/'
S = 'rs1k rs1k2 t4d1c t4d1p rs1k3 imp1 pkb1 txr1 exr1 fcr1 cbr1 mfr1 cbd1e sgo1 sgo1L gpk1 gpk1c2 gpk1g mpr1 tlc17b'.split()
med = lambda v: st.median(v) if v else float('nan')
F = {'grad_norm': 'actor/grad_norm', 'mean|A|': 'dopt/adv_abs_mean_trained', 'rows': 'dopt/rows_trained', 'kl_loss': 'actor/kl_loss', 'kl_coef': 'actor/kl_coef', '|pg_loss|': 'actor/pg_loss', 'resp_len': 'response_length/mean', 'clipfrac': 'actor/clipfrac_mb0', 'ppo_kl': 'actor/ppo_kl'}
for s in S:
    print('##', s)
    f = next((R + s + '/' + x for x in ('START_USED.env', 'START.env') if os.path.exists(R + s + '/' + x)), None)
    if f:
        for l in open(f):
            if re.search(r'MODEL|ADAPTER|LORA|RESUME|START_', l) and not l.startswith('#'): print('   ', os.path.basename(f), l.strip()[:230])
    L = [p for p in glob.glob(R + s + '/logs/train*.log')]
    for p in sorted(L, key=os.path.getsize)[-1:]:
        try: D = steps(p)
        except Exception as e: print('   log', p, repr(e)); continue
        if not D: print('   no updates in', p); continue
        ks = sorted(D); n = max(1, len(ks) // 4); o = []
        for k, m in F.items():
            g = lambda kk: med([abs(D[x][m]) if k == '|pg_loss|' else D[x][m] for x in kk if m in D[x] and D[x][m] == D[x][m]])
            o.append('%s %.3g|%.3g|%.3g' % (k, g(ks), g(ks[:n]), g(ks[-n:])))
        print('   ', os.path.basename(p), 'updates', len(ks), ks[0], '-', ks[-1], '; '.join(o))
        t = [k for k in D[ks[-1]] if 'grad_norm' in k or 'optim' in k or 'num_steps' in k or 'clip' in k]
        print('    grad above the clip 1.0:', sum(D[k].get('actor/grad_norm', 0) > 1 for k in ks), 'keys', t[:8])
