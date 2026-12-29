"""Per-update training quantities of rs1k2, t4d1c, t4d1p, pkb1 against mpr1 and tlc17b, from the trainer logs. OUT_DIR."""
import csv, glob, os, statistics as st, sys
sys.path.insert(0, '/project/community/wxu2/dopt_b1_9b/mpr1_cause')
from keys import steps
R = '/project/community/wxu2/dopt_b1_9b/'
O = sys.argv[1]
os.makedirs(O, exist_ok=True)
LOG = {'rs1k2': 'train_gpg.log', 't4d1c': 'train_gpg.log', 't4d1p': 'train_gpg.log', 'pkb1': 'train_gpg.log', 'txr1': 'train_gpg.log', 'fcr1': 'train_gpg.log', 'mpr1': 'train_mpr.log', 'tlc17b': 'train_tlc.log'}
med = lambda v: st.median(v) if v else float('nan')
def q(S, f):
    ks = sorted(S); n = max(1, len(ks) // 4)
    g = lambda kk: [x for x in (f(S[k]) for k in kk) if x is not None and x == x]
    return med(g(ks)), med(g(ks[:n])), med(g(ks[-n:]))
F = {
 'kl_loss as logged': lambda d: d.get('actor/kl_loss'),
 'kl_coef': lambda d: d.get('actor/kl_coef'),
 'KL part of the loss': lambda d: d['actor/kl_loss'] * d['actor/kl_coef'] if 'actor/kl_loss' in d else None,
 'pg_loss': lambda d: d.get('actor/pg_loss'),
 '|pg_loss|': lambda d: abs(d['actor/pg_loss']) if 'actor/pg_loss' in d else None,
 'KL part / |pg_loss|': lambda d: d['actor/kl_loss'] * d['actor/kl_coef'] / abs(d['actor/pg_loss']) if d.get('actor/pg_loss') else None,
 'grad_norm': lambda d: d.get('actor/grad_norm'),
 'mean |A| of trained rows': lambda d: d.get('dopt/adv_abs_mean_trained'),
 'rows trained': lambda d: d.get('dopt/rows_trained'),
 'max |A|': lambda d: max(abs(d.get('critic/advantages/max', 0)), abs(d.get('critic/advantages/min', 0))),
 'response_length/mean': lambda d: d.get('response_length/mean'),
 'ppo_kl': lambda d: d.get('actor/ppo_kl'),
 'logratio_abs': lambda d: d.get('actor/logratio_abs'),
 'lr': lambda d: d.get('actor/lr'),
 'clipfrac_mb0': lambda d: d.get('actor/clipfrac_mb0'),
}
W = csv.writer(open(O + '/per_update.csv', 'w'))
keys = ['actor/kl_loss', 'actor/kl_coef', 'actor/pg_loss', 'actor/loss', 'actor/grad_norm', 'dopt/adv_abs_mean_trained', 'dopt/rows_trained', 'critic/advantages/max', 'critic/advantages/min', 'response_length/mean', 'actor/ppo_kl', 'actor/logratio_abs', 'actor/lr',
        'actor/mpr/mu_over_pi', 'actor/mpr/coef_on_T1pub_repair', 'actor/mpr/coef_on_T1s_repair', 'actor/mpr/coef_on_T4_improve', 'actor/mpr/coef_on_T4_repair', 'actor/mpr/coef_on_T1pub_improve', 'actor/mpr/coef_off_T4_improve', 'actor/mpr/coef_off_T4_repair', 'actor/mpr/coef_off_T1pub_repair', 'actor/mpr/coef_off_T1pub_improve']
W.writerow(['stage', 'update'] + keys)
for d, f in LOG.items():
    p = R + d + '/logs/' + f
    if not os.path.exists(p):
        print(d, 'no log'); continue
    S = steps(p)
    print('##', d, 'updates logged', len(S), min(S), max(S), '| median, first quarter, last quarter')
    for k, g in F.items():
        try: a = q(S, g)
        except Exception as e: a = repr(e)
        print('   %-28s' % k, a if isinstance(a, str) else ' '.join('%.5g' % x for x in a))
    print('   kl_loss series', ' '.join('%.3g' % S[k].get('actor/kl_loss', float('nan')) for k in sorted(S)))
    print('   grad_norm series', ' '.join('%.3g' % S[k].get('actor/grad_norm', float('nan')) for k in sorted(S)))
    for s in sorted(S):
        W.writerow([d, s] + [S[s].get(k, '') for k in keys])
    fam = [k for k in S[max(S)] if 'kl' in k.lower() and k not in ('actor/kl_loss', 'actor/kl_coef')]
    print('   other kl keys logged:', fam)
