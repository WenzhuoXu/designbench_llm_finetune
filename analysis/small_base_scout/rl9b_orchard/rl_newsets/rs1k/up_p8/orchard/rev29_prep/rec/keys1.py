import sys, glob
sys.path.insert(0, '/project/community/wxu2/dopt_b1_9b/mpr1_cause')
from keys import steps
R = '/project/community/wxu2/dopt_b1_9b/'
for d in ('rs1k2', 't4d1c', 't4d1p', 'pkb1', 'mpr1', 'tlc17b'):
    for p in sorted(glob.glob(R + d + '/logs/train*.log')):
        try:
            S = steps(p)
        except Exception as e:
            print(p, repr(e)); continue
        if not S:
            print(p, 'no steps'); continue
        s = max(S)
        print('##', p[len(R):], len(S), min(S), max(S))
        print('  ', {k: (round(v, 7) if isinstance(v, float) else v) for k, v in S[s].items() if any(w in k for w in ('kl', 'grad', 'loss', 'adv', 'clip', 'logratio', 'token', 'scale', 'sigma', 'rows'))})
