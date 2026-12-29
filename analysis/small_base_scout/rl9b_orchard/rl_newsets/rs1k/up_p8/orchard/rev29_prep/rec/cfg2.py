import json, re, glob, os
R = '/project/community/wxu2/dopt_b1_9b/'
C = json.load(open(R + 'rev29_prep/rec/cfg.json'))
def walk(d, p=''):
    if isinstance(d, dict):
        for k, v in d.items(): yield from walk(v, p + '.' + str(k))
    else: yield p[1:], d
for s, c in C.items():
    hit = {k: v for k, v in walk(c) if re.search(r'loss_mode|policy_loss|rollout_is|sampler|calculate_log|_true|entropy_coeff$|dopt_quota|anchor', k) and v not in (None, '')}
    print('##', s, json.dumps(hit)[:900])
    for q in ('QUOTAS.json', 'quotas.json'):
        if os.path.exists(R + s + '/' + q): print('   QUOTAS', open(R + s + '/' + q).read().replace('\n', ' ')[:700])
