"""|dW| (= alpha/r |B A| over all modules), |B|, |A| of every stored final adapter."""
import glob, json, math, os, torch
from safetensors import safe_open
torch.set_num_threads(2)
R = '/project/community/wxu2/dopt_b1_9b/'
out = {}
for d in sorted(set(os.path.dirname(p) for g in ('*_eval/adapter_step*/adapter_model.safetensors', 'adapters/run3/final/adapter_model.safetensors', 'lab27/step8/work/run/final/adapter_model.safetensors', 'cs4*/**/adapter_model.safetensors') for p in glob.glob(R + g, recursive=True))):
    c = json.load(open(d + '/adapter_config.json')); sc = c['lora_alpha'] / c['r']
    w = b2 = a2 = 0.0; n = 0
    with safe_open(d + '/adapter_model.safetensors', 'pt') as f:
        for k in f.keys():
            if 'lora_A' not in k: continue
            A = f.get_tensor(k).double(); B = f.get_tensor(k.replace('lora_A', 'lora_B')).double(); n += 1
            w += sc * sc * float(((B.T @ B) * (A @ A.T)).sum()); b2 += float((B * B).sum()); a2 += float((A * A).sum())
    out[d[len(R):]] = dict(dW=math.sqrt(w), B=math.sqrt(b2), A=math.sqrt(a2), modules=n, r=c['r'], alpha=c['lora_alpha'])
    print(d[len(R):], 'r', c['r'], 'alpha', c['lora_alpha'], 'modules', n, '|dW| %.4f |B| %.4f |A| %.3f' % (math.sqrt(w), math.sqrt(b2), math.sqrt(a2)), flush=True)
json.dump(out, open(R + 'rev29_prep/rec/norms.json', 'w'))
print('NORMS_DONE')
