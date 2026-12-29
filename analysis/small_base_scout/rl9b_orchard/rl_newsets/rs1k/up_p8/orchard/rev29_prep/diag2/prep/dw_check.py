"""dw_check.py: trainer_diag2.dw_record on two stored checkpoints of arm 1 against gram.py's own sums on the same files (|dW|^2 and the cosine of the two steps)."""
import json, math, os, sys
sys.path.insert(0, "/project/community/wxu2/dopt_b1_9b/rev29_prep/rec")
R = "/project/community/wxu2/dopt_b1_9b/"
src = open(R + "rev29_prep/rec/gram.py").read().split("def share(d):")[0]
ns = {}
exec(src, ns)
import torch
import dopt_rl.trainer_diag2 as TR
a, b = int(sys.argv[1]), int(sys.argv[2])
CK = R + "diag1_unpin_rl/ckpt_tlc/global_step_%d"
run = sys.argv[3]
os.makedirs(run + "/kept", exist_ok=True)
for s in (a, b):
    p = run + "/kept/global_step_%d" % s
    if not os.path.islink(p):
        os.symlink(CK % s, p)
if os.path.exists(run + "/dw.jsonl"):
    os.replace(run + "/dw.jsonl", run + "/dw.old")
TR.dw_record(run, CK % a, a, [a, b])
TR.dw_record(run, CK % b, b, [a, b])
got = [json.loads(l) for l in open(run + "/dw.jsonl")]
W = {s: ns["load"](CK % s + "/actor") for s in (a, b)}
def ip(x, y):
    t = 0.0
    for k in x:
        if "lora_A" in k:
            kb = k.replace("lora_A", "lora_B")
            t += 4.0 * float(((x[kb].double().T @ y[kb].double()) * (x[k].double() @ y[k].double().T)).sum())
    return t
aa, bb, ab = ip(W[a], W[a]), ip(W[b], W[b]), ip(W[a], W[b])
c = (ab - aa) / math.sqrt(aa * (bb - 2 * ab + aa))
print("dw_record", got)
print("gram     ", {"dW2": [aa, bb], "cos": c, "modules": sum("lora_A" in k for k in W[a])})
ok = abs(got[0]["dW2"] / aa - 1) < 1e-4 and abs(got[1]["dW2"] / bb - 1) < 1e-4 and abs(list(got[1]["cos"].values())[0] - c) < 1e-4
print("dw_check", "ok" if ok else "DIFFERENT")
