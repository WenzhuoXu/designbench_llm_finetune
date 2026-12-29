"""Item 3: Frobenius norms of the stage 17 adapter at steps 28, 56, 84, 112 from the checkpoints (fp32 rank files, joined as convert_verl_lora.py does)."""
import glob, json, math, re, torch
torch.set_num_threads(4)
R9 = "/project/community/wxu2/dopt_b1_9b/"
D = {28: R9 + "st17_cause/ckpt/s28", 56: R9 + "st17_cause/ckpt/s56", 84: R9 + "st17_cause/ckpt/s84", 112: R9 + "tlc17b/ckpt_tlc/global_step_112/actor"}
def load(d):
    P = [torch.load("%s/model_world_size_4_rank_%d.pt" % (d, r), map_location="cpu", weights_only=False) for r in range(4)]
    out = {}
    for k in P[0]:
        if "lora_" not in k: continue
        v = [p[k] for p in P]
        t = torch.cat([x._local_tensor for x in v], 0) if hasattr(v[0], "_local_tensor") else v[0]
        assert tuple(t.shape) == tuple(v[0].shape), k
        out[k] = t.to(torch.float32)
    return out
for s, d in D.items():
    m = json.load(open(d + "/lora_train_meta.json")); sc = m["lora_alpha"] / m["r"]
    T = load(d); a = b = w = 0.0; n = 0; mod = {}
    for k in T:
        if "lora_A" not in k: continue
        A, B = T[k].double(), T[k.replace("lora_A", "lora_B")].double()
        x = sc * sc * float(torch.trace((B.T @ B) @ (A @ A.T))); n += 1
        a += float((A * A).sum()); b += float((B * B).sum()); w += x
        t = re.search(r"\.([A-Za-z0-9_]+)\.lora_A", k).group(1); mod[t] = mod.get(t, 0.0) + x
    print("step", s, "modules", n, "scale", sc, "|A| %.4f |B| %.5f |dW| %.5f" % (math.sqrt(a), math.sqrt(b), math.sqrt(w)), {k: round(math.sqrt(v), 4) for k, v in sorted(mod.items())}, flush=True)
