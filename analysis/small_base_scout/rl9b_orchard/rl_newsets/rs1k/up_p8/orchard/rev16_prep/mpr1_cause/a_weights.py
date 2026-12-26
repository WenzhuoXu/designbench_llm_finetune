"""a_weights.py OUT.json: adapter movement of mpr1 (72 updates) and fcr1 (17) from their stored checkpoints (LoRA shards of 4 ranks).
B starts at zero, so |B_t| is the exact distance of B from the start; A is measured from the first stored checkpoint."""
import json, math, sys, os, glob
import torch
torch.set_num_threads(8)
R = "/project/community/wxu2/dopt_b1_9b"

def loc(t):
    return (t._local_tensor if hasattr(t, "_local_tensor") else t).detach().float().flatten()

def load(d):
    A, B, n = [], [], 0
    for r in range(4):
        sd = torch.load(f"{d}/actor/model_world_size_4_rank_{r}.pt", map_location="cpu", weights_only=False)
        for k in sorted(sd):
            if "lora_A" in k: A.append(loc(sd[k]))
            elif "lora_B" in k: B.append(loc(sd[k]))
            else: n += 1
    return torch.cat(A), torch.cat(B), n

def opt(d):
    sm = sv = n = sr = 0.0; steps = set(); lr = set()
    for r in range(4):
        o = torch.load(f"{d}/actor/optim_world_size_4_rank_{r}.pt", map_location="cpu", weights_only=False)
        g = o["param_groups"][0]; lr.add(float(g["lr"])); b1, b2 = g["betas"]; eps = g["eps"]; wd = g.get("weight_decay")
        for s in o["state"].values():
            if "exp_avg" not in s: continue
            t = float(s["step"]); steps.add(t)
            m = loc(s["exp_avg"]) / (1 - b1 ** t); v = loc(s["exp_avg_sq"]) / (1 - b2 ** t)
            sm += float((m.double() ** 2).sum()); sv += float(v.double().sum()); n += m.numel()
            sr += float((m.abs() / (v.sqrt() + eps)).double().sum())
    return {"steps": sorted(steps), "lr": sorted(lr), "betas": [b1, b2], "eps": eps, "wd": wd, "m_over_v": sm / sv, "mean_abs_step_in_lr": sr / n, "n": n}

out = {}
for name, pat, T in (("fcr1", f"{R}/fcr1/ckpt_gpg/global_step_%d", 17), ("mpr1", f"{R}/mpr1/ckpt_mpr/global_step_%d", 72)):
    rows, pA = [], None
    path = 0.0
    ts = [t for t in range(1, T + 1) if os.path.exists(f"{pat % t}/actor/model_world_size_4_rank_3.pt")]
    for t in ts:
        A, B, extra = load(pat % t)
        if pA is None: A1, pB, pd = A, torch.zeros_like(B), None
        dB = B - pB; dA = (A - pA) if pA is not None else torch.zeros_like(A)
        path += float(dB.norm())
        r = {"t": t, "B": float(B.norm()), "A": float(A.norm()), "dA_from_1": float((A - A1).norm()), "stepB": float(dB.norm()), "stepA": float(dA.norm()),
             "pathB": path, "eff": float(B.norm()) / path, "cos_prev": float(torch.dot(dB, pd) / (dB.norm() * pd.norm())) if pd is not None else None}
        rows.append(r); pA, pB, pd = A, B, dB
        print(name, json.dumps(r), flush=True)
    o = {}
    for t in sorted({ts[0], ts[len(ts) // 2], ts[-1]}):
        o[t] = opt(pat % t); print(name, t, json.dumps(o[t]), flush=True)
    out[name] = {"rows": rows, "opt": o, "nB": B.numel(), "nA": A.numel(), "non_lora": extra}
    json.dump(out, open(sys.argv[1], "w"))

from safetensors import safe_open
fs = {n: safe_open(f"{R}/{n}_eval/adapter_step{s}/adapter_model.safetensors", "pt") for n, s in (("fcr1", 17), ("mpr1", 72))}
ks = [k for k in fs["mpr1"].keys() if "lora_A" in k]
n2 = {"fcr1": 0.0, "mpr1": 0.0}; dot = 0.0
for k in ks:
    W = {}
    for n, f in fs.items():
        a, b = f.get_tensor(k).float(), f.get_tensor(k.replace("lora_A", "lora_B")).float()
        W[n] = 2.0 * (b @ a); n2[n] += float((W[n].double() ** 2).sum())
    dot += float((W["fcr1"].double() * W["mpr1"].double()).sum())
out["dW"] = {"fcr1": math.sqrt(n2["fcr1"]), "mpr1": math.sqrt(n2["mpr1"]), "cos": dot / math.sqrt(n2["fcr1"] * n2["mpr1"]), "modules": len(ks)}
print("dW", out["dW"], flush=True)
json.dump(out, open(sys.argv[1], "w"))
