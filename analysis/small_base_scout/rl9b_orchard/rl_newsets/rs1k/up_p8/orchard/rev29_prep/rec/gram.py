"""Gram matrix <dW_i, dW_j> over the stored checkpoints of a stage (dW = scale * B @ A of every LoRA module, fp32 rank files), the same for B, and the
Adam repeated share of every checkpoint that keeps its optimizer state. OUT.json STAGE [STAGE...]"""
import glob, json, math, os, re, sys, torch
torch.set_num_threads(int(os.environ.get("NT", "6")))
R = "/project/community/wxu2/dopt_b1_9b/"
loc = lambda x: x._local_tensor if hasattr(x, "_local_tensor") else x
def load(d):
    P = [torch.load("%s/model_world_size_4_rank_%d.pt" % (d, r), map_location="cpu", weights_only=False) for r in range(4)]
    o = {}
    for k in P[0]:
        if "lora_" not in k: continue
        v = [p[k] for p in P]
        t = torch.cat([loc(x) for x in v], 0) if hasattr(v[0], "_local_tensor") else v[0]
        assert tuple(t.shape) == tuple(v[0].shape), k
        o[k] = t.to(torch.float32)
    return o
def share(d):
    if not os.path.exists(d + "/optim_world_size_4_rank_3.pt"): return None
    sm = sv = 0.0; T = set()
    for r in range(4):
        o = torch.load("%s/optim_world_size_4_rank_%d.pt" % (d, r), map_location="cpu", weights_only=False); b1, b2 = o["param_groups"][0]["betas"]
        for s in o["state"].values():
            if "exp_avg" not in s: continue
            t = float(s["step"]); T.add(t)
            sm += float((loc(s["exp_avg"]).double() ** 2).sum()) / (1 - b1 ** t) ** 2; sv += float(loc(s["exp_avg_sq"]).double().sum()) / (1 - b2 ** t)
    t = max(T); f = (1 - b1) ** 2 * (1 - b1 ** (2 * t)) / (1 - b1 * b1) / (1 - b1 ** t) ** 2; x = sm / sv
    return {"optimizer_step": sorted(T), "betas": [b1, b2], "r": x, "f": f, "share": (x - f) / (1 - f) if t > 1 else None, "rms_grad": sv ** .5}
out = json.load(open(sys.argv[1])) if os.path.exists(sys.argv[1]) else {}
for st in sys.argv[2:]:
    D = {int(p.split("global_step_")[1].split("/")[0]): p for p in glob.glob(R + st + "/ckpt_*/global_step_*/actor") if os.path.exists(p + "/model_world_size_4_rank_3.pt")}
    for p in glob.glob(R + "rev29_prep/rec/ckpt/" + st + "/s*"):
        if os.path.exists(p + "/model_world_size_4_rank_3.pt"): D[int(p.split("/s")[-1])] = p
    ss = sorted(D); W = {}
    for s in ss: W[s] = load(D[s])
    sc = 2.0; m = D[ss[0]] + "/lora_train_meta.json"
    if os.path.exists(m): j = json.load(open(m)); sc = j["lora_alpha"] / j["r"]
    n = len(ss); G = torch.zeros(n, n, dtype=torch.float64); GB = torch.zeros(n, n, dtype=torch.float64); GA = torch.zeros(n, n, dtype=torch.float64)
    ks = [k for k in W[ss[0]] if "lora_A" in k]
    for k in ks:
        kb = k.replace("lora_A", "lora_B")
        A = [W[s][k].double() for s in ss]; B = [W[s][kb].double() for s in ss]
        for i in range(n):
            for j in range(i, n):
                bb = B[i].T @ B[j]; aa = A[i] @ A[j].T
                x = sc * sc * float((bb * aa).sum()); G[i, j] += x; GB[i, j] += float((B[i] * B[j]).sum()); GA[i, j] += float((A[i] * A[j]).sum())
                if i != j: G[j, i] += x; GB[j, i] = GB[i, j]; GA[j, i] = GA[i, j]
    out[st] = {"steps": ss, "scale": sc, "modules": len(ks), "G": G.tolist(), "GB": GB.tolist(), "GA": GA.tolist(), "adam": {str(s): share(D[s]) for s in ss}}
    json.dump(out, open(sys.argv[1] + ".tmp", "w")); os.replace(sys.argv[1] + ".tmp", sys.argv[1])
    print(st, ss, "|dW|", [round(math.sqrt(float(G[i, i])), 4) for i in range(n)], {s: (round(a["r"], 4), round(a["f"], 4), a["share"] and round(a["share"], 4)) for s, a in ((s, out[st]["adam"][str(s)]) for s in ss) if a}, flush=True)
