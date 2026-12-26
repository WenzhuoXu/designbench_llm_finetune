"""Repeated-direction share of the update gradient, from the stored Adam state: rho = (m^2/v - f_t) / (1 - f_t), f_t = the value of
sum m^2 / sum v for gradients uncorrelated between updates (betas .9 / .95, bias-corrected). Last stored checkpoint(s) of every stage."""
import glob, os, sys, torch
R = "/project/community/wxu2/dopt_b1_9b"
loc = lambda x: x._local_tensor if hasattr(x, "_local_tensor") else x
for d in ("t4d1c", "t4d1c2", "lab27", "rs1k2", "t4d1p", "rs1k3", "imp1", "pkb1", "txr1", "exr1", "fcr1", "cbr1", "mfr1", "sgo1L", "gpk1g", "mpr1"):
    P = [p for p in glob.glob(f"{R}/{d}/ckpt_*/global_step_*/actor") if os.path.exists(p + "/optim_world_size_4_rank_3.pt")]
    P.sort(key=lambda p: int(p.split("global_step_")[1].split("/")[0]))
    if not P: print(d, "no optimizer state on disk"); continue
    for p in P[-2:]:
        sm = sv = 0.0; T = set()
        for r in range(4):
            o = torch.load(f"{p}/optim_world_size_4_rank_{r}.pt", map_location="cpu", weights_only=False); b1, b2 = o["param_groups"][0]["betas"]
            for s in o["state"].values():
                if "exp_avg" not in s: continue
                t = float(s["step"]); T.add(t)
                sm += float((loc(s["exp_avg"]).double() ** 2).sum()) / (1 - b1 ** t) ** 2; sv += float(loc(s["exp_avg_sq"]).double().sum()) / (1 - b2 ** t)
        t = max(T); f = (1 - b1) ** 2 * (1 - b1 ** (2 * t)) / (1 - b1 * b1) / (1 - b1 ** t) ** 2; x = sm / sv
        print("%-7s step %3d optimizer step %s betas %s,%s m2/v %.4f floor %.4f repeated share %.4f rms update-gradient %.4g" % (d, int(p.split("global_step_")[1].split("/")[0]), sorted(T), b1, b2, x, f, (x - f) / (1 - f) if t > 1 else float("nan"), sv ** .5), flush=True)
