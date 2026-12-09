"""Post-hoc group statistics for fit_v3 (same rows and definitions as dopt_vm.fit with --group-folds; adds the slope's
standard error and keys teacher groups by teacher set (teacher_v4 / flash9b) x problem). Rewrites the heads' group
entries in <F>_report.json; alpha deployed = sibling-group slope clipped to [0, 1] (unchanged definition)."""
import glob, json, sys
from collections import Counter
import numpy as np
sys.path.insert(0, "/project/community/wxu2/dopt_b1_9b/vm_prep")
from dopt_vm.fit import group_stats  # noqa: E402
from dopt_vm.spec import SOURCES  # noqa: E402
D = "/project/community/wxu2/dopt_b1_9b/vm_data"
O = D + "/fit_v3"
# teacher models per set
for lab, pat in (("teacher_v4", D + "/teacher_v4/teacher_T*/*/*.jsonl"), ("flash9b", D + "/flash9b/flash9b/teacher_dsv41f/*.jsonl")):
    c = Counter()
    for f in sorted(glob.glob(pat))[:400:20]:
        h = json.loads(open(f).readline())
        a = h.get("actor")
        a = json.loads(a.replace("'", '"')) if isinstance(a, str) and a.startswith("{") and False else a
        c[str(a.get("model") if isinstance(a, dict) else str(a)[:120])] += 1
    print("teacher set", lab, dict(c))
TEA, RL = SOURCES.index("teacher"), SOURCES.index("rl")
for F in ("T1", "T2", "T3", "T4"):
    rp = f"{O}/{F}_report.json"
    try:
        r = json.load(open(rp))
    except FileNotFoundError:
        print(F, "not done"); continue
    z = np.load(f"{D}/ext_v3/{F}.npz")
    oof = np.load(f"{O}/{F}_oof.npy")
    S = {0: r["S_fit"]["repair"], 1: r["S_fit"]["improve"]}
    yn = z["r_G"] / np.where(z["r_phase"] == 1, S[1], S[0])
    for p, h in ((0, "repair"), (1, "improve")):
        m = (z["r_phase"] == p) & ~np.isnan(oof)
        jt = m & (z["r_src"] == TEA) & (z["r_j"] > 0)
        js = m & (z["r_src"] == RL) & (z["r_j"] > 0)
        tg = group_stats(yn[jt], oof[jt], [f"{g}|{c}" for g, c in zip(z["r_group"][jt], z["r_calls"][jt])])
        sg = group_stats(yn[js], oof[js], [f"{g}|{c}" for g, c in zip(z["r_group"][js], z["r_calls"][js])])
        hd = r["heads"][h]
        hd["teacher_groups"], hd["sibling_groups"] = tg, sg
        hd["alpha"] = sg.get("alpha", 0.0)
        hd["alpha_from"] = "sibling groups" if "alpha" in sg else "not measured (no left-out RL sibling rows that are complete at equal calls): 0"
        rl_mc = int(((z["r_phase"] == p) & (z["r_src"] == RL) & z["r_complete"]).sum())
        hd["rl_complete_rows"] = rl_mc
        print(F, h, "rl complete rows", rl_mc, "| teacher", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in tg.items()},
              "| sibling", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in sg.items()})
    json.dump(r, open(rp + ".tmp", "w"), indent=1)
    import os
    os.replace(rp + ".tmp", rp)
    # deployed checkpoint carries alpha: rewrite its meta
    import torch
    ck = torch.load(f"{O}/V_{F}.pt", map_location="cpu", weights_only=False)
    ck["alpha"] = {h: r["heads"][h]["alpha"] for h in ("repair", "improve")}
    torch.save(ck, f"{O}/V_{F}.pt.tmp"); os.replace(f"{O}/V_{F}.pt.tmp", f"{O}/V_{F}.pt")
    print(F, "checkpoint alpha", ck["alpha"])
# T1 improve: share of out-of-fold error from T1_Peng_IAC_Pin_3_0105, EV with and without it, EV in head units
r = json.load(open(f"{O}/T1_report.json"))
z = np.load(f"{D}/ext_v3/T1.npz"); oof = np.load(f"{O}/T1_oof.npy")
S = r["S_fit"]["improve"]
m = (z["r_phase"] == 1) & ~np.isnan(oof) & (z["r_src"] != RL)
y, v, p = z["r_G"][m] / S, oof[m], z["r_problem"][m]
k = np.maximum(1.0, np.expm1(np.abs(z["g"][z["r_state"][m], 5])))
ev = lambda a, b: 1 - np.var(a - b) / np.var(a)
w = p == "T1_Peng_IAC_Pin_3_0105"
print("T1 improve v3: rows", m.sum(), "EV %.3f" % ev(y, v), "| 0105 share of SSE %.3f" % (np.sum((y - v)[w] ** 2) / np.sum((y - v) ** 2)),
      "| EV without 0105 %.3f" % ev(y[~w], v[~w]), "| EV in head units (y/k) %.3f" % ev(y / k, v / k),
      "| 0105 y mean %.2f V mean %.2f" % (y[w].mean(), v[w].mean()))
