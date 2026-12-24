"""trainer_gaps_merge.py TAG BASE_DIR ADAPTER_DIR OUT.json [MERGED_DIR] (torch CPU): how much of a LoRA adapter the bf16 merge carries.
Per adapter target W (bf16 of BASE_DIR), dW = alpha/r * B @ A in fp32, m = bf16(fp32(W) + dW) (merge_sft_adapter.py; the rollout sync of
veRL transformer_impl.py:1090 is the same operation), d = m - W. MERGED_DIR: the stored merged tensors, compared with m."""
import json
import re
import sys
from collections import defaultdict

import torch
from safetensors import safe_open

tag, base, ad, out = sys.argv[1:5]
merged = sys.argv[5] if len(sys.argv) > 5 else None
cfg = json.load(open(ad + "/adapter_config.json"))
scale = float(cfg["lora_alpha"]) / int(cfg["r"])
wm = json.load(open(base + "/model.safetensors.index.json"))["weight_map"]
fa = safe_open(ad + "/adapter_model.safetensors", framework="pt")
mods = sorted({re.fullmatch(r"base_model\.model\.(.+)\.lora_[AB]\.weight", k).group(1) for k in fa.keys()})
fb, fm = {}, {}
S = defaultdict(lambda: defaultdict(float))
H = defaultdict(lambda: torch.zeros(64, dtype=torch.float64))                 # entries by the binary exponent of the grid step
for i, mod in enumerate(mods):
    k = mod + ".weight"
    sh = wm[k]
    if sh not in fb:
        fb[sh] = safe_open(f"{base}/{sh}", framework="pt")
    wb = fb[sh].get_tensor(k)
    assert wb.dtype == torch.bfloat16
    W = wb.float()
    A = fa.get_tensor(f"base_model.model.{mod}.lora_A.weight").float()
    B = fa.get_tensor(f"base_model.model.{mod}.lora_B.weight").float()
    dW = (B @ A) * scale
    m = (W + dW).to(torch.bfloat16)
    d = m.float() - W
    e = torch.frexp(W)[1] - 8                                                # grid step of W = 2^e (8 significant bits)
    e = torch.where(W == 0, torch.full_like(e, -63), e).clamp(-63, 0)
    step = torch.ldexp(torch.ones_like(W), e)
    kind = re.sub(r".*layers\.\d+\.", "", mod)
    r = {"n": W.numel(), "dw2": float((dW.double() ** 2).sum()), "d2": float((d.double() ** 2).sum()), "x": float((d.double() * dW.double()).sum()),
         "chg": int((m != wb).sum()), "w2": float((W.double() ** 2).sum()), "st2": float((step.double() ** 2).sum()),
         "over": int((dW.abs() > step / 2).sum()), "mods": 1, "B2": float((B.double() ** 2).sum()), "nB": B.numel()}
    if merged:
        if sh not in fm:
            fm[sh] = safe_open(f"{merged}/{sh}", framework="pt")
        r["diff_stored"] = int((fm[sh].get_tensor(k) != m).sum())
    h = torch.bincount((-e).flatten(), minlength=64).double()
    for g in (kind, "all"):
        for a, b in r.items():
            S[g][a] += b
        H[g] += h
    if i % 40 == 0:
        print(tag, i, len(mods), flush=True)
R = {}
for g, s in S.items():
    c = H[g].cumsum(0) / H[g].sum()                                          # index = -log2(step): small index = large step
    med = 2.0 ** -int((c >= 0.5).nonzero()[0])
    n = s["n"]
    R[g] = {"modules": int(s["mods"]), "entries": int(n), "rms_W": (s["w2"] / n) ** .5, "rms_dW": (s["dw2"] / n) ** .5, "rms_B": (s["B2"] / s["nB"]) ** .5,
            "rms_step": (s["st2"] / n) ** .5, "median_step": med, "dW_over_rms_step": (s["dw2"] / s["st2"]) ** .5, "dW_over_median_step": (s["dw2"] / n) ** .5 / med,
            "share_changed": s["chg"] / n, "share_dW_over_half_step": s["over"] / n, "norm2_ratio": s["d2"] / s["dw2"],
            "cos": s["x"] / (s["d2"] * s["dw2"]) ** .5 if s["d2"] else None, "carried_along_dW": s["x"] / s["dw2"],
            "entries_unlike_stored_merge": int(s["diff_stored"]) if merged else None}
json.dump({"tag": tag, "base": base, "adapter": ad, "merged": merged, "scale": scale, "kinds": R}, open(out, "w"), indent=1)
a = R["all"]
print(tag, "ALL", {k: (round(v, 9) if isinstance(v, float) else v) for k, v in a.items()}, flush=True)
