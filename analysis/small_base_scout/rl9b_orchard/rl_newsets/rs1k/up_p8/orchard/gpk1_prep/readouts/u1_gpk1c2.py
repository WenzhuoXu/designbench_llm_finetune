"""u1_gpk1c2.py RUN [STEP]: guided rows per cell (executed = valued guided traces, admitted, trained) and the importance ratio
(mean, share r > 1.2; token-weighted over each cell's trained rows), pooled think-budget rate, from gpk_records / progress."""
import json
import os
import sys
from collections import defaultdict

run = sys.argv[1]
step = int(sys.argv[2]) if len(sys.argv) > 2 else 1
rec = next((json.loads(l) for l in open(os.path.join(run, "gpk_records.jsonl")) if json.loads(l)["step"] == step), None)
if rec is None:
    sys.exit(3)
c = defaultdict(lambda: {"executed": 0, "admitted": 0, "trained": 0, "tok": 0, "r_sum": 0.0, "clip_sum": 0.0, "skip": 0})
for o in rec["guided"]:
    x = c[o["cell"]]
    x["executed"] += 1
    x["admitted"] += bool(o["admit"])
    if o.get("skip"):
        x["skip"] += 1
    if o.get("r_mean") is not None:
        n = int(o.get("mfc") or 0)
        x["trained"] += 1
        x["tok"] += n
        x["r_sum"] += o["r_mean"] * n
        x["clip_sum"] += o["r_clip_share"] * n
out = {"step": step, "time": rec["time"], "rows_on": rec["rows_on"], "rows_off": rec["rows_off"], "r_t_all": rec.get("r_t"),
       "admission_reasons": rec.get("guided_admission"), "cells": {}}
for k, x in sorted(c.items()):
    out["cells"][k] = {"executed": x["executed"], "admitted": x["admitted"], "trained": x["trained"], "ref_skip": x["skip"],
                       "r_mean": (x["r_sum"] / x["tok"]) if x["tok"] else None,
                       "r_clip_share": (x["clip_sum"] / x["tok"]) if x["tok"] else None, "tokens": x["tok"]}
p = next((json.loads(l) for l in open(os.path.join(run, "progress.jsonl")) if json.loads(l).get("step") == step), None) or {}
out["think_budget"] = {"pooled": p.get("think_budget"), "n": p.get("think_budget_n"), "by_cell": p.get("think_budget_by_cell")}
out["progress_fixed"] = p.get("progress")
print(json.dumps(out, indent=1))
