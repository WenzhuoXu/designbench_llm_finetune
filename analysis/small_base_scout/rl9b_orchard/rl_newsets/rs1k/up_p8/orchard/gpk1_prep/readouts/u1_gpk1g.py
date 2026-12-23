"""u1_gpk1g.py RUN [STEP]: the gpk1g update report from gpk_records.jsonl / progress.jsonl of one step.
Per cell: max / median / min of G and D over the valued unguided trajectories (pkb1 utilities; groups with a value error
left out), scale (S_prev, S_used, S_after, div, S_ref) and clipped share (unguided, guided), mean |A| over the contrast rows
(unguided rows with A != 0), over all trained rows (contrast rows + trained guided rows, A_g) and over all rows of the batch
(every trajectory row and anchor row, A = 0 where not trained; pkb1's dopt/adv_abs_mean definition), progress value,
think-budget rate, guided rows executed / admitted / trained."""
import json
import os
import sys
from collections import defaultdict

import numpy as np

run = sys.argv[1]
step = int(sys.argv[2]) if len(sys.argv) > 2 else 1
rec = next((r for r in (json.loads(l) for l in open(os.path.join(run, "gpk_records.jsonl"))) if r["step"] == step), None)
if rec is None:
    sys.exit(3)
q = lambda v: None if not v else {"max": float(np.max(v)), "median": float(np.median(v)), "min": float(np.min(v)), "n": len(v)}
G, D = defaultdict(list), defaultdict(list)
left = defaultdict(int)
for t in rec["trajectories"]:
    if t.get("guided") is not None:
        continue
    if t.get("u_left_out"):
        left[t["cell"]] += 1
        continue
    sv = t.get("sgo_val") or {}
    if not isinstance(sv, dict) or sv.get("G_U") is None or sv.get("error"):
        continue
    G[t["cell"]].append(float(t["G"]))
    D[t["cell"]].append(float(t["D"]))
A_con, A_tr = defaultdict(list), defaultdict(list)
for t in rec["trajectories"]:
    a = t.get("A")
    if t.get("guided") is None and a is not None and abs(a) > 1e-12:
        A_con[t["cell"]].append(abs(a))
        A_tr[t["cell"]].append(abs(a))
gd = defaultdict(lambda: {"executed": 0, "admitted": 0, "trained": 0, "clipped": 0, "ref_skip": 0})
for o in rec["guided"]:
    x = gd[o["cell"]]
    x["executed"] += 1
    x["admitted"] += bool(o["admit"])
    x["clipped"] += bool(o.get("A_g_clipped"))
    x["ref_skip"] += bool(o.get("skip"))
    if o.get("r_mean") is not None:
        x["trained"] += 1
        A_tr[o["cell"]].append(abs(o["A_g"]))
n_rows = len(rec["trajectories"]) + int(rec.get("anchor_rows") or 0)
pool = lambda d: [v for vs in d.values() for v in vs]
sc = rec["scale"]
cells = sorted(set(G) | set(D) | set(A_con) | set(gd) | set(sc.get("clip", {})))
out = {"step": step, "time": rec["time"], "S_ref": sc.get("ref"), "u_error_groups": rec.get("u_error_groups"),
       "rows": {"contrast": len(pool(A_con)), "trained": len(pool(A_tr)), "all": n_rows,
                "rows_on": rec["rows_on"], "rows_off": rec["rows_off"], "anchor": rec.get("anchor_rows")},
       "A_abs_mean": {"contrast": float(np.mean(pool(A_con))) if pool(A_con) else None,
                      "trained": float(np.mean(pool(A_tr))) if pool(A_tr) else None,
                      "all_rows": float(sum(pool(A_tr)) / n_rows) if n_rows else None},
       "cells": {}}
for c in cells:
    cl = sc.get("clip", {}).get(c, {})
    out["cells"][c] = {"G": q(G[c]), "D": q(D[c]), "left_out_traj": left.get(c, 0),
                       "S_prev": (sc.get("S_prev") or {}).get(c), "S_used": (sc.get("S_used") or {}).get(c),
                       "S_after": (sc.get("S_after") or {}).get(c), "div": (sc.get("div") or {}).get(c),
                       "range": (sc.get("ranges") or {}).get(c), "seeded": c in (sc.get("seeded") or []),
                       "clip_on": [cl.get("on_clip"), cl.get("on"), cl.get("on_share")],
                       "clip_off": [cl.get("off_clip"), cl.get("off"), cl.get("off_share")],
                       "A_abs_contrast": float(np.mean(A_con[c])) if A_con[c] else None,
                       "A_abs_trained": float(np.mean(A_tr[c])) if A_tr[c] else None,
                       "guided": dict(gd[c]) if c in gd else None}
p = next((r for r in (json.loads(l) for l in open(os.path.join(run, "progress.jsonl"))) if r.get("step") == step), None) or {}
out["progress"] = {"value": p.get("progress"), "by_cell": p.get("by_cell"), "strata": p.get("strata"),
                   "fixed_trajectories": p.get("fixed_trajectories")}
out["think_budget"] = {"pooled": p.get("think_budget"), "n": p.get("think_budget_n"), "by_cell": p.get("think_budget_by_cell")}
print(json.dumps(out, indent=1))
