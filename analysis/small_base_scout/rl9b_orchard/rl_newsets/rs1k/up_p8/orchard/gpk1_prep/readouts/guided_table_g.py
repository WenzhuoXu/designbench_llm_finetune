"""guided_table_g.py RUN POOL S1 S2: guided_table.py for gpk1g. The admission columns compare G_g with the best unguided G+ of the
visit in the trained units (G_U), as the trainer did. The 27B's stored R_T is a raw oracle return, so it is compared with the
best raw R (sgo_val.R) of the visit's unguided sessions."""
import json
import sys
from collections import defaultdict

run, pool, s1, s2 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
recs = {}
for l in open(run + "/gpk_records.jsonl"):
    r = json.loads(l)
    recs[int(r["step"])] = r
RT = {}
for l in open(pool):
    e = json.loads(l)
    RT[e["prefix_id"]] = e.get("R_T")
E = 1e-9
tab = defaultdict(lambda: defaultdict(int))
per = {}
for s in range(s1, s2 + 1):
    if s not in recs:
        print(json.dumps({"missing_step": s}))
        continue
    raw = defaultdict(list)
    for t in recs[s]["trajectories"]:
        v = t.get("sgo_val") or {}
        if t.get("guided") is None and t.get("half") == "bridge" and v.get("R") is not None and not v.get("error"):
            raw[t["prefix_id"]].append(float(v["R"]))
    n = [0, 0]
    for o in recs[s]["guided"]:
        t = tab[o["cell"]]
        t["executed"] += 1
        n[0] += 1
        gg, mo = float(o.get("G_g") or 0.0), float(o.get("max_on") or 0.0)
        if o.get("admit"):
            t["admitted"] += 1
            t["admitted_clipped"] += int(bool(o.get("A_g_clipped")))
            n[1] += 1
        elif abs(gg - mo) <= E:
            t["tied"] += 1
            t["tied_both_0"] += int(abs(mo) <= E)
        elif gg < mo:
            t["below"] += 1
        else:
            t["above_not_admitted"] += 1
        rt, rv = RT.get(o.get("prefix_id")), raw.get(o.get("prefix_id"))
        if rt is None or not rv:
            t["R_T_missing"] += 1
        else:
            d = float(rt) - max(rv)
            t["R_T_above" if d > E else "R_T_below" if d < -E else "R_T_equal"] += 1
    per[s] = n + [round(float(recs[s]["coef_share"].get("pg_off", 0.0)), 4)]
print(json.dumps({"steps": [s1, s2], "executed_admitted_pgshare_by_step": per, "cells": {c: dict(v) for c, v in sorted(tab.items())}}))
