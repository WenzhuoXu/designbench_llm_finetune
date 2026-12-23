"""guided_table.py RUN POOL S1 S2: per cell, summed over updates S1..S2 of gpk_records.jsonl (last record per step), the
guided rows executed (valued guided traces), admitted, G_g = the best unguided G+ of the visit (tied; of which both 0),
G_g below it, G_g above it but not admitted (unclean / D != 0); and over the same visits, the 27B's stored R_T (pool entry:
the best clean 27B branch with D = 0, beam_collect oracle on the same window H) above / equal to / below that best G+."""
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
for s in range(s1, s2 + 1):
    if s not in recs:
        print(json.dumps({"missing_step": s}))
        continue
    for o in recs[s]["guided"]:
        t = tab[o["cell"]]
        t["executed"] += 1
        gg, mo = float(o.get("G_g") or 0.0), float(o.get("max_on") or 0.0)
        if o.get("admit"):
            t["admitted"] += 1
        elif abs(gg - mo) <= E:
            t["tied"] += 1
            t["tied_both_0"] += int(abs(mo) <= E)
        elif gg < mo:
            t["below"] += 1
        else:
            t["above_not_admitted"] += 1
        rt = RT.get(o.get("prefix_id"))
        if rt is None:
            t["R_T_missing"] += 1
        elif float(rt) > mo + E:
            t["R_T_above"] += 1
        elif float(rt) < mo - E:
            t["R_T_below"] += 1
        else:
            t["R_T_equal"] += 1
print(json.dumps({"steps": [s1, s2], "cells": {c: dict(v) for c, v in sorted(tab.items())}}, indent=1))
