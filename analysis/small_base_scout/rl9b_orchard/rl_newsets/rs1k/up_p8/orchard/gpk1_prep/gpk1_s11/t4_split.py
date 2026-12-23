"""t4_split.py RUN_DIR [TOTAL]: the T4 bridge slots of an update, improve / repair (STAGE14_T4I_GEMINI.md, coordinator's gate,
amendment 4): proportional to the share of the cell's bridge visits, over all updates in the run's gpk_records.jsonl, whose stored
27B return R_T is above the best unguided raw return R (sgo_val.R) of the visit. Printed as "improve,repair"; the counts go to
stderr. Read at every job start by run_98z_gpk1.sh."""
import json
import sys
from collections import defaultdict

run, total = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20
last = {}
for line in open(run + "/gpk_records.jsonl", encoding="utf-8"):
    r = json.loads(line)
    last[int(r["step"])] = r
n = defaultdict(lambda: [0, 0])
for r in last.values():
    v = defaultdict(lambda: [None, None, []])
    for t in r["trajectories"]:
        if t.get("half") != "bridge" or t.get("guided") is not None or not str(t.get("cell")).startswith("T4|") or t.get("R_T") is None:
            continue
        s = t.get("sgo_val") or {}
        x = v[t["uid"]]
        x[0], x[1] = t["cell"], float(t["R_T"])
        if s.get("R") is not None and not s.get("error"):
            x[2].append(float(s["R"]))
    for c, rt, raw in v.values():
        if raw:
            n[c][1] += 1
            n[c][0] += int(rt > max(raw) + 1e-9)
a, b = (n[c][0] / n[c][1] if n[c][1] else 0.0 for c in ("T4|improve", "T4|repair"))
k = round(total * a / (a + b)) if a + b > 0 else 18
print(f"{k},{total - k}")
print(json.dumps({"updates": len(last), "visits_27B_above_best_unguided": {c: v for c, v in n.items()}, "improve": k, "repair": total - k}), file=sys.stderr)
