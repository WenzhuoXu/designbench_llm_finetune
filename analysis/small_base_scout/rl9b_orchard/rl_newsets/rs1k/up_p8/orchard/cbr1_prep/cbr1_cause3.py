"""CBR1_CAUSE part 3: think-budget share per update by cell x start origin (fixed pool / archive), from OUT/B_sessions.jsonl.
usage: python cbr1_cause3.py OUT"""
import json
import sys
from collections import defaultdict

OUT = sys.argv[1]
t = defaultdict(lambda: [0, 0, 0.0])
for l in open(OUT + "/B_sessions.jsonl"):
    r = json.loads(l)
    o = "fixed" if r["origin"] == "fixed" else "archive"
    for x in r["turns"]:
        for k in ((r["step"], r["cell"], o), (r["step"], r["cell"], "all"), (r["step"], "ALL", o)):
            v = t[k]
            v[0] += 1
            v[1] += int(x["think_end"] == "budget")
            v[2] += float(x["think_tokens"] or 0)
res = {f"{s}|{c}|{o}": {"rows": v[0], "budget_share": v[1] / max(1, v[0]), "think_mean": v[2] / max(1, v[0])}
       for (s, c, o), v in sorted(t.items())}
json.dump(res, open(OUT + "/H_think_by_origin.json", "w"), indent=1)
print("done", len(res))
