"""FCR1_CAUSE T1pub verb mix: training windows per step and held-out episodes per arm. usage: python3 fcr1_cause_t1.py OUT"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

W = "/project/community/wxu2/dopt_b1_9b"
RUN = W + "/fcr1"
OUT = sys.argv[1]


def verb(t):
    return re.split(r"[\(\[]", t or "")[0].strip()


S = [json.loads(l) for l in open(OUT + "/B_sessions.jsonl")]
per = defaultdict(lambda: defaultdict(int))
cross = defaultdict(lambda: [0, 0])
bundle_size = defaultdict(list)
for r in S:
    if r["cell"] != "T1pub|repair":
        continue
    p = f"{RUN}/rollouts_gpg/step{r['step']:05d}/{r['uid']}__s{r['sess']}.jsonl"
    if not os.path.exists(p):
        continue
    L = [json.loads(l) for l in open(p)]
    dec = [x for x in L if x.get("type") == "decision"]
    k = int(r["n_dec"] or 0)
    win = dec[-k:] if k else []
    for x in win:
        o = x.get("outcome") if isinstance(x.get("outcome"), dict) else {}
        v = verb(o.get("action_text"))
        per[r["step"]][v or "none"] += 1
        a = o.get("action")
        if isinstance(a, dict) and "bundle" in a:
            bundle_size[r["step"]].append(len(a["bundle"]))
    cross[r["step"]][0] += 1
    cross[r["step"]][1] += int(float(r["Gp"] or 0) > 1e-9)
out = {"train": {}}
for s in sorted(per):
    n = sum(per[s].values())
    out["train"][s] = {"n": n, "share": {v: round(c / n, 3) for v, c in sorted(per[s].items())},
                       "bundle_mean_size": round(sum(bundle_size[s]) / max(1, len(bundle_size[s])), 2),
                       "cross_share": round(cross[s][1] / max(1, cross[s][0]), 3), "windows": cross[s][0]}
D = json.load(open(OUT + "/D_t1pub_heldout.json"))
for arm in ("fcr1", "pkb1g18"):
    c = defaultdict(int)
    for k, d in D.items():
        if k.startswith(arm + "|"):
            for v, n in d["verbs"].items():
                c[v] += n
    n = sum(c.values())
    out[arm] = {v: round(x / n, 3) for v, x in sorted(c.items())}
    out[arm]["n"] = n
json.dump(out, open(OUT + "/D_t1pub_verbs.json", "w"), indent=1)
print(json.dumps(out))
