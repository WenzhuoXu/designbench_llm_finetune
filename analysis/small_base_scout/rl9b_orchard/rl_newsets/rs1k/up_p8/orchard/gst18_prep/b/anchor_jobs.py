"""anchor_jobs.py OUT: the distinct designs (circuit, key) the T1pub improve anchor rows of pool_pkb1 need: every evaluated design of each used prefix."""
import json
import os
import sys

R9 = "/project/community/wxu2/dopt_b1_9b"
up, rows = {}, 0
for l in open(R9 + "/pool_pkb1/pool.jsonl"):
    e = json.loads(l)
    if e.get("family_id") == "T1pub" and e.get("phase") == "improve" and e.get("source") != "learner":
        rows += 1
        up[e["log"]] = max(up.get(e["log"], 0), int(e["upto"]))
J, nodes, sup = {}, 0, 0
for log in sorted(up):
    L = [json.loads(l) for l in open(R9 + "/pool_pkb1/" + log)]
    c = L[0]["problem_id"][6:]
    dec = [r for r in L if r["type"] == "decision"][:up[log]]
    assert len(dec) == up[log], log
    for r in [x for x in L if x["type"] == "supplied"] + dec:
        n = r.get("node")
        if not n:
            continue
        if r["type"] == "supplied":
            sup += 1
            continue
        nodes += 1
        J.setdefault((c, n["key"]), {"id": "anchor|%s|%s" % (c, n["key"]), "c": c, "params": n["design"]["params"]})
os.makedirs(sys.argv[1], exist_ok=True)
with open(sys.argv[1] + "/anchor_jobs.jsonl.tmp", "w") as f:
    for v in J.values():
        f.write(json.dumps(v) + "\n")
os.replace(sys.argv[1] + "/anchor_jobs.jsonl.tmp", sys.argv[1] + "/anchor_jobs.jsonl")
print("rows", rows, "episodes", len(up), "evaluated designs in the prefixes", nodes, "distinct", len(J), "supplied", sup)
