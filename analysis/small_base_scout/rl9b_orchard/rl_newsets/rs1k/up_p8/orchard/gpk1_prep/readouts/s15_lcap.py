"""s15_lcap.py ROLLOUT_STEP_DIR[,DIR] OUT.json [first]: q75 of merged_fcr1g17's own stored think lengths per cell (family x repair / improve).
Rule of cbd1_s4/lcap.json (fcr1 rollouts of update 18 = weights of update 17; own replies only; naturally closed only), split by
the phase of the reply's state (improve = the tree holds a raw-feasible design)."""
import collections
import glob
import json
import sys

A, tot = collections.defaultdict(list), collections.Counter()
FIRST = len(sys.argv) > 3            # sgo1 records: the learner wrote each session's first decision (quartiles_gpk1.py)
for f in sorted(x for d in sys.argv[1].split(",") for x in glob.glob(d + "/*.jsonl")):
    at, imp, fam = 0, False, None
    for l in open(f, encoding="utf-8"):
        r = json.loads(l)
        if r["type"] == "header":
            at, fam = int((r.get("branch") or {}).get("at_decision") or 0), r["problem_id"].split("_")[0]
        n = r.get("node") if r["type"] in ("supplied", "decision") else None
        if r["type"] == "decision" and r["t"] >= at and (r["t"] == at or not FIRST) and r.get("reply"):
            c = fam + "|" + ("improve" if imp else "repair")
            tot[c] += 1
            if r["reply"].get("think_end") == "closed":
                A[c].append(r["reply"]["think_tokens"])
                A[fam].append(r["reply"]["think_tokens"])
        if n and n["result"].get("feasible") and n["result"].get("objective") is not None:
            imp = True


def q(v, p):
    v = sorted(v)
    i = p * (len(v) - 1)
    a = int(i)
    return v[a] + (v[min(a + 1, len(v) - 1)] - v[a]) * (i - a)


out = {c: {"replies": tot.get(c), "closed": len(v), "q25": q(v, .25), "q50": q(v, .5), "q75": q(v, .75), "cap": min(6400, q(v, .75))}
       for c, v in sorted(A.items())}
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(json.dumps(out, indent=0))
