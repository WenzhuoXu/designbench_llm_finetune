"""exr1 update-1 readout of the T2pub leaves and fin_t2cd runs from existing records only (rollouts_gpg/stepNNNNN,
t2cd_cache, t2cd_prewarm.json). Reads, writes nothing.
  start incumbent of a leaf = the incumbent before its first b1_learner decision (the tree root's); end = the footer's.
  G+ > 0 <=> end strictly better raw than start and min(raw_e, fin(e)) < min(raw_0, fin(0)) (t1tree.leaf_return, wbar > 0).
exr1b form: cache dir and the earliest episode mtime as arguments; a fin_t2cd value counts only when local_opt (a run at
the safety bound is not valued).
usage: python3 t2_leaf_readout_b.py RUN STEP PREWARM.json CACHE_SUBDIR MIN_EPOCH
"""
import glob
import json
import os
import sys
from collections import Counter

run, step, pw, csub, tmin = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], float(sys.argv[5])
cache = {}
for f in glob.glob(os.path.join(run, csub, "*", "*.json")):
    try:
        d = json.load(open(f))
    except Exception:
        continue
    cache[(d.get("problem_id"), d.get("design_key"))] = d


def W(des):
    return list(des["upper"][:4]) + list(des["lower"][1:4])


def nkey(node):
    return node.get("key") or node.get("design_key")


leaves, starts, ends = [], set(), set()
missing_key = 0
for f in sorted(glob.glob(os.path.join(run, "rollouts_gpg", "step%05d" % step, "*l[01].jsonl"))):
    if os.path.getmtime(f) < tmin:
        continue
    rs = [json.loads(l) for l in open(f)]
    h = rs[0]
    if h.get("family") != "T2pub":
        continue
    nodes, inc0, seen_learner = {}, None, False
    cur_inc = None
    for r in rs[1:]:
        if r["type"] == "supplied":
            n = r["node"]; nodes[n["id"]] = n
            cur_inc = 0 if cur_inc is None else cur_inc
        elif r["type"] == "decision":
            if not seen_learner and r.get("actor", {}).get("actor_id") == "b1_learner":
                seen_learner, inc0 = True, cur_inc
            n = r.get("node")
            if n:
                nodes[n["id"]] = n
            if r.get("incumbent") is not None:
                cur_inc = int(r["incumbent"])
    if not seen_learner:
        continue
    ft = rs[-1]
    ie = ft.get("incumbent")
    if inc0 is None or ie is None:
        leaves.append({"f": f, "skip": "no incumbent"}); continue
    n0, ne = nodes[int(inc0)], nodes[int(ie)]
    if nkey(n0) is None:
        missing_key += 1
    pid = h["problem_id"]
    r0 = n0["result"]["objective"]; re_ = ne["result"]["objective"]
    gain = int(ie) != int(inc0) and re_ is not None and r0 is not None and re_ < r0
    c0, ce = cache.get((pid, nkey(n0))), cache.get((pid, nkey(ne)))
    starts.add((pid, nkey(n0)))
    if gain:
        ends.add((pid, nkey(ne)))
    F0 = min(r0, c0["best_obj"]) if c0 and c0.get("local_opt") and c0.get("best_obj") is not None else None
    Fe = min(re_, ce["best_obj"]) if ce and ce.get("local_opt") and ce.get("best_obj") is not None else None
    nch = sum(1 for a, b in zip(W(n0["design"]), W(ne["design"])) if abs(a - b) > 1e-12)
    leaves.append({"pid": pid, "gain": gain, "F0": F0, "Fe": Fe, "gp": bool(gain and F0 is not None and Fe is not None and Fe < F0),
                   "nch": nch, "r0": r0, "re": re_, "acts": [str(nodes[i].get("action"))[:60] for i in sorted(nodes) if i > int(inc0)]})

print("T2pub leaves", len(leaves), "skipped", sum(1 for l in leaves if "skip" in l), "node key missing", missing_key)
L = [l for l in leaves if "skip" not in l]
print("raw gain", sum(l["gain"] for l in L), "valued (both fins cached)", sum(1 for l in L if l["gain"] and l["F0"] is not None and l["Fe"] is not None),
      "G+>0", sum(l["gp"] for l in L))
gp = [l for l in L if l["gp"]]
print("G+>0 by weights changed vs start incumbent:", dict(sorted(Counter(l["nch"] for l in gp).items())),
      "| one:", sum(1 for l in gp if l["nch"] == 1), "more than one:", sum(1 for l in gp if l["nch"] > 1))
gp1 = [l for l in gp if l["nch"] == 1]
if gp1:
    import statistics as st
    print("  one-weight G+>0: median (F0-Fe)/F0", round(st.median((l["F0"] - l["Fe"]) / l["F0"] for l in gp1), 4),
          "median raw gain", round(st.median((l["r0"] - l["re"]) / l["r0"] for l in gp1), 4))


def stop(d):
    return "full sweep, no improvement" if d.get("local_opt") else ("at bound" if int(d.get("calls", 0)) >= int(d.get("bound", 700)) else "other")


t_start = tmin
for name, keys in (("start incumbents", starts), ("leaf ends (raw gain)", ends)):
    ds = [cache[k] for k in keys if k in cache]
    new = [d for d in ds if float(d.get("time", 0)) >= t_start]
    print(name, "distinct", len(keys), "cached", len(ds), "of which run in this stage", len(new),
          "stops (all cached):", dict(Counter(stop(d) for d in ds)), "| run in this stage:", dict(Counter(stop(d) for d in new)))
allnew = [d for d in cache.values() if float(d.get("time", 0)) >= t_start]
print("all fin_t2cd runs in this stage", len(allnew), dict(Counter(stop(d) for d in allnew)))
unc = [d for d in cache.values() if d.get("local_opt")]
print("uncapped (full sweep) records in cache", len(unc), [(d["problem_id"], d["calls"], d.get("sweeps"), d.get("wall_s")) for d in unc][:20])
p = json.load(open(pw))
pp = [r for r in p.get("per_problem", []) if r.get("local_opt")]
print("prewarm uncapped", len(pp), [(r["problem_id"], r["calls"], r["sweeps"], r["wall_s"]) for r in pp])
