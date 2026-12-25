"""Read-only counts over the W1 T1 records: topologies, groups, goal form, and group matches."""
import collections
import gzip
import json
import sys

R = "/trace/scratch/biosimmlab/wxu2/dopt/data/records/T1.jsonl.gz"
C = collections.Counter
slic = {}
lb = {}
ag = collections.defaultdict(C)
g2src = collections.defaultdict(set)
goal = C()
goalset = C()
ex = {}
split = C()
for line in gzip.open(R, "rt"):
    r = json.loads(line)
    s = r["source"]["name"]
    g = r["group_id"]
    m = r.get("meta") or {}
    top = m.get("topology") or r["design0"].get("topology") or r["source"].get("base_circuit_id")
    g2src[g].add((s, str(top)[:60]))
    split[(s, r["split"])] += 1
    if s == "slic":
        t = slic.setdefault(top, {"standard": 0, "hard": 0, "groups": set(), "node": C(), "dev": None, "free": C(),
                                  "met": C(), "kind": C()})
        t[r["source"].get("cohort")] = t.get(r["source"].get("cohort"), 0) + 1
        t["groups"].add(g)
        t["node"][m.get("tech_node")] += 1
        t["dev"] = m.get("devices") or t["dev"]
        t["kind"][str(m.get("circuit_kind"))] += 1
        t["free"][sum(len(v) for v in (r["design0"].get("tunable") or {}).values())] += 1
        cs = tuple((c["name"], c["op"]) for c in r["constraints"])
        goalset[(cs, json.dumps(r.get("objective"))[:200])] += 1
        if "slic" not in ex:
            ex["slic"] = r
    elif s == "loadbench":
        t = lb.setdefault(top, {"n": 0, "g": g, "split": r["split"], "zip": m["stages_zip"], "dev": m.get("devices")})
        t["n"] += 1
        if "lb" not in ex and r["split"] == "train":
            ex["lb"] = r
    elif s == "analoggym":
        ag[(str(top), g, r["split"])][r["group_id"]] += 1

print("SPLITS", dict((" ".join(k), v) for k, v in split.items()))
print("SLIC topologies", len(slic), "groups", len({g for t in slic.values() for g in t["groups"]}))
for k in sorted(slic):
    t = slic[k]
    print(" ", k, "std", t["standard"], "hard", t["hard"], "groups", len(t["groups"]), "node", dict(t["node"]),
          "kind", dict(t["kind"]), "dev", t["dev"], "free", dict(t["free"]))
print("GOAL FORMS", len(goalset))
for k, v in goalset.most_common(12):
    print(" ", v, k)
print("ANALOGGYM")
for k in sorted(ag):
    print(" ", k)
print("LB groups", len({t["g"] for t in lb.values()}), "topologies", len(lb))
bg = collections.defaultdict(list)
for k, t in lb.items():
    bg[t["g"]].append(k)
print("LB groups with >1 topology", {g: v for g, v in bg.items() if len(v) > 1})
print("LB split", C((t["zip"], t["split"]) for t in lb.values()))
span = {g: sorted(v) for g, v in g2src.items() if len({s for s, _ in v}) > 1}
print("GROUPS SPANNING SOURCES", len(span), list(span.items())[:10])
for k, r in ex.items():
    r = dict(r)
    b = r.pop("brief_text", "")
    print("==== EXAMPLE", k)
    print(json.dumps(r)[:3500])
    print("---- brief")
    print(b[:4500])
