import glob, json, sys
d = sys.argv[1]
seen = set()
for fp in sorted(glob.glob(d + "/*.jsonl")):
    with open(fp) as f:
        h = json.loads(f.readline())
    fam = str(h.get("family"))[:2]
    if fam in seen or fam not in ("T3", "T4"):
        continue
    seen.add(fam)
    recs = [json.loads(l) for l in open(fp) if l.strip()]
    p = h["problem"]
    print("==", fam, fp)
    print("header keys", sorted(h))
    print("problem keys", sorted(p))
    print("objective", json.dumps(p.get("objective"))[:300])
    print("constraints", json.dumps(p.get("constraints"))[:600])
    print("witness keys", [k for k in p if "witness" in k])
    print("actor", json.dumps(h.get("actor"))[:300], "branch", json.dumps(h.get("branch"))[:300])
    types = {}
    for r in recs:
        types[r.get("type")] = types.get(r.get("type"), 0) + 1
    print("types", types)
    dec = [r for r in recs if r.get("type") == "decision"]
    if dec:
        x = dec[-1]
        print("decision keys", sorted(x))
        print("outcome", json.dumps(x.get("outcome"))[:400])
        nd = x.get("node") or {}
        print("node keys", sorted(nd) if isinstance(nd, dict) else type(nd))
        print("node", json.dumps(nd)[:700])
    sup = [r for r in recs if r.get("type") == "supplied"]
    if sup:
        print("supplied keys", sorted(sup[0]), json.dumps(sup[0])[:300])
    if len(seen) == 2:
        break
