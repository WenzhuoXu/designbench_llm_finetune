import json, glob, collections, sys
d = sys.argv[1]
st = collections.defaultdict(collections.Counter)
for f in sorted(glob.glob(d + "/gen_*.jsonl")):
    for l in open(f):
        g = json.loads(l)
        S = st[g["cell"]]
        if g.get("skip"):
            S["skip"] += 1
            continue
        S["states"] += 1
        S["zu_closed"] += bool(g.get("zu_closed"))
        for c in g["cands"]:
            S["cand"] += 1
            for w in c["fail"]:
                S["f_" + w] += 1
            if not c["fail"]:
                S["pass_text"] += 1
                S["lift>0"] += (c.get("act") is not None and g.get("act") is not None and c["act"] > g["act"])
for c, S in sorted(st.items()):
    print(c, dict(S))
