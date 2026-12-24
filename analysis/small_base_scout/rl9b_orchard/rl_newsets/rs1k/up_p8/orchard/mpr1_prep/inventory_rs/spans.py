"""spans.py: counted calls of every chain window of the capped pool (the calls_of rule of readout_u1/vis.py) -> spans.json."""
import collections, hashlib, json, os, statistics as st, sys
R9 = "/project/community/wxu2/dopt_b1_9b"
B = R9 + "/mpr1_build"
Ct = collections.Counter
E = 1e-9
pool = [json.loads(l) for l in open(R9 + "/pool_mpr1/pool.jsonl")]
byid = {e["prefix_id"]: e for e in pool}
G2 = {g["gid"]: (e, g) for e in pool for g in e["chain"]}
# calls of the window of every verbatim chain: decisions upto0..upto1 of its log, charged calls
cand = {}
for d in ("enum", "enum2"):
    p = f"{B}/{d}/cands.jsonl"
    if os.path.exists(p):
        for l in open(p):
            c = json.loads(l)
            cand["mpr:" + hashlib.md5((c["state"] + "|" + "|".join(c["turns"])).encode()).hexdigest()[:20]] = c
charged = {}
def calls_of(log, a, b):
    if log not in charged:
        v = {}
        for l in open(log):
            r = json.loads(l)
            if r.get("type") == "decision":
                v[r["t"]] = int(r["outcome"].get("charged") or 0)
        charged[log] = v
    return sum(charged[log].get(t, 0) for t in range(a, b))
span = {}
for gid, (e, g) in G2.items():
    if g["writer"] == "27b_redraw":
        span[gid] = 1
    elif gid in cand:
        c = cand[gid]
        span[gid] = calls_of(c["log"], c["upto0"], c["upto1"])
    else:
        span[gid] = None
print("chains", len(G2), "span missing", sum(v is None for v in span.values()))
json.dump({g: v for g, v in span.items() if v is not None}, open(B + "/inv_rs/spans.json", "w"))
