"""Problem file of a stored line, rebuilt from its episode headers: one line per problem (the embedded problem),
checked against problem_sha; all seeds of a problem must carry one sha. Order = the record file's order.
Usage: pf_from_headers.py RECORD.jsonl LINE_DIR OUT.jsonl"""
import glob, hashlib, json, os, sys
sys.path.insert(0, os.environ.get("HARN", "/storage/wxu/dopt/repo/harness"))
from dopt.episode import canonical_json
sha = lambda p: hashlib.sha256(canonical_json(p).encode()).hexdigest()[:16]
order = [json.loads(l)["problem_id"] for l in open(sys.argv[1]) if l.strip()]
P = {}
for f in glob.glob(os.path.join(sys.argv[2], "*__s*.jsonl")):
    h = json.loads(open(f).readline())
    assert sha(h["problem"]) == h["problem_sha"], f
    if h["problem_id"] in P: assert P[h["problem_id"]][0] == h["problem_sha"], ("two shas", f)
    else: P[h["problem_id"]] = (h["problem_sha"], h["problem"])
assert sorted(P) == sorted(order), (sorted(P), sorted(order))
with open(sys.argv[3], "w") as o:
    for p in order: o.write(json.dumps(P[p][1]) + "\n")
print("problem file from headers:", {p: P[p][0][:10] for p in order})
