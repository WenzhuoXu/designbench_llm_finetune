"""mfr1 (path stage 11, 12-21; STAGE11_GEMINI.md 3.2 item 1): the stored T2pub starts of the T2pub|anchor draws.
The spec's "pool_t2pub" (stage 8's fixed T2pub training prefixes) is the T2pub part of $R9/pool_exr1/pool.jsonl: every
non-learner T2pub entry (50 training airfoils, calls 0..39), log paths made absolute. pool_exr1 is read, never changed.
Writes <out>/pool.jsonl and <out>/report.json. Usage: python make_anchor_pool.py POOL_EXR1_JSONL HELDOUT_T2PUB_JSONL OUT_DIR"""
import json
import os
import sys
from collections import Counter

src, held, out = sys.argv[1], sys.argv[2], sys.argv[3]
root = os.path.dirname(os.path.abspath(src))
hold = {json.loads(l)["problem_id"] for l in open(held, encoding="utf-8") if l.strip()}
os.makedirs(out, exist_ok=True)
n, pids, bins, src_c = 0, Counter(), Counter(), Counter()
with open(os.path.join(out, "pool.jsonl.tmp"), "w", encoding="utf-8", newline="\n") as fo:
    for line in open(src, encoding="utf-8"):
        if not line.strip():
            continue
        e = json.loads(line)
        if e.get("family_id") != "T2pub" or e.get("source") == "learner":
            continue
        assert e["problem_id"] not in hold, f"held-out problem {e['problem_id']} in the pool"
        if not os.path.isabs(e["log"]):
            e["log"] = os.path.join(root, e["log"])
        assert os.path.exists(e["log"]), e["log"]
        fo.write(json.dumps(e) + "\n")
        n += 1
        pids[e["problem_id"]] += 1
        bins[int(e["calls"]) // 10] += 1
        src_c[e.get("source")] += 1
os.replace(os.path.join(out, "pool.jsonl.tmp"), os.path.join(out, "pool.jsonl"))
rep = {"entries": n, "problems": len(pids), "per_problem_min_max": [min(pids.values()), max(pids.values())],
       "call_bins": {f"c{k}": v for k, v in sorted(bins.items())}, "sources": dict(src_c), "from": src,
       "heldout_checked": held, "heldout_problems": len(hold)}
json.dump(rep, open(os.path.join(out, "report.json"), "w"), indent=1)
print(json.dumps(rep))
