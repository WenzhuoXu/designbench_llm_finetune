"""imp1d: order file of the pool-start local searches (L(d0) and start incumbents of pool_imp1c's T1pub improve starts,
imp1_prep/seed_in_a.jsonl rows) not yet in the run cache, the pool seed or the precompute cache; most-used first.
  python3 pre_order.py OUT.jsonl SEED_IN CACHE_DIR [CACHE_DIR ...]"""
import glob, json, os, sys
out, seed_in, caches = sys.argv[1], sys.argv[2], sys.argv[3:]
rows = [json.loads(l) for l in open(seed_in) if l.strip()]
done = set()
for c in caches:
    for p in glob.glob(os.path.join(c, "*", "*.json")):
        try:
            o = json.load(open(p))
        except ValueError:
            continue
        done.add((o["crn_key"], round(float(o["start_obj"]), 6)))
left = [r for r in rows if (r["crn_key"], round(float(r["obj"]), 6)) not in done]
left.sort(key=lambda r: (-int(r["n_starts"]), not r["is_d0"], r["id"]))
with open(out + ".tmp", "w", encoding="utf-8", newline="\n") as f:
    for r in left:
        f.write(json.dumps(r) + "\n")
os.replace(out + ".tmp", out)
print(f"{len(left)} rows of {len(rows)} ({sum(r['is_d0'] for r in left)} d0)")
