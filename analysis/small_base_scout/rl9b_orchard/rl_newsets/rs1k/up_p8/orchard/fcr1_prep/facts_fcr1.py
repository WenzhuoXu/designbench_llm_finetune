"""fcr1: checks the facts STAGE9_GEMINI.md cites against Orchard records (read only)."""
import collections, glob, json, os, statistics
R9 = "/project/community/wxu2/dopt_b1_9b"
pool = f"{R9}/pool_pkb1/pool.jsonl"
c = collections.Counter(); probs = collections.defaultdict(set)
for l in open(pool):
    e = json.loads(l)
    k = f"{e['family_id']}|{e['phase']}" + (f"#{e['cls']}" if e.get("cls") else "")
    c[k] += 1; probs[f"{e['family_id']}|{e['phase']}"].add(e["problem_id"])
print("pool_pkb1", sum(c.values()), dict(sorted(c.items())))
print("problems", {k: len(v) for k, v in sorted(probs.items())})
for q in ("q_table_exr1.json", "q_table_txr1.json"):
    p = f"{R9}/impl_exr1b/configs/{q}"
    t = json.load(open(p))
    print(q, {k: (sorted(v)[:20] if isinstance(v, dict) else v) for k, v in t.items() if k in ("ordinary", "better")})
    print(q, "other keys", [k for k in t if k not in ("ordinary", "better")])
t1rep = sorted(probs.get("T1pub|repair", []))
print("T1pub|repair pids", t1rep)
s = json.load(open(f"{R9}/exr1/adv_scale.json"))["S"]
print("exr1 adv_scale S", s, "ref", statistics.median([v for v in s.values() if v > 0]))
for d in ("exr1/fin_cache_t3", "pkb1/fin_cache_t3", "fin_cache_t3"):
    p = f"{R9}/{d}"
    if os.path.isdir(p):
        fs = glob.glob(p + "/*/*.json")
        print(d, len(fs), "files", len(os.listdir(p)), "problems")
        stops = collections.Counter()
        for f in fs[:3000]:
            o = json.load(open(f))
            stops[(str(o.get("stop")), o.get("objective") is None)] += 1
        print("  stop / objective None", stops.most_common(12))
        print("  keys", sorted(json.load(open(fs[0])).keys()))
print("merged_pkb1g18", os.listdir(f"{R9}/merged_pkb1g18")[:20])
