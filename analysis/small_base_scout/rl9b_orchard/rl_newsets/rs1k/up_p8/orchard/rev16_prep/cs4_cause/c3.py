"""c3.py: tables from c2.jsonl; analog rows whose prompt holds no feasible design."""
import collections, json, statistics as S
med = lambda v: S.median(v) if v else float("nan")
mean = lambda v: sum(v) / len(v) if v else float("nan")
R = [json.loads(l) for l in open("c2.jsonl")]
def w(r):
    t = str(r.get("writer") or r.get("teacher_model"))
    return "flash" if "lash" in t else "27b" if "27" in t else "9b"
def g(r):
    if r["corp"] != "cs4": return f"{r['corp']} {r['fam']} {w(r)}"
    s = str(r["source"])
    return f"cs4 {r['fam']} {w(r)} " + (r.get("source_file") or s.split(":")[0])
print("parsed parent", sum("pv" in r for r in R), "of", len(R), "| with move", sum("nch" in r for r in R), "| pv None", sum(r.get("pv", 0) is None for r in R))
def line(name, s):
    p = [r for r in s if r.get("pv") is not None]
    q = [r for r in s if r.get("nch")]
    c = collections.Counter(min(len(r["pv"]), 6) for r in p)
    n = max(len(p), 1)
    ty = sum((collections.Counter(r["types"]) for r in q), collections.Counter()); T = max(sum(ty.values()), 1)
    f = [x for r in q for x in r["fold"]]
    print(f"{name:46s} n {len(s):5d} tok {sum(r['sup'] for r in s)/1e6:5.2f}M probs {len({r['problem_id'] for r in s}):2d} states {len({(r['problem_id'], r['h'][:0], r.get('sid'), r['j']) for r in s}):4d} call med {med([r['call'] for r in s if r['call'] is not None]):4.1f} <=5 {mean([r['call']<=5 for r in s if r['call'] is not None]):.2f} | pnv " + " ".join(f"{k}:{c[k]/n:.2f}" for k in range(0, 7)) + f" | nch med {med([r['nch'] for r in q])} mean {mean([r['nch'] for r in q]):.1f} multi {mean([r['nch']>1 for r in q]):.2f} fold {med(f):.2f} newest {mean([r['newest'] for r in q]):.2f} think ch {med([r['rlen'] for r in s]):.0f} | " + " ".join(f"{k}:{v/T:.2f}" for k, v in ty.most_common(6)))
print("\n== rows whose prompt holds no feasible design")
G = collections.defaultdict(list)
for r in R:
    if r["nofeas"]: G[g(r)].append(r)
for k in sorted(G): line(k, G[k])
for c in ("cs3", "s8", "cs4"): line(c + " ALL", [r for r in R if r["nofeas"] and r["corp"] == c])
print("\n== rows whose prompt holds a feasible design")
G2 = collections.defaultdict(list)
for r in R:
    if not r["nofeas"]: G2[g(r)].append(r)
for k in sorted(G2): line(k, G2[k])
print("\n== by circuit, no feasible design, cs4 own archive and fresh / lab27s8")
for k in sorted(G):
    if k.startswith(("cs4 T1pub", "s8 T1pub")):
        for p in sorted({r["problem_id"] for r in G[k]}): line("  " + k[4:22] + " " + p[6:], [r for r in G[k] if r["problem_id"] == p])
print("\n== own repair paths: turns per path, first-turn violated specs, calls of the state")
P = collections.defaultdict(list)
for r in R:
    if r["corp"] == "cs4" and w(r) == "9b" and r["nofeas"]: P[(r["fam"], r["path"])].append(r)
for fam in ("T1pub", "T1s"):
    X = [sorted(v, key=lambda r: r["j"]) for (f, _), v in P.items() if f == fam]
    print(fam, "paths", len(X), "turns", dict(sorted(collections.Counter(len(v) for v in X).items())), "| first parent nv", dict(sorted(collections.Counter(len(v[0]["pv"] or []) for v in X).items())), "| best nv in the tree at the start", dict(sorted(collections.Counter(v[0]["bestnv"] for v in X).items())), "| start call", dict(sorted(collections.Counter((v[0]["call"] - 1) // 5 * 5 for v in X).items())))
    print("  states", len({v[0]["sid"] for v in X}), "problems", collections.Counter(v[0]["problem_id"] for v in X).most_common(12))
