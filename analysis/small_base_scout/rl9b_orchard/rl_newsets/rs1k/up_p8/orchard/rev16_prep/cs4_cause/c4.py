"""c4.py: infeasible-state rows: which specs the parent violates, tree best, position; supervised token shares; repeats of a state."""
import collections, json
from c3 import R, w, g, mean, med
import sys
TOT = {"cs3": 39677794, "s8": 34335945, "cs4": 67650632}
def grp(r):
    if r["corp"] == "cs4":
        return f"cs4 {r['fam']} " + ("own" if w(r) == "9b" else "teacher")
    return f"{r['corp']} {r['fam']} teacher"
print("\n######## c4")
G = collections.defaultdict(list)
for r in R:
    if r["nofeas"]: G[grp(r)].append(r)
for k, s in sorted(G.items()):
    t = sum(r["sup"] for r in s)
    lo = lambda f: sum(r["sup"] for r in s if f(r)) / TOT[k.split()[0]]
    print(f"{k:22s} rows {len(s):5d} | share of the corpus' supervised tokens {t/TOT[k.split()[0]]:.3f}; tree best>=3 {lo(lambda r: r['bestnv']>=3):.4f}; tree best 2 {lo(lambda r: r['bestnv']==2):.4f}; tree best 1 {lo(lambda r: r['bestnv']==1):.4f}; call<=5 {lo(lambda r: r['call']<=5):.4f}; first call {lo(lambda r: r['call']==1):.4f}")
    print("     tree best nv", {n: round(sum(r["bestnv"] == n for r in s) / len(s), 2) for n in range(1, 8)}, "| one-spec parents:", {a: round(b / max(1, sum(len(r['pv']) == 1 for r in s)), 2) for a, b in collections.Counter(r["pv"][0] for r in s if len(r["pv"]) == 1).most_common(7)}, "n", sum(len(r['pv']) == 1 for r in s))
    print("     two-spec parents:", collections.Counter("+".join(r["pv"]) for r in s if len(r["pv"]) == 2).most_common(6))
print("rows by call, no feasible design, share")
for k, s in sorted(G.items()): print(f"  {k:22s}", {f"{a}-{b}": round(mean([a <= r['call'] <= b for r in s]), 2) for a, b in ((1, 1), (2, 5), (6, 10), (11, 20), (21, 40))})
print("first-call rows of T1pub/T1:", collections.Counter((grp(r), r["problem_id"]) for r in R if r["call"] == 1 and r["nofeas"] and r["fam"] == "T1pub").most_common(40))
s = [r for r in R if r["corp"] == "cs4" and w(r) == "9b" and r["fam"] == "T1pub" and r["nofeas"]]
ep = collections.Counter(r["sid"].split("@")[0] for r in s)
print("own T1pub repair rows", len(s), "states", len({r['sid'] for r in s}), "rows per state", len(s) / len({r['sid'] for r in s}))
