"""t3geo.py: T3 geometry. Per episode: does the final incumbent carry moved joints, how far; geometry moves tried, and what happens in the subtree of a design with moved joints. Corpus: rows whose parent carries moved joints."""
import collections, glob, json, os, re, statistics as S
from t3 import AR, V
mean = lambda v: sum(v) / len(v) if v else float("nan")
def off(d):
    for k in ("offset", "offsets", "off", "joint_offsets", "dxyz", "joints", "dx"):
        if k in d:
            o = []
            def rec(z):
                if isinstance(z, dict): [rec(q) for q in z.values()]
                elif isinstance(z, (list, tuple)): [rec(q) for q in z]
                elif isinstance(z, (int, float)): o.append(abs(z))
            rec(d[k]); return sum(o)
    raise KeyError(list(d))
if __name__ == "__main__":
    T = collections.defaultdict(dict); X = collections.defaultdict(list)
    for a, d in AR.items():
        for p in sorted(glob.glob(d + "/*.jsonl")):
            N = {}; par = {}; best = None; first0 = None
            for l in open(p):
                r = json.loads(l); n = r.get("node")
                if not n or n["id"] in N: continue
                N[n["id"]] = n; par[n["id"]] = n.get("parent")
                if n.get("result") and n["result"]["feasible"] and (best is None or n["result"]["objective"] < N[best]["result"]["objective"]): best = n["id"]
            if len(N) == 0: continue
            if not X: print("design keys", list(N[0]["design"]))
            G = {k: off(n["design"]) for k, n in N.items()}
            entry = [k for k in N if par[k] is not None and G[k] > 1e-9 and G[par[k]] <= 1e-9]     # first joint move on an unmoved design
            tried = [k for k in N if par[k] is not None and abs(G[k] - G[par[k]]) > 1e-9]
            desc = {k: 0 for k in entry}; fz = {k: False for k in entry}; b2 = {k: False for k in entry}
            for k in N:
                q = k; path = []
                while q is not None and q not in desc: q = par[q]
                if q is not None and q in desc:
                    desc[q] += 1; fz[q] |= bool(N[k]["result"] and N[k]["result"]["feasible"])
            ep = os.path.basename(p).split("__")[0]; s = p[-7]
            T[(ep, s)][a] = (G.get(best, 0) if best is not None else 0, N[best]["result"]["objective"] if best is not None else None, len(tried), len(entry))
            X[a] += [(desc[k], fz[k]) for k in entry]
    for a, s in X.items(): print(a, "joint moves on an unmoved design", len(s), "designs evaluated below it: mean", round(mean([x[0] for x in s]), 1), "only itself", round(mean([x[0] == 1 for x in s]), 2), "a feasible one below it", round(mean([x[1] for x in s]), 2))
    for a in AR: v = [x[a] for x in T.values() if a in x]; print(a, "episodes", len(v), "final incumbent has moved joints", sum(x[0] > 1e-9 for x in v), "episodes with a joint move", sum(x[2] > 0 for x in v), "joint-moving calls", sum(x[2] for x in v))
    for k, v in sorted(T.items()): print(k, {a: (round(x[0], 2), x[1] and round(x[1]), x[2], x[3]) for a, x in v.items()})
    # paired against cs3: mass ratio of the final incumbent split by who ends on moved joints
    for a in ("cs4", "fcr1g17"):
        z = collections.defaultdict(list)
        for k, v in T.items():
            if a in v and v[a][1] and v["cs3"][1]: z[("moved" if v[a][0] > 1e-9 else "not", "moved" if v["cs3"][0] > 1e-9 else "not")].append(v[a][1] / v["cs3"][1])
        print(a, "final mass / cs3's by (arm, cs3) incumbent joints:", {k: (len(q), round(mean(q), 3)) for k, q in z.items()})
