"""c5.py: outcome of the taught move (violated specs of the design it made, read from later prompts of the episode; a path's last own repair turn ends feasible), infeasible-state rows, by source; same quantities as e4.py."""
import collections, glob, json, multiprocessing as mp, re, sys
import c2
def job(p):
    n = p.split("/")[-1].split(".")[0]; out = []
    for l in open(p):
        r = json.loads(l)
        if r["fam"] not in ("T1", "T1pub", "T1s"): continue
        ms = r["messages"]; L = {a: b[:2] for a, b in c2.specs(ms[1]["content"]).items()}; N = {}
        for m in ms[2:-1]:
            if m["role"] != "user": continue
            for h in re.finditer(r"^CALL \d+: design #(\d+) = (.*?) on #(\d+)(?: \| (.*))?$", m["content"], re.M):
                rest = h[4]
                if rest is not None:
                    q = re.search(r"\| ([^|]*) \| worst margin", rest) or re.search(r"feasible yes \| [^|]* \| ([^|]*)", rest)
                    val = dict(x.rsplit(" ", 1) for x in q[1].split(", ")) if q else {}
                    nv = [] if "feasible yes" in rest else sorted(a for a, b in L.items() if a in val and c2.bad(b[0], b[1], val[a])) if val else None
                else:
                    s = c2.specs(m["content"][h.end():]); nv = sorted(a for a, b in s.items() if c2.bad(*b)) if s else None
                N[(int(h[3]), h[2].strip())] = nv
        a = c2.AP.search(ms[-1]["content"])
        out.append((r["episode_id"], (int(a[2]), a[1].strip()) if a else None, r["h"], list(N.items())))
    return n, out
if __name__ == "__main__":
    M, K = collections.defaultdict(dict), {}
    with mp.Pool(int(sys.argv[1])) as pool:
        for n, out in pool.imap(job, sorted(glob.glob("x/*"))):
            for e, k, h, N in out:
                for q, v in N: M[(n, e)][tuple(q)] = v
                K[(n, h)] = (e, k)
    from c3 import R, w, mean, med
    print("######## c5")
    last = {}
    for r in R:
        if r["corp"] == "cs4" and r.get("path") is not None: last[r["path"]] = max(last.get(r["path"], -1), r["j"])
    G = collections.defaultdict(list)
    for r in R:
        if not r["nofeas"]: continue
        e, k = K[(r["corp"], r["h"])]
        o = M[(r["corp"], e)].get(k, "?")
        if o in ("?", None) and r.get("path") is not None and r["j"] == last[r["path"]] and w(r) == "9b": o = []
        r["out"] = o
        G[f"{r['corp']} {r['fam']} " + ("own" if w(r) == "9b" else "teacher")].append(r)
    for k, s in sorted(G.items()):
        t = [r for r in s if isinstance(r["out"], list)]
        p2 = [r for r in t if len(r["pv"]) <= 2]; p1 = [r for r in t if r["bestnv"] == 1]; b2 = [r for r in t if r["bestnv"] == 2]; p3 = [r for r in t if len(r["pv"]) >= 3]
        br = lambda r: len(set(r["out"]) - set(r["pv"]))
        print(f"{k:20s} rows {len(s)} with outcome {len(t)} | move ends feasible {mean([not r['out'] for r in t]):.3f}; tree best 1: {mean([not r['out'] for r in p1]):.3f}; tree best 2 improves {mean([len(r['out']) < 2 for r in b2]):.3f}; parent>=3 lower {mean([len(r['out']) < len(r['pv']) for r in p3]):.2f} | parent<=2 breaks a met spec {mean([br(r) > 0 for r in p2]):.2f}, >=2 {mean([br(r) >= 2 for r in p2]):.2f} | outcome nv lower {mean([len(r['out']) < len(r['pv']) for r in t]):.2f} equal {mean([len(r['out']) == len(r['pv']) for r in t]):.2f} higher {mean([len(r['out']) > len(r['pv']) for r in t]):.2f} | parent worse than tree best {mean([len(r['pv']) > r['bestnv'] for r in s]):.2f} | >=4 par {mean([r['nch'] >= 4 for r in s]):.2f}")
    s = [r for r in G["cs4 T1pub own"]]
    c = collections.Counter(r["h"] for r in s)
    print("own: last turns", sum(r["j"] == last[r["path"]] for r in s), "of", len(s))
