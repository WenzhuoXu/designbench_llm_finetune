"""e1.py: held-out T1pub episodes -> one record per decision (e1.jsonl), and per-episode / per-arm summaries before the first feasible call."""
import collections, glob, json, math, os, re, statistics as S, sys
R9 = "/project/community/wxu2/dopt_b1_9b"
ARMS = {"cs3": R9 + "/rs1_prep/start_ref/cs3/T1pub", "cs4": R9 + "/cs4_eval/meas/runs/sft/episodes_T1pub/cs4_qwen35_9b_ft1", "fcr1g17": R9 + "/fcr1_eval/meas/runs/sft/episodes_T1pub/fcr1_qwen35_9b_g17"}
for a in sys.argv[1:]:
    k, v = a.split("="); ARMS[k] = v
def viol(res):
    if not res: return None
    return {c["name"]: c["margin"] for c in res["constraints"] if c["margin"] is None or c["margin"] < 0}
def cap(m): return 1.0 if m is None else min(1.0, -m)
def load(p):
    recs = [json.loads(l) for l in open(p)]
    N, out = {}, []
    order = []
    for r in recs[1:]:
        n = r.get("node")
        if r["type"] != "decision":
            if n: N[n["id"]] = n; order.append(n["id"])
            continue
        q = r["reply"]
        if "draws" in q: q = q["draws"][r.get("executed_draw") or 0]
        o = r["outcome"]
        d = dict(t=r["t"], kind=o["kind"], call=o.get("call"), think=q.get("think_tokens"), ans=r.get("shown"), reasoning=q.get("reasoning"), parent=o.get("parent"), action=o.get("action_text"))
        if n and n["id"] not in N:
            N[n["id"]] = n; order.append(n["id"])
        if n and n.get("result") and o.get("parent") is not None and o["parent"] in N:
            a, b = N[o["parent"]]["design"]["params"], n["design"]["params"]
            ch = {k: (a[k], b[k]) for k in b if a.get(k) != b[k]}
            v = viol(n["result"]); pv = viol(N[o["parent"]]["result"]) or {}
            prev = [i for i in order if i != n["id"]]
            sc = {i: (len(viol(N[i]["result"]) or {}), sum(cap(x) for x in (viol(N[i]["result"]) or {}).values())) for i in prev if N[i].get("result")}
            best = min(sc.values()) if sc else None
            d.update(node=n["id"], newest=o["parent"] == max(prev), frombest=sc.get(o["parent"]) == best, viol=v, nv=len(v), sv=sum(cap(x) for x in v.values()), pnv=len(pv), psv=sum(cap(x) for x in pv.values()), pviol=pv,
                     nch=len(ch), npar=len(b), fold=[abs(math.log2(y / x)) for x, y in ch.values() if x and y], up=sum(y > x for x, y in ch.values()),
                     types=collections.Counter("W" if "_W_" in k else "L" if "_L_" in k else "M" if "_M_" in k else "C" if k.startswith("CAP") else "I" if k.startswith("CURR") else "R" for k in ch),
                     feas=n["result"]["feasible"], obj=n["result"]["objective"], bestnv=min([best[0], len(v)]) if best else len(v), vals={c["name"]: c["value"] for c in n["result"]["constraints"]})
        out.append(d)
    return recs[0], N, out
if __name__ == "__main__":
    med = lambda v: S.median(v) if v else float("nan")
    O = open("e1.jsonl", "w")
    agg = collections.defaultdict(list)
    print("ep | arm | first feas call | decisions before | think med | nch med / npar | fold med, max med | parent newest, best | share of moves lowering nv / sum | nv trajectory by call")
    for arm, d in ARMS.items():
        for p in sorted(glob.glob(d + "/*.jsonl")):
            H, N, D = load(p)
            ep = os.path.basename(p)[6:-6]
            pre = []
            ff = None
            for x in D:
                O.write(json.dumps(dict(x, arm=arm, ep=ep)) + "\n")
                if ff is None: pre.append(x)
                if x.get("feas") and ff is None: ff = x["call"]
            s = [x for x in pre if "nv" in x]
            f = [v for x in s for v in x["fold"]]
            row = dict(ep=ep, arm=arm, ff=ff, n=len(s), bad=len(pre) - len(s), think=med([x["think"] for x in pre if x["think"]]), nch=med([x["nch"] for x in s]), npar=s[0]["npar"], fold=med(f), fmax=med([max(x["fold"] or [0]) for x in s]), newest=sum(x["newest"] for x in s) / len(s), frombest=sum(x["frombest"] for x in s) / len(s), low=sum(x["nv"] < x["pnv"] for x in s) / len(s), lows=sum(x["sv"] < x["psv"] - 1e-9 for x in s) / len(s), traj="".join(str(x["nv"]) for x in s))
            row["types"] = dict(sum((collections.Counter(x["types"]) for x in s), collections.Counter()))
            agg[arm].append(row)
    for ep in sorted({r["ep"] for r in agg["cs3"]}):
        for arm in ARMS:
            for r in agg[arm]:
                if r["ep"] == ep:
                    print(f"{ep:12s} {arm:8s} ff {str(r['ff']):4s} n {r['n']:2d} bad {r['bad']} think {r['think']:6.0f} nch {r['nch']:4.1f}/{r['npar']} fold {r['fold']:.2f} max {r['fmax']:.2f} newest {r['newest']:.2f} best {r['frombest']:.2f} lower nv {r['low']:.2f} sum {r['lows']:.2f} {r['traj']} {r['types']}")
