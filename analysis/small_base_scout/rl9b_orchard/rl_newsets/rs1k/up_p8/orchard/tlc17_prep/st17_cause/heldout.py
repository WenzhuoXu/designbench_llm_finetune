"""Item 5: held-out T1pub episodes (seeds 0-20, 4 circuits) of tlc17b and fcr1g17, from the stored logs."""
import collections, glob, json, math, os, statistics as st
R9 = "/project/community/wxu2/dopt_b1_9b/"
DIRS = {"tlc17b": R9 + "tlc17b_eval/meas/runs/sft/episodes_T1pub/tlc17b_qwen35_9b_g112", "fcr1g17": R9 + "tlc17b_refs/T1pub/fcr1g17"}
CIRC = ["Fan_SMC", "Peng_ACBC", "Peng_IAC", "Sau_CFCC"]
NEW = {"solve", "divergence", "archive"}
def edits(o):
    a = o.get("action")
    if isinstance(a, dict) and "bundle" in a: return [x[0] for x in a["bundle"]]
    if isinstance(a, dict) and "verb" in a: return [a["verb"]]
    if isinstance(a, (list, tuple)) and a and isinstance(a[0], str): return [a[0]]
    return ["?" + str(type(a).__name__) + ":" + json.dumps(a)[:60]]
def p_of(problem, res):
    m = {c["name"]: -math.inf for c in problem["constraints"]}
    for c in res.get("constraints") or []:
        if c["name"] in m and c["margin"] is not None and math.isfinite(c["margin"]): m[c["name"]] = c["margin"]
    s = {k: 1 / (1 + max(0.0, -v)) for k, v in m.items()}
    return sum(s.values()) / len(s), [k for k, v in m.items() if v < 0], m
data = {}
for line, d in DIRS.items():
    for f in sorted(glob.glob(d + "/*.jsonl")):
        R = [json.loads(x) for x in open(f)]
        c, s = os.path.basename(f)[6:-6].split("__s"); pr = R[0]["problem"]; keys = {}; e = collections.Counter(); vb = collections.Counter(); first = None; best = None; ncall = 0; dup = 0; ed = 0; sb = 0
        seen = {json.dumps(R[1]["node"]["design"], sort_keys=True)}; kinds = collections.Counter(); reasons = collections.Counter()
        for r in R:
            if r["type"] != "decision": continue
            o = r["outcome"]; kinds[o["kind"]] += 1
            if o["kind"] in ("refused", "malformed"): reasons[(o["kind"], str(o.get("reason"))[:70])] += 1
            pre = first is None
            if o["kind"] in NEW:
                n = r["node"]; k = json.dumps(n["design"], sort_keys=True); ncall += 1
                dup += k in seen; seen.add(k)
                res = n["result"]; feas = bool(res["feasible"]) and res.get("objective") is not None and not res.get("failure")
                if pre: v = edits(o); vb.update(v); ed += len(v); sb += 1
                if feas and first is None: first = o["call"]
                p, viol, m = p_of(pr, res)
                val = (1, res["objective"]) if feas else (0, p)
                if best is None or val > best[0]: best = (val, viol, o["call"], p, m)
        data[(line, c, int(s))] = dict(kinds=kinds, first=first, vb=vb, ed=ed, sb=sb, dup=dup, ncall=ncall, best=best, reasons=reasons, think=[r["reply"].get("finish") for r in R if r["type"] == "decision" and r.get("reply")])
print("episodes", collections.Counter(k[:2] for k in data))
def med(v): v = sorted(v); n = len(v); return (v[n // 2] + v[(n - 1) // 2]) / 2
print("\nfirst feasible call: median over reached (n), median with never = inf, never share")
for c in CIRC + ["all"]:
    o = []
    for l in DIRS:
        F = [d["first"] for k, d in data.items() if k[0] == l and (c == "all" or k[1] == c)]; r = [x for x in F if x]
        o.append("%s: %s (%d) | %s | %d/%d" % (l, med(r) if r else "-", len(r), med([x or math.inf for x in F]), len(F) - len(r), len(F)))
    P = [(data[("tlc17b", k[1], k[2])]["first"], d["first"]) for k, d in data.items() if k[0] == "fcr1g17" and (c == "all" or k[1] == c)]
    b = [(x, y) for x, y in P if x and y]
    print("%-10s" % c, "  ".join(o), " both feasible %d: tlc earlier %d, same %d, later %d" % (len(b), sum(x < y for x, y in b), sum(x == y for x, y in b), sum(x > y for x, y in b)), "only tlc", sum(bool(x) and not y for x, y in P), "only fcr1", sum(bool(y) and not x for x, y in P))
print("\nreplies: total, share new design, refused, malformed, unfinished, revisit; charged calls repeating a design; calls")
for c in CIRC + ["all"]:
    for l in DIRS:
        D = [d for k, d in data.items() if k[0] == l and (c == "all" or k[1] == c)]; K = sum((d["kinds"] for d in D), collections.Counter()); T = sum(K.values())
        print("%-10s %-8s %5d  %.4f | %d (%.4f) | %d | %d | %d (%.4f) | dup %d of %d solves | %s" % (c, l, T, sum(K[x] for x in NEW) / T, K["refused"], K["refused"] / T, K["malformed"], K["unfinished"], K["revisit"], K["revisit"] / T, sum(d["dup"] for d in D), sum(d["ncall"] for d in D), dict(K)))
print("\nrefusal reasons")
for l in DIRS: print(l, sum((d["reasons"] for k, d in data.items() if k[0] == l), collections.Counter()).most_common(12))
print("\nverbs before and at the first feasible design: share of edits; edits per solved call; solved calls")
V = ["SET_W", "SET_L", "SET_M", "SET_BIAS", "SET_CC", "SET_RZ", "MATCH"]
for c in CIRC + ["all"]:
    for l in DIRS:
        D = [d for k, d in data.items() if k[0] == l and (c == "all" or k[1] == c)]; B = sum((d["vb"] for d in D), collections.Counter()); T = sum(B.values())
        print("%-10s %-8s" % (c, l), " ".join("%s %.3f" % (v, B[v] / T) for v in V), "| edits/call %.2f calls %d" % (sum(d["ed"] for d in D) / sum(d["sb"] for d in D), sum(d["sb"] for d in D)), {k: v for k, v in B.items() if k not in V})
print("\nSau_CFCC: limits violated at the best design (feasible incumbent, else highest mean line score p)")
for l in DIRS:
    D = {k[2]: d for k, d in data.items() if k[0] == l and k[1] == "Sau_CFCC"}
    C = collections.Counter(x for d in D.values() for x in d["best"][1]); H = collections.Counter(len(d["best"][1]) for d in D.values())
    print(l, dict(C.most_common()), "| number violated -> episodes", dict(sorted(H.items())), "| mean p %.4f" % st.mean(d["best"][3] for d in D.values()))
    print("   sets", collections.Counter("+".join(sorted(d["best"][1])) or "none" for d in D.values()).most_common())
    print("   best at call, median", med([d["best"][2] for d in D.values()]), "median margin where violated", {s: round(med([d["best"][4][s] for d in D.values() if s in d["best"][1]]), 3) for s in C})
