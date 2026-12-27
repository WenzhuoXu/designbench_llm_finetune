"""c6.py: held-out moves by lever and direction; the same in the infeasible-state rows; prompt presentation by source; signed offset of cs4 ACBC s0."""
import collections, glob, json, os, re, statistics as S
import e1, c2
med = lambda v: S.median(v) if v else float("nan"); mean = lambda v: sum(v) / len(v) if v else float("nan")
R9 = e1.R9
A = dict(e1.ARMS)
for d in sorted(glob.glob(R9 + "/*_eval/meas/runs/sft/episodes_T1pub/*") + glob.glob(R9 + "/rs1_prep/start_ref/*/T1pub")):
    if os.path.isdir(d) and d not in A.values(): A[os.path.basename(d).split("_qwen")[0] if "episodes" in d else d.split("/")[-2]] = d
def cls(k): return "W" if "_W_" in k else "L" if "_L_" in k else "M" if "_M_" in k else "C" if k.startswith("CAP") else "I" if k.startswith("CURR") else "R"
T = collections.defaultdict(list); ANS = collections.defaultdict(list)
first = collections.defaultdict(lambda: collections.defaultdict(list))
for a, d in A.items():
    g = a if a in ("cs3", "cs4", "lab27s8", "fcr1g17") else "other RL"
    for p in sorted(glob.glob(d + "/*.jsonl")):
        H, N, D = e1.load(p); ep = os.path.basename(p)[6:-6]
        seen_down = None
        for x in D:
            if "nv" not in x: continue
            P, Q = N[x["parent"]]["design"]["params"], N[x["node"]]["design"]["params"] if x["node"] in N else None
            ch = {k: (P[k], Q[k]) for k in Q if P[k] != Q[k]}
            i = next((("up" if v[1] > v[0] else "down", v) for k, v in ch.items() if cls(k) == "I"), None)
            T[g].append((collections.Counter((cls(k), "up" if v[1] > v[0] else "down") for k, v in ch.items()), i and i[0], x["pnv"], x["nv"], ep, x["call"]))
            ANS[g].append(len(x["ans"] or ""))
            if x["call"] == 1: first[ep[:-4]]["bias " + (i[0] if i else "same")].append(x["nv"])
            if i and i[0] == "down" and seen_down is None: seen_down = x["call"]
            if x["feas"]: break
        if a in ("cs3", "cs4", "fcr1g17", "lab27s8"): print(f"{a:8s} {ep:14s} first call that lowers the bias current: {seen_down}")
print("\nheld-out, before feasible: share of changed parameters by lever and direction; moves that change the bias")
for g, s in T.items():
    c = sum((x[0] for x in s), collections.Counter()); t = sum(c.values())
    print(f"{g:9s} moves {len(s)} answer chars {med(ANS[g]):.0f}", {f"{k[0]} {k[1]}": round(v / t, 2) for k, v in c.most_common(9)}, "| moves with bias up", round(mean([x[1] == "up" for x in s]), 3), "down", round(mean([x[1] == "down" for x in s]), 3))
print("\nfirst call, all stored checkpoints: violated specs after it, by what it does to the bias current")
for k, v in first.items(): print(k, {q: (len(z), round(mean(z), 1)) for q, z in v.items()})
print("\ntraining rows without a feasible design: lever and direction; presentation")
from c3 import R, w
G = collections.defaultdict(list)
for f in sorted(glob.glob("x/*")):
    n = f.split("/")[-1].split(".")[0]
    for l in open(f):
        if '"messages"' not in l: continue
        r = json.loads(l)
        if r["fam"] not in ("T1", "T1pub"): continue
        ms = r["messages"]
        if "no feasible design yet" not in (ms[-2]["content"] if len(ms) > 3 else ms[1]["content"]): continue
        act = c2.AP.search(ms[-1]["content"])
        b = re.findall(r"SET_BIAS\((\w+),\s*([\d.]+)", act[1]) if act else []
        # the parent's bias from the replayed tree is in c2; here only the count of full readings and lengths
        G[(n, r["fam"], w(r))].append((sum("NGSPICE" in m["content"] for m in ms[2:-1] if m["role"] == "user"), len(ms[-1]["content"]), len(ms), bool(b), S.mean([len(m["content"]) for m in ms[2:-1] if m["role"] == "assistant"] or [0])))
for k, s in sorted(G.items()): print(k, len(s), "full readings in the prompt after #0:", dict(sorted(collections.Counter(x[0] for x in s).items())), "answer chars", med([x[1] for x in s]), "mean chars of the earlier answers shown", round(med([x[4] for x in s])), "moves the bias", round(mean([x[3] for x in s]), 2))
print("\ncs4 ACBC s0, signed offset printed in the reading")
H, N, D = e1.load(A["cs4"] + "/T1pub_Peng_ACBC__s0.jsonl")
print([(x["call"], re.search(r"offset (\S+) mV", N[x["node"]]["reading"])[1]) for x in D if "nv" in x])
