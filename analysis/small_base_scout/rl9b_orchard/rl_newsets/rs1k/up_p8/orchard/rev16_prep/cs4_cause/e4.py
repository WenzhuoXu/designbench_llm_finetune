"""e4.py: per stored checkpoint, the approach (calls to a design with <=2 / <=1 violated specs) and the closing (from there to feasible), on Fan/ACBC/IAC and Sau apart."""
import glob, os, statistics as S, collections
import e1
R9 = e1.R9
A = dict(e1.ARMS)
for d in sorted(glob.glob(R9 + "/*_eval/meas/runs/sft/episodes_T1pub/*") + glob.glob(R9 + "/rs1_prep/start_ref/*/T1pub")):
    if os.path.isdir(d) and d not in A.values(): A[os.path.basename(d).split("_qwen")[0] if "episodes" in d else d.split("/")[-2]] = d
mean = lambda v: sum(v) / len(v) if v else float("nan")
med = lambda v: S.median(v) if v else float("nan")
pool = collections.defaultdict(list)
def row(name, E):
    X = [x for D in E for x in D]
    a2 = [next((x["call"] for x in D if x["nv"] <= 2), 41) for D in E]; a1 = [next((x["call"] for x in D if x["nv"] <= 1), 41) for D in E]
    ff = [next((x["call"] for x in D if x["feas"]), 41) for D in E]
    tb = {k: [x for x in X if x["tb"] == k] for k in (1, 2)}
    p2 = [x for x in X if x["pnv"] <= 2]
    print(f"{name:14s} ep {len(E):3d} feas {mean([f < 41 for f in ff]):.2f} | first <=2 med {med(a2):4.1f} mean {mean(a2):4.1f} first <=1 med {med(a1):4.1f} mean {mean(a1):4.1f} never<=1 {mean([a == 41 for a in a1]):.2f} | closing: moves with tree best 1 per ep {len(tb[1])/len(E):4.1f} feasible per move {mean([x['feas'] for x in tb[1]]):.3f}; best 2 per ep {len(tb[2])/len(E):4.1f} improves {mean([x['nv'] < 2 for x in tb[2]]):.3f} | parent<=2 breaks a met spec {mean([bool(set(x['viol']) - set(x['pviol'])) for x in p2]):.2f} >=2 broken {mean([len(set(x['viol']) - set(x['pviol'])) >= 2 for x in p2]):.2f} | parent worse than tree best {mean([x['pnv'] > x['tb'] for x in X]):.2f} | multi {mean([x['nch'] > 1 for x in X]):.2f} >=4 par {mean([x['nch'] >= 4 for x in X]):.2f} think {med([x['think'] for x in X if x['think']]):.0f}")
for part, sel in (("Fan/ACBC/IAC", lambda e: "Sau" not in e), ("Sau", lambda e: "Sau" in e)):
    print("==", part)
    P = collections.defaultdict(list)
    for a, d in A.items():
        E = []
        for p in sorted(glob.glob(d + "/*.jsonl")):
            if not sel(os.path.basename(p)): continue
            H, N, D = e1.load(p)
            o, tb = [], len(e1.viol(N[0]["result"]) or {})
            for x in D:
                if "nv" not in x: continue
                x["tb"] = tb; o.append(x); tb = min(tb, x["nv"])
                if x["feas"]: break
            E.append(o)
        row(a, E)
        if a not in ("cs3", "cs4", "lab27s8"): P["RL pooled"] += E
    row("RL pooled", P["RL pooled"])
