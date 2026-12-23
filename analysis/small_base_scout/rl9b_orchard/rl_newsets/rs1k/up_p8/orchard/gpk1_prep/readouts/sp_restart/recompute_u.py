"""recompute_u.py RUN STEP: stored G / D of an update's trajectories, and the same values in
  (a) the pool rows' objective scale (pool_pkb1's s_P: reward.objective_scale; one value per problem, see sp_table.json)
  (b) pkb1's own basin utilities: T1pub F / s with s = lsearch.s_table (s_table_imp1.json), T4 -ln(F + o_board)
Arithmetic on stored records only (gpk_records.jsonl sgo_val), plus o_board from the T4 env (no simulation)."""
import json, math, sys
from collections import defaultdict
R9 = "/project/community/wxu2/dopt_b1_9b"
RUN, STEP = sys.argv[1], int(sys.argv[2])
SPT = json.load(open(sys.argv[3]))                   # {"T4|<pid>": s, "T1pub|<pid>": s}
ST = json.load(open(f"{R9}/impl_gpk1d/configs/s_table_imp1.json"))["s"]
OB = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else {}   # o_board per T4 pid
rec = [json.loads(l) for l in open(f"{RUN}/gpk_records.jsonl") if json.loads(l).get("step") == STEP][0]
# prefix -> problem id: bridge pool, fixed 27B pool, pool_pkb1
pid = {}
for p in (f"{R9}/pool_gpk1c/pool.jsonl", f"{R9}/pool_gpk1c/fixed_27b.jsonl", f"{R9}/pool_pkb1/pool.jsonl"):
    for l in open(p):
        e = json.loads(l)
        pid.setdefault(e["prefix_id"], (e.get("family_id"), e["problem_id"]))
rows = defaultdict(list)
miss = 0
for t in rec["trajectories"]:
    c = t["cell"]
    if c not in ("T4|improve", "T1pub|improve"):
        continue
    sv = t.get("sgo_val") or {}
    fam, p = pid.get(t["prefix_id"], (None, None))
    if p is None:
        miss += 1
        continue
    G, D = float(t["G"]), float(t["D"])
    a = SPT.get(f"{fam}|{p}")
    Ga, Da = (G / a, D / a) if a else (None, None)
    if fam == "T1pub":
        s = ST.get(p)
        Gb, Db = (G / s, D / s) if s else (None, None)
    else:
        o = OB.get(p)
        Gb = Db = None
        if o is not None and sv.get("sv") is not None and sv.get("value") is not None and G > 0:
            Gb = math.log(float(sv["sv"]) + o) - math.log(float(sv["value"]) + o)
        elif G == 0:
            Gb = 0.0
        if o is not None and sv.get("F0") is not None and sv.get("F_end") is not None and D < 0:
            Db = -(math.log(float(sv["F_end"]) + o) - math.log(float(sv["F0"]) + o))
        elif D == 0:
            Db = 0.0
    rows[c].append(dict(p=p, half=t.get("half"), guided=t.get("guided"), G=G, D=D, Ga=Ga, Da=Da, Gb=Gb, Db=Db, s_a=a))
print("step", STEP, "unmatched prefixes", miss)
def mx(v):
    v = [x for x in v if x is not None]
    return (max(v) if v else None, len(v))
def mn(v):
    v = [x for x in v if x is not None]
    return (min(v) if v else None, len(v))
for c, v in sorted(rows.items()):
    print(c, "n", len(v), "G>0", sum(1 for x in v if x["G"] > 0), "D<0", sum(1 for x in v if x["D"] < 0))
    print("   max G stored", mx([x["G"] for x in v]), "| /s_P(pool scale)", mx([x["Ga"] for x in v]), "| pkb1 utility", mx([x["Gb"] for x in v]))
    print("   min D stored", mn([x["D"] for x in v]), "| /s_P(pool scale)", mn([x["Da"] for x in v]), "| pkb1 utility", mn([x["Db"] for x in v]))
    top = sorted(v, key=lambda x: -x["G"])[:4]
    for x in top:
        print("     top", x["p"], x["half"], "g", x["guided"], "G", round(x["G"], 4), "s_pool", x["s_a"], "G/s", None if x["Ga"] is None else round(x["Ga"], 4), "pkb1", None if x["Gb"] is None else round(x["Gb"], 4))
    pos = [x for x in v if x["G"] > 0]
    import statistics as S
    for k in ("G", "Ga", "Gb"):
        z = [x[k] for x in pos if x[k] is not None]
        if z:
            print(f"   G>0 median {k}", round(S.median(z), 5), "sd all", round(S.pstdev([x[k] for x in v if x[k] is not None]), 5))
