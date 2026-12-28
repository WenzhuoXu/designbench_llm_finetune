"""Read-only: area of the stored held-out design 0 as the evaluator counts it and with every MOSFET group counted."""
import json, math, sys, types
R9 = "/project/community/wxu2/dopt_b1_9b"
sys.dont_write_bytecode = True
sys.modules["numpy"] = types.ModuleType("numpy")
sys.path.insert(0, R9 + "/lab27/t1c/stack/agfeas")
import agfeas_eval as E
NET = {"C": 1e-12, "R": 1e3, "I": 1e-6}
for l in open(R9 + "/rs1_prep/heldout/T1pub.jsonl"):
    p = json.loads(l)
    d = p.get("design0") or p.get("initial_design") or {}
    d = d.get("design", d)
    if "params" not in d:
        print(p.get("problem_id"), "keys", [k for k in p if k != "witnesses_private"]); continue
    A = E.load_amp(p["spec"]["amp"])
    P = {k: float(v) * NET.get(A["kinds"][k], 1.0) for k, v in d["params"].items()}
    g = {}
    for q, k in A["kinds"].items():
        if k in "LWM":
            g.setdefault(q.split("_%s_" % k)[0], {})[k] = P[q]
    mos = {o: x["L"] * x["W"] * x["M"] for o, x in g.items()}
    rest = E.area_upstream(A, P) ** 2 - sum(x["L"] * x["W"] * x["M"] for x in
            [{k: P[q] for q, k in A["kinds"].items() if k in "LWM" and A["owner"][q] == o and
              q == [z for z in A["kinds"] if A["kinds"][z] == k and A["owner"][z] == o][-1]}
             for o in {A["owner"][q] for q, k in A["kinds"].items() if k in "LWM"}])
    own = {}
    for q, k in A["kinds"].items():
        if k in "LWM":
            own.setdefault(A["owner"][q], {}).setdefault(q.split("_%s_" % k)[0], 1)
    lost = [o for v in own.values() for o in list(v)[:-1]]
    a = E.area_upstream(A, P)
    b = math.sqrt(sum(mos.values()) + rest)
    print(p["problem_id"], "area counted %.4f" % a, "all groups %.4f" % b, "MOS sum counted %.3f all %.3f" % (
        a * a - rest, sum(mos.values())), "passives %.2f" % rest, "not counted", {o: round(mos[o], 4) for o in lost})
