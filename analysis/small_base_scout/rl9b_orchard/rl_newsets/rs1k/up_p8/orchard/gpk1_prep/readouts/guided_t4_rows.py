"""guided_t4_rows.py OUT_JSON: row-level counts from guided_t4_improve.py's output (T4|improve guided rows)."""
import collections
import json
import math
import sys

d = json.load(open(sys.argv[1]))
S, R, T = d["sess"], d["rows"], d["teacher"]
C = lambda it: dict(collections.Counter(it).most_common())
sc = {x["prefix_id"]: x["u_scale"] for x in S if x["u_scale"]}


def why(b):
    r = b["reason"].lower()
    if b["kind"] == "malformed":
        return "malformed"
    if b["kind"] != "refused":
        return "think budget only"
    for k, w in (("closer than", "footprints < 1 mm"), ("rail", "footprint on the rail"), ("overlap", "sink pads overlap")):
        if k in r:
            return "refused: " + w
    return "refused: other: " + b["reason"][-160:]


def g_u(x):
    g = x["sv"] - x["v"]
    if x["v"] is None or g <= float(x["residual"] or 0.0):
        return 0.0
    o = sc[x["prefix_id"]]
    return math.log(max(0.0, x["sv"]) + o) - math.log(max(0.0, x["v"]) + o)


for nm, X in (("guided", [x for x in S if x["guided"] is not None]), ("unguided", [x for x in S if x["guided"] is None])):
    U = [x for x in X if not x["clean"] and x["bad"]]
    print(nm, "first bad turn", C((min(1, x["bad"][0]["j"]), why(x["bad"][0]), x["bad"][0]["budget"]) for x in U))
    print("  actor of bad turns j>0", C(str(b["actor"])[:20] for x in U for b in x["bad"] if b["j"] > 0))
UR = [r for r in R if r["why"] == "unclean"]
print("unclean rows", len(UR), "with a session G_U > max_on ignoring the clean rule", sum(max(g_u(S[i]) for i in r["ix"]) > r["max_on"] + 1e-9 for r in UR),
      "G_U > 0", sum(max(g_u(S[i]) for i in r["ix"]) > 0 for r in UR))
print("unclean rows: first bad turn of the row", C((min(b["j"] for i in r["ix"] for b in S[i]["bad"][:1]), ) for r in UR),
      C(why(next(S[i]["bad"][0] for i in r["ix"] if S[i]["bad"])) for r in UR))
Z = [r for r in R if r["why"] == "G<=0"]
zs = [S[i] for r in Z for i in r["ix"]]
print("G<=0 rows", len(Z), "sessions", len(zs), "clean", sum(x["clean"] for x in zs))


def cat(x):
    a = "infeasible" if not x["root_feas"] else x["first_case"]
    b = "left the lineage" if x["later_out"] else "stayed"
    return (a, b, "class changed at end" if x["class_end_changed"] else "class kept", "undone %.2f" % x["undone_max"])


for k, v in C(tuple(sorted({cat(S[i]) for i in r["ix"]})) for r in Z).items():
    print("   ", v, k)
print("  27B on these rows: first_case", C(T[r["prefix_id"]]["first_case"] for r in Z), "R_T", sorted(round(T[r["prefix_id"]]["R_T"], 4) for r in Z))
print("  max_on of these rows > 0", sum(r["max_on"] > 1e-9 for r in Z), "distinct states", len({r["prefix_id"] for r in Z}))
print("  same design / class as 27B, rows", sum(S[r["ix"][0]]["same_design_as_27b"] for r in Z), sum(S[r["ix"][0]]["same_class_as_27b"] for r in Z))
print("all rows: same design / class as 27B", sum(S[r["ix"][0]]["same_design_as_27b"] for r in R), sum(S[r["ix"][0]]["same_class_as_27b"] for r in R), len(R))
A = lambda r: ("above" if (S[r["ix"][0]]["R1"] or 0) > T[r["prefix_id"]]["R1"] + 1e-9 else "below" if (S[r["ix"][0]]["R1"] or 0) < T[r["prefix_id"]]["R1"] - 1e-9 else
               "both 0" if T[r["prefix_id"]]["R1"] == 0 else "equal > 0")
print("guided first move value vs the 27B's, rows", C(A(r) for r in R), "| same design", C(A(r) for r in R if S[r["ix"][0]]["same_design_as_27b"]))
seen = list(T.values())
print("27B states", len(seen), "with a bad turn", sum(bool(t["bad"]) for t in seen), "first bad", C((t["bad"][0]["j"], t["bad"][0]["kind"], t["bad"][0]["budget"]) for t in seen if t["bad"]),
      "turns", C(t["turns"] for t in seen))
print("rows whose 27B window has a bad turn by kind", C("budget only" if all(b["kind"] not in ("refused", "malformed", "unfinished") for b in T[r["prefix_id"]]["bad"]) else "invalid"
      for r in R if T[r["prefix_id"]]["bad"]))
print("session turns guided", C(x["turns"] for x in S if x["guided"] is not None), "solves after move 1", C(x["later"] for x in S if x["guided"] is not None and x.get("later") is not None))
