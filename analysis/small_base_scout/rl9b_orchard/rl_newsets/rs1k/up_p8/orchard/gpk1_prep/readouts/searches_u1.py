"""searches_u1.py RUN T_START [STEP]: the operator runs of one update from the run's caches and its gpk_records trajectories.
T1pub op1p runs (op1p_cache files written after T_START, epoch s): count, solver s per run (solve_s, wall_s, solves_run);
which are O(d_0) and which O(d_end) (matched to the trajectories' sgo_val O_start / value per problem); per-session reasons a
run could not change A. T4 finishes (fin_cache files written after T_START): count, cpu_s."""
import glob
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

run, t0 = sys.argv[1], float(sys.argv[2])
step = int(sys.argv[3]) if len(sys.argv) > 3 else 1
rec = next(json.loads(l) for l in open(os.path.join(run, "gpk_records.jsonl")) if json.loads(l)["step"] == step)


def q(v):
    v = np.asarray(v, float)
    return None if not len(v) else {"n": int(len(v)), "sum": round(float(v.sum()), 1), "mean": round(float(v.mean()), 1),
                                    "median": round(float(np.median(v)), 1), "max": round(float(v.max()), 1)}


ops = []
for f in glob.glob(os.path.join(run, "op1p_cache", "*", "*.json")):
    try:
        d = json.load(open(f))
    except ValueError:
        continue
    if float(d.get("time") or 0) >= t0:
        O = d.get("best_obj")
        ops.append({"pid": d["problem_id"], "O": max(float(d["start_obj"]), float(O)) if O is not None else float(d["start_obj"]),
                    "solve_s": float(d.get("solve_s") or 0), "wall_s": float(d.get("wall_s") or 0),
                    "solves_run": int(d.get("solves_run") or d.get("calls") or 0)})
fins = []
for f in glob.glob(os.path.join(run, "fin_cache", "*", "*.json")):
    try:
        d = json.load(open(f))
    except ValueError:
        continue
    if float(d.get("time") or 0) >= t0:
        fins.append(float(d.get("cpu_s") or 0))
T = rec["trajectories"]
t1 = [t for t in T if (t.get("sgo_val") or {}).get("mode") == "basin" and str(t["cell"]).startswith("T1pub")]
by_uid = defaultdict(list)
for t in t1:
    by_uid[t["uid"]].append(t)
O0 = {(t["prefix_id"], round(float(t["sgo_val"]["O_start"]), 6)) for t in t1 if t["sgo_val"].get("O_start") is not None}
used0, usedE = set(), set()
pid_of = {}
for t in t1:
    sv = t["sgo_val"]
    if sv.get("O_start") is not None:
        used0.add(round(float(sv["O_start"]), 6))
    if sv.get("raw_gain") and sv.get("value") is not None:
        usedE.add(round(float(sv["value"]), 6))
kind = Counter()
s_kind = defaultdict(list)
for o in ops:
    k = round(o["O"], 6)
    kk = "d0" if k in used0 else "d_end" if k in usedE else "unmatched"
    kind[kk] += 1
    s_kind[kk].append(o["solve_s"])
# per T1pub basin session: could its value change A?
gains = {u: any(t["sgo_val"].get("raw_gain") for t in ts) for u, ts in by_uid.items()}
reasons = Counter()
for t in t1:
    sv = t["sgo_val"]
    if not sv.get("raw_gain"):
        reasons["no raw gain (g = 0, no run needed)"] += 1
    elif t["cell"] == "T1pub|improve" and not t.get("t1_gate"):
        reasons["raw gain, gate failed (G = 0, D = min(0, g))"] += 1
    elif float(sv.get("value")) <= float(sv.get("O_start")):
        reasons["raw gain, F(d_end) <= F(d_0) (R = 0, D = g)"] += 1
    else:
        reasons["raw gain, F(d_end) > F(d_0)"] += 1
groups_no_gain = sum(1 for u, g in gains.items() if not g)
zero = 0
for u, ts in by_uid.items():
    a = [abs(float(t.get("A_ret") or 0)) for t in ts if t.get("guided") is None and t.get("A_ret") is not None]
    zero += int(bool(a) and max(a) <= 1e-9)
print(json.dumps({"step": step, "op1p_runs": len(ops), "op1p_solve_s": q([o["solve_s"] for o in ops]),
                  "op1p_wall_s": q([o["wall_s"] for o in ops]), "op1p_solves_run": q([o["solves_run"] for o in ops]),
                  "op1p_kind": dict(kind), "op1p_solve_s_by_kind": {k: q(v) for k, v in s_kind.items()},
                  "t1_basin_sessions": len(t1), "t1_basin_groups": len(by_uid), "groups_without_raw_gain": groups_no_gain,
                  "groups_plain_zero_A_ret": zero, "session_reasons": dict(reasons),
                  "t4_finishes": len(fins), "t4_fin_cpu_s": q(fins)}, indent=1))
