"""Score (spec_v1 §5; r2_resolution §2).

q_j at call j (j = 0..B), for the best feasible returnable design held after
j counted calls (supplied designs are held from call 0):
  0                     while no feasible design is held;
  Q_FEAS (= 0.5)        for a feasible design no better than the `ordinary`
                        witness (the first-feasibility level);
  Q_FEAS + (1-Q_FEAS)·f with f = the design's fractional position from the
                        `ordinary` to the `better` witness, clipped to [0, 1].
Read literally from the spec: two levels (feasibility, then ordinary->better),
normalised so q ∈ [0, 1] as in the AgenticBBO form the spec cites
(2610.12183 Eq. 1). A supplied design scores nothing over call 0: it only sets
q_0, the baseline every later q_j starts from. An episode that ends early
(STOP, decision cap) carries its last q forward to B.

S(P) = 0.7·(1/P)·Σ_{j=1..P} q_j + 0.3·q_P, reported at P = 20 and P = B from
the same trajectory. Aggregation: seeds within a problem, then problems within
a family, then families equally.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, Iterable, List, Optional

Q_FEAS = 0.5
PREFIX = 20


def _wit(w) -> float:
    return float(w["objective"] if isinstance(w, dict) else w)


def q_of(objective: Optional[float], feasible: bool, problem: dict) -> float:
    if not feasible or objective is None or not math.isfinite(objective):
        return 0.0
    w = problem["witnesses_private"]
    o, b = _wit(w["ordinary"]), _wit(w["better"])
    if problem["objective"]["direction"] == "min":
        f = (o - objective) / (o - b)
    else:
        f = (objective - o) / (b - o)
    return Q_FEAS + (1.0 - Q_FEAS) * min(1.0, max(0.0, f))


def _better(a: dict, b: Optional[dict], direction: str) -> bool:
    if b is None:
        return True
    return a["objective"] < b["objective"] if direction == "min" else a["objective"] > b["objective"]


def trajectory(records: List[dict]) -> dict:
    """Per-call incumbent trajectory from an episode log."""
    h = records[0]
    p = h["problem"]
    B = int(h["budget_B"])
    d = p["objective"]["direction"]
    inc = None              # best feasible result dict so far
    least = None            # least-violating result (for violations when none feasible)
    for r in records:
        if r["type"] != "supplied":
            continue
        res = r["node"]["result"]
        if res["feasible"] and res["objective"] is not None and _better(res, inc, d):
            inc = res
        least = _least(res, least)
    q = [q_of(inc["objective"], True, p) if inc else 0.0]
    obj = [inc["objective"] if inc else None]
    first_feasible_call = 0 if inc else None
    calls = 0
    for r in records:
        if r["type"] != "decision":
            continue
        o = r["outcome"]
        if not o["charged"]:
            continue
        calls += 1
        if calls > B:
            break
        if o["kind"] in ("solve", "divergence", "archive") and r.get("node"):
            res = r["node"]["result"]
            least = _least(res, least)
            if res["feasible"] and res["objective"] is not None and _better(res, inc, d):
                inc = res
                if first_feasible_call is None:
                    first_feasible_call = calls
        q.append(q_of(inc["objective"], True, p) if inc else 0.0)
        obj.append(inc["objective"] if inc else None)
    while len(q) < B + 1:            # carried forward on early stop
        q.append(q[-1])
        obj.append(obj[-1])
    return {"q": q, "objective": obj, "calls_used": calls, "B": B,
            "first_feasible_call": first_feasible_call, "least_violating": least}


def _least(res: dict, cur: Optional[dict]) -> dict:
    tv = sum(max(0.0, -c["margin"]) for c in res["constraints"])
    if cur is None:
        return res
    tc = sum(max(0.0, -c["margin"]) for c in cur["constraints"])
    return res if tv < tc else cur


def s_at(q: List[float], P: int) -> float:
    P = min(P, len(q) - 1)
    return 0.7 * sum(q[1:P + 1]) / P + 0.3 * q[P]


def episode_score(records: List[dict]) -> dict:
    tr = trajectory(records)
    q, B = tr["q"], tr["B"]
    p = records[0]["problem"]
    out = {"S_B": s_at(q, B), "S_20": s_at(q, min(PREFIX, B)), "q_B": q[B], "q_20": q[min(PREFIX, B)],
           "q": q, "feasible_B": q[B] > 0, "feasible_20": q[min(PREFIX, B)] > 0,
           "objective_B": tr["objective"][B], "objective_20": tr["objective"][min(PREFIX, B)],
           "objective_units": p["objective"].get("units", ""),
           "first_feasible_call": tr["first_feasible_call"], "calls_used": tr["calls_used"], "B": B}
    if q[B] == 0 and tr["least_violating"] is not None:
        out["violations_B"] = [{k: c[k] for k in ("name", "op", "value", "limit", "units")}
                               for c in tr["least_violating"]["constraints"] if c["margin"] < 0]
    else:
        out["violations_B"] = []
    return out


def aggregate(rows: Iterable[dict], curve: bool = True) -> dict:
    """rows: {'method','family','problem_id','score'} per episode. Returns per
    method: family means, the family-balanced S at 20 and B, feasible rate, and
    the family-balanced mean q_j curve."""
    by = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        by[r["method"]][r["family"]][r["problem_id"]].append(r["score"])
    out = {}
    for m, fams in by.items():
        fam_stats = {}
        for f, probs in fams.items():
            pm = []
            for pid, eps in probs.items():
                n = len(eps)
                Bmax = max(len(e["q"]) for e in eps)
                qq = [sum(e["q"][min(j, len(e["q"]) - 1)] for e in eps) / n for j in range(Bmax)]
                pm.append({"S_B": sum(e["S_B"] for e in eps) / n, "S_20": sum(e["S_20"] for e in eps) / n,
                           "feas_B": sum(e["feasible_B"] for e in eps) / n,
                           "feas_20": sum(e["feasible_20"] for e in eps) / n, "q": qq,
                           "n_seeds": n})
            k = len(pm)
            Bmax = max(len(x["q"]) for x in pm)
            fam_stats[f] = {"n_problems": k, "n_episodes": sum(x["n_seeds"] for x in pm),
                            "S_B": sum(x["S_B"] for x in pm) / k, "S_20": sum(x["S_20"] for x in pm) / k,
                            "feasible_rate_B": sum(x["feas_B"] for x in pm) / k,
                            "feasible_rate_20": sum(x["feas_20"] for x in pm) / k,
                            "S_B_se": _se([x["S_B"] for x in pm]),
                            "q_curve": [sum(x["q"][min(j, len(x["q"]) - 1)] for x in pm) / k for j in range(Bmax)]}
        nf = len(fam_stats)
        res = {"families": fam_stats,
               "S_B": sum(v["S_B"] for v in fam_stats.values()) / nf,
               "S_20": sum(v["S_20"] for v in fam_stats.values()) / nf,
               "feasible_rate_B": sum(v["feasible_rate_B"] for v in fam_stats.values()) / nf,
               "feasible_rate_20": sum(v["feasible_rate_20"] for v in fam_stats.values()) / nf}
        if curve:
            L = max(len(v["q_curve"]) for v in fam_stats.values())
            res["q_curve"] = [sum(v["q_curve"][min(j, len(v["q_curve"]) - 1)] for v in fam_stats.values()) / nf
                              for j in range(L)]
            res["S_curve"] = [None] + [s_at(res["q_curve"], P) for P in range(1, L)]
        out[m] = res
    return out


def _se(xs: List[float]) -> Optional[float]:
    if len(xs) < 2:
        return None
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1) / len(xs))
