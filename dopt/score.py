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

q scale (coordinator 12-03, binding rule 6, T4 test-set defect): the problem's optional
`objective.q_scale` is 'linear' (default, the formula above) or 'log': f is the fractional
position in log objective, for min f = (ln o - ln x) / (ln o - ln b) (max: (ln x - ln o) /
(ln b - ln o)), same clip, feasibility and degenerate-pair rules. Log needs o, b > 0; a min
objective at x <= 0 is beyond any positive witness (f clipped to 1), a max one at x <= 0 is not
(f = 0). v4.1 T4 heldout rev 2 sets 'log' (added cost spans 2-3 orders of magnitude).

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
    if o == b:                      # degenerate witness pair: full credit at or beyond the ordinary witness
        at_least = objective <= o if problem["objective"]["direction"] == "min" else objective >= o
        return 1.0 if at_least else Q_FEAS
    scale = problem["objective"].get("q_scale", "linear")
    mn = problem["objective"]["direction"] == "min"
    if scale == "log":
        if o <= 0 or b <= 0:
            raise ValueError(f"{problem.get('problem_id')}: q_scale log needs positive witnesses (o {o}, b {b})")
        if objective <= 0:
            f = 1.0 if mn else 0.0
        elif mn:
            f = (math.log(o) - math.log(objective)) / (math.log(o) - math.log(b))
        else:
            f = (math.log(objective) - math.log(o)) / (math.log(b) - math.log(o))
    elif scale == "linear":
        f = (o - objective) / (o - b) if mn else (objective - o) / (b - o)
    else:
        raise ValueError(f"{problem.get('problem_id')}: unknown objective.q_scale {scale!r}")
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
    P20 = min(PREFIX, B)
    least_20 = None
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
        if calls == P20:
            least_20 = least
        q.append(q_of(inc["objective"], True, p) if inc else 0.0)
        obj.append(inc["objective"] if inc else None)
    if least_20 is None:
        least_20 = least
    while len(q) < B + 1:            # carried forward to B
        q.append(q[-1])
        obj.append(obj[-1])
    return {"q": q, "objective": obj, "calls_used": calls, "B": B,
            "first_feasible_call": first_feasible_call, "least_violating": least, "least_violating_20": least_20}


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
    for tag, P, lv in (("B", B, tr["least_violating"]), ("20", min(PREFIX, B), tr["least_violating_20"])):
        if q[P] == 0 and lv is not None:
            out["violations_" + tag] = [{k: c[k] for k in ("name", "op", "value", "limit", "units")}
                                        for c in lv["constraints"] if c["margin"] < 0]
        else:
            out["violations_" + tag] = []
    return out


def aggregate(rows: Iterable[dict], curve: bool = True) -> dict:
    """rows: {'method','family','problem_id','score', 'witnesses'?} per episode
    (score None = failed episode: counted, not averaged). Returns per method:
    family means, the family-balanced S at 20 and B, feasible rates, the
    family-balanced mean q_j curve, failures, and a per-problem table with the
    physical objective and violations."""
    by = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    failed = defaultdict(list)
    wit = {}
    cost = defaultdict(lambda: {"episodes": 0, "solver_s": 0.0, "wall_s": 0.0})
    for r in rows:
        c = cost[r["method"]]
        c["episodes"] += 1
        c["solver_s"] += float(r.get("solver_s") or 0.0)
        c["wall_s"] += float(r.get("wall_s") or 0.0)
        if r["score"] is None:
            failed[r["method"]].append(r["problem_id"])
            continue
        by[r["method"]][r["family"]][r["problem_id"]].append(r["score"])
        if r.get("witnesses"):
            wit[r["problem_id"]] = r["witnesses"]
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
        per_problem = {}
        for f, probs in fams.items():
            ratios = {"20": [], "B": []}
            for pid, eps in probs.items():
                row = {"family": f, "n_seeds": len(eps), "S_B": sum(e["S_B"] for e in eps) / len(eps),
                       "S_20": sum(e["S_20"] for e in eps) / len(eps),
                       "objective_units": eps[0].get("objective_units", ""),
                       "first_feasible_call": [e["first_feasible_call"] for e in eps]}
                w = wit.get(pid)
                if w:
                    row["witness_ordinary"], row["witness_better"] = _wit(w["ordinary"]), _wit(w["better"])
                for tag in ("20", "B"):
                    feas = [e["objective_" + tag] for e in eps if e["feasible_" + tag]
                            and e.get("objective_" + tag) is not None]
                    vio = defaultdict(list)
                    for e in eps:
                        for v in e.get("violations_" + tag) or []:
                            vio[v["name"]].append(v["value"])
                    row["feasible_rate_" + tag] = len(feas) / len(eps)
                    row[f"objective_{tag}_mean_feasible"] = (sum(feas) / len(feas)) if feas else None
                    row["violations_" + tag] = {k: {"n_seeds": len(v), "values": v} for k, v in vio.items()}
                    if w and feas and row["witness_ordinary"]:
                        ratios[tag].append(row[f"objective_{tag}_mean_feasible"] / row["witness_ordinary"])
                per_problem[pid] = row
            for tag in ("20", "B"):
                rs = sorted(ratios[tag])
                fam_stats[f][f"objective_{tag}_over_ordinary_median"] = rs[len(rs) // 2] if rs else None
        nf = len(fam_stats)
        res = {"families": fam_stats, "per_problem": per_problem,
               "n_failed_episodes": len(failed.get(m, [])), "failed_problems": failed.get(m, []),
               "S_B": sum(v["S_B"] for v in fam_stats.values()) / nf,
               "S_20": sum(v["S_20"] for v in fam_stats.values()) / nf,
               "feasible_rate_B": sum(v["feasible_rate_B"] for v in fam_stats.values()) / nf,
               "feasible_rate_20": sum(v["feasible_rate_20"] for v in fam_stats.values()) / nf,
               "solver_s_total": cost[m]["solver_s"], "wall_s_total": cost[m]["wall_s"],
               "solver_s_per_episode": cost[m]["solver_s"] / max(1, cost[m]["episodes"])}
        if curve:
            L = max(len(v["q_curve"]) for v in fam_stats.values())
            res["q_curve"] = [sum(v["q_curve"][min(j, len(v["q_curve"]) - 1)] for v in fam_stats.values()) / nf
                              for j in range(L)]
            res["S_curve"] = [None] + [s_at(res["q_curve"], P) for P in range(1, L)]
        out[m] = res
    for m, pids in failed.items():
        if m not in out:
            out[m] = {"families": {}, "per_problem": {}, "n_failed_episodes": len(pids),
                      "failed_problems": pids, "S_B": None, "S_20": None,
                      "feasible_rate_B": None, "feasible_rate_20": None}
    return out


def _se(xs: List[float]) -> Optional[float]:
    if len(xs) < 2:
        return None
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1) / len(xs))
