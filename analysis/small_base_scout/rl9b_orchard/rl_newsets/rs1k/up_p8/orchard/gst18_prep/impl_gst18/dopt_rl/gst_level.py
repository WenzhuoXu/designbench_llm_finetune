"""gst18 (path stage 18, 12-29; STAGE18_ORDER.md "Level"): tlc_level.py with one line score changed. Runs in the harness worker.

  Ts line of a T1pub design with no settling value:   s_Ts = (limit_Ts / T_end) min(1, d0 / e)
     T_end  200 us: the settling rule reads each edge over the 200 us half period of the input step (deck: tran 2n 4.01e-4, step up at 1 us, back at
            201 us), so no later settling time can be reported
     d0     0.01, the settling rule's band (lab27/t1ope/stack agfeas/obj/sor.py)
     e      the largest |vout / v - 1| over the last 50 us of each half period (151-201 us, v = .5 V; 351-401 us, v = .3 V), stored by the training
            stack as native metrics "late_err"; never printed
  A design that settles exactly at T_end scores limit_Ts / T_end by the installed form, the value this one takes at e = d0.
  Every other line, p, and the level of a feasible design are tlc_level.py's. A design without a transient result keeps 0 on the line.
"""
from __future__ import annotations

from typing import Dict, Tuple

from dopt_rl import tlc_level as TL
from dopt_rl.reward import Step, reward_fn

T_END_US = 200.0
D0 = 0.01


def ts_score(problem: dict, res):
    """The Ts line's score for a design without a settling value, else None (the installed form applies)."""
    if str(problem.get("family")) != "T1pub":
        return None
    M = ((res.diagnostics or {}).get("native") or {}).get("metrics") or {}
    if TL.margins(problem, res)["Ts"] > -1e5 or M.get("late_err") is None:       # -1e6: no settling value (dopt families/common.py)
        return None
    lim = next(float(c["limit"]) for c in problem["constraints"] if c["name"] == "Ts")
    return lim / T_END_US * min(1.0, D0 / max(float(M["late_err"]), 1e-12))


def level(problem: dict, res) -> Tuple[float, float, bool, Dict[str, float]]:
    L, p, feas, s = TL.level(problem, res)
    t = None if feas else ts_score(problem, res)
    if t is None:
        return L, p, feas, s
    s = dict(s, Ts=t)
    p = sum(s.values()) / len(s)
    return TL.Q_FEAS * (p - 1.0), p, False, s


def record(ep, outcome: dict) -> dict:
    """tlc_level.record with this module's level."""
    nid = outcome.get("node")
    if nid is None or outcome.get("kind") not in TL.NEW:
        return {"valued": False}
    n = ep.nodes[int(nid)]
    L, p, feas, s = level(ep.problem, n.result)
    M = ((n.result.diagnostics or {}).get("native") or {}).get("metrics") or {}
    return {"valued": True, "L": float(L), "p": float(p), "feas": bool(feas), "s": {k: round(v, 5) for k, v in s.items()}, "late_err": M.get("late_err"),
            "obj": None if n.result.objective is None else float(n.result.objective),
            "failure": None if not n.result.failure else str(n.result.failure)[:120]}


@reward_fn("gst18", needs_scale=False)
def reward_gst18(x: Step) -> Tuple[float, float]:
    t = record(x.ep, x.outcome)
    return (float(t["L"]) if t["valued"] else 0.0), 0.0
