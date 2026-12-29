"""diag1 (review 12-29, Job 1; JOB1_SPEC_final.md section 2A): tlc_level.py with the Ts line of an infeasible T1pub design changed. Harness worker.

  s_Ts = (s_settle + s_Ts_inst) / 2, the mean of the installed line score over sor.py's two settling requirements
     s_settle    1 for a design with a settling value, else min(1, .01 / late_err)     (.01 = the settling rule's band, late_err <= .01)
     s_Ts_inst   1 / (1 + max(0, -m_Ts)) for a design with a settling value, else 0    (tlc_level.py's score)
     0 when the design has no transient result (no settling value and no late_err)
  late_err: the largest |vout / v - 1| over the last 50 us of each half period, a native metric of the training stack; never printed.
Every other line, p = the mean over the lines, and the level of a feasible design are tlc_level.py's; T1s is unchanged.
"""
from __future__ import annotations

from typing import Dict, Tuple

from dopt_rl import tlc_level as TL
from dopt_rl.reward import Step, reward_fn

D0 = 0.01
UNSETTLED = -1e5                 # dopt/families/common.py: margin -1e6 for a reading the solver did not produce


def _late(res):
    return (((res.diagnostics or {}).get("native") or {}).get("metrics") or {}).get("late_err")


def ts_score(problem: dict, res) -> float:
    m = TL.margins(problem, res)["Ts"]
    if m > UNSETTLED:
        return 0.5 * (1.0 + 1.0 / (1.0 + max(0.0, -m)))
    e = _late(res)
    return 0.0 if e is None else 0.5 * min(1.0, D0 / max(float(e), 1e-12))


def level(problem: dict, res) -> Tuple[float, float, bool, Dict[str, float]]:
    L, p, feas, s = TL.level(problem, res)
    if feas or str(problem.get("family")) != "T1pub":
        return L, p, feas, s
    s = dict(s, Ts=ts_score(problem, res))
    p = sum(s.values()) / len(s)
    return TL.Q_FEAS * (p - 1.0), p, False, s


def record(ep, outcome: dict) -> dict:
    """tlc_level.record with this module's level."""
    nid = outcome.get("node")
    if nid is None or outcome.get("kind") not in TL.NEW:
        return {"valued": False}
    n = ep.nodes[int(nid)]
    L, p, feas, s = level(ep.problem, n.result)
    e = _late(n.result)                                     # rides in "s", which only the record reads
    return {"valued": True, "L": float(L), "p": float(p), "feas": bool(feas),
            "s": dict({k: round(v, 5) for k, v in s.items()}, **({} if e is None else {"late_err": round(float(e), 6)})),
            "obj": None if n.result.objective is None else float(n.result.objective),
            "failure": None if not n.result.failure else str(n.result.failure)[:120]}


@reward_fn("diag1", needs_scale=False)
def reward_diag1(x: Step) -> Tuple[float, float]:
    t = record(x.ep, x.outcome)
    return (float(t["L"]) if t["valued"] else 0.0), 0.0
