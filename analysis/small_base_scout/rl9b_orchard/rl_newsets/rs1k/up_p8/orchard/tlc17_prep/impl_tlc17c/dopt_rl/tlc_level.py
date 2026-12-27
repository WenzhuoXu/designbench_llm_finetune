"""tlc17b (path stage 17, 12-27; STAGE17_ORDER.md "Level of a reply", as amended 05:50): the level L(d) of the design a reply produced. Runs in the
harness worker (bundle python); harness quantities only.

  line score s   1 / (1 + max(0, -m)), m = the installed margin of the limit line (dopt/env.py ConstraintValue.margin: signed, relative to |limit|,
                 at least 0 when the line is met, -1e6 for a reading the solver did not produce); a line the result does not carry scores 0
  p(d)           mean of s over the problem's limit lines
  infeasible     L = Q_FEAS (p - 1)
  feasible       T1pub: L = q_join(problem, objective) (t1tree.py, q_table_fcr1.json; Q_FEAS for a circuit without levels)
                 T1s:   L = Q_FEAS + (1 - Q_FEAS) x mean over the lines of min(1, m)   (installed lines, SLIC's toleranced limits)
A reply without a new simulated design (refused, malformed, unfinished, revisit) has no record here; the trainer pays it, and a budget-ended reply,
the floor -Q_FEAS.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

from dopt_rl.reward import Step, reward_fn

Q_FEAS = 0.5                   # dopt/score.py
NEW = frozenset({"solve", "divergence", "archive"})


def margins(problem: dict, res) -> Dict[str, float]:
    out = {str(c["name"]): -math.inf for c in problem["constraints"]}
    for c in list(res.constraints or []):
        if str(c.name) in out:
            m = float(c.margin)
            out[str(c.name)] = m if math.isfinite(m) else -math.inf
    return out


def level(problem: dict, res) -> Tuple[float, float, bool, Dict[str, float]]:
    """(L, p, feasible, line scores) of one simulated design."""
    m = margins(problem, res)
    s = {k: 1.0 / (1.0 + max(0.0, -v)) for k, v in m.items()}
    p = sum(s.values()) / len(s)
    if bool(res.feasible) and res.objective is not None and not res.failure:
        if str(problem.get("family")) == "T1s":
            return Q_FEAS + (1.0 - Q_FEAS) * sum(min(1.0, v) for v in m.values()) / len(m), 1.0, True, s
        from dopt_rl.t1tree import q_join
        return float(q_join(problem, float(res.objective))), 1.0, True, s
    return Q_FEAS * (p - 1.0), p, False, s


def record(ep, outcome: dict) -> dict:
    """The level record of one decision (op step's "tlc"): valued False when the reply produced no new simulated design."""
    nid = outcome.get("node")
    if nid is None or outcome.get("kind") not in NEW:
        return {"valued": False}
    n = ep.nodes[int(nid)]
    L, p, feas, s = level(ep.problem, n.result)
    return {"valued": True, "L": float(L), "p": float(p), "feas": bool(feas), "s": {k: round(v, 5) for k, v in s.items()},
            "obj": None if n.result.objective is None else float(n.result.objective),
            "failure": None if not n.result.failure else str(n.result.failure)[:120]}


@reward_fn("tlc17", needs_scale=False)
def reward_tlc17(x: Step) -> Tuple[float, float]:
    """The trained quantity is the level record; the per-call reward field only mirrors it."""
    t = record(x.ep, x.outcome)
    return (float(t["L"]) if t["valued"] else 0.0), 0.0
