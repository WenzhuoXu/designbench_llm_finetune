"""B1 per-call reward from harness state (design_v2.md section 4).

Scope: method and data only.

Every quantity is a harness quantity. The private witnesses are never read (spec_v1 section 2:
"scoring only").
  margin      m = (limit - value)/|limit|, dopt's one fixed normalisation
              (dopt/env.py ConstraintValue.make); a non-finite reading has m = -1e6.
  violation   V(d) = sum_c log1p(min(max(0, -m_c), M_CAP)) for one design: one fixed transform of
              the printed margins, the same for every family (spec_v1 section 10). The total is not
              capped, so a start far from feasibility still earns for every repair step.
  held state  after the calls so far, supplied designs included (dopt/episode.py Episode.incumbent):
                feasible   -> objective of the incumbent
                infeasible -> min over held designs of V(d)   (non-increasing: the held set only grows)

The prefix's phase (phase0, fixed for the whole continuation) sets the level L of a held state:
  phase0 = repair   L = -C_P * V while infeasible, C_F once feasible.
                    The continuation ends at its first feasible design (agent_loop.py), so the
                    objective of that design is not credited here. The end state becomes an improve
                    prefix, where gains over it are.
  phase0 = improve  L = C_O * (objective of the incumbent, signed by direction) / s_P.
                    s_P is fixed per problem (objective_scale), so the same physical gain earns the
                    same reward at every prefix of a problem.
  r_j = L(after) - L(before) >= 0. A continuation's return telescopes to L(end) - L(start), so no
  path to a final design (for example bloat, then trim) earns more than the direct path to it.

u_j (own row only, never propagated into returns): -KAPPA for refused / malformed / unfinished,
else 0. A solver failure ("divergence") is a valid action whose solve failed: the score treats it
as a call that did not improve (dopt/score.py), and so does the reward (r = 0, u = 0).

cap3 (coordinator 12-09 08:20; PLAN_capstage_20261208.md "Stage 3 (cap3)" items (2), (3), (6)): per-cell utility mode.
call_reward takes the session's cell (<family_id>|<phase0>, harness_worker.py). UTILITY lists the cells whose improve
reward is not linear: T4|improve pays the incumbent's added cost in log units, the unit of the held-out T4 score
(dopt/score.py q_scale log), r = C_O ln[(C_before + LOG_OFFSET) / (C_after + LOG_OFFSET)] (min direction), with a one-cent
offset that defines the return at zero cost (C clamped at 0; recorded T4 costs are >= 0). Every other cell keeps the
linear gain / s_P above (T2 improve, T3 anchor starts, and every cell before cap3). The log return is still a difference of
a state utility, so a continuation's return telescopes to U(end) - U(start) as before.
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Tuple

C_P = 0.5        # per unit of violation V before feasibility
C_F = 0.5        # first feasible design in a repair-origin continuation (dopt/score.py Q_FEAS = 0.5)
C_O = 1.0        # objective gain of the incumbent, per unit of the problem's fixed scale s_P
KAPPA = 0.1      # validity term (SLIC App. C: -0.1 for invalid replies; GiGPO App. E.1: -0.1)
M_CAP = 1.0e3    # per-constraint cap before log1p: maps the -1e6 sentinel to log1p(1e3) = 6.91,
                 # above every finite margin in samples_v3 (worst: -14.46, T1_ldo_folded_cascode_0006)
INVALID = frozenset({"refused", "malformed", "unfinished"})
LOG_OFFSET = 0.01                 # cap3: one cent (T4 objective in USD)
UTILITY = {"T4|improve": "log"}   # cap3: per-cell utility of the improve reward; cells not listed: linear / s_P


def design_violation(result, n_constraints: int) -> float:
    """V(d) of one solver result (dopt.env.Result). A failed solve whose result carries no
    constraints counts every constraint of the problem at the cap."""
    cons = list(getattr(result, "constraints", None) or [])
    if not cons:
        return 0.0 if result.feasible else n_constraints * math.log1p(M_CAP)
    v = 0.0
    for c in cons:
        x = -float(c.margin)
        x = M_CAP if not math.isfinite(x) else min(max(0.0, x), M_CAP)
        v += math.log1p(x)
    return v


@dataclass(frozen=True)
class HeldState:
    feasible: bool
    value: float     # incumbent objective if feasible, else min over held designs of V(d)


def held_state(ep) -> HeldState:
    """State of the best design held after the calls so far (supplied ones included)."""
    inc = ep.incumbent()
    if inc is not None:
        return HeldState(True, float(inc.result.objective))
    n_c = len(ep.problem.get("constraints") or [])
    return HeldState(False, min(design_violation(n.result, n_c) for n in ep.nodes))


def family_units(problems: Iterable[dict], family_of: Callable[[str], str]) -> Dict[str, float]:
    """Per-family objective unit from supplied data, never from witnesses: the median |objective|
    of design #0 over the given (train-split) problems whose design #0 is feasible with a finite
    nonzero objective. On samples_v3 T4 this is about $34 (headroom starts, range 5.2-94)."""
    by: Dict[str, List[float]] = defaultdict(list)
    for p in problems:
        res = ((p.get("reading0") or {}).get("result") or {})
        f = res.get("objective")
        if res.get("feasible") and f is not None and math.isfinite(f) and f != 0.0:
            by[family_of(p["family"])].append(abs(float(f)))
    return {fam: float(statistics.median(v)) for fam, v in by.items() if v}


def objective_scale(problem: dict, family_unit: Optional[float]) -> float:
    """Fixed per-problem scale s_P: |objective of design #0|, else of the first supplied prior
    evaluation with a finite nonzero objective, else the family unit. The last case covers every
    T4 repair start: a bare board, spreaders None, cost 0 (families/t4_thermal/env.py), with
    prior_evals = [] in v4 (gemini_review_pilot1/response_v1.md:51)."""
    cands = [problem.get("reading0")] + [e.get("reading") for e in (problem.get("prior_evals") or [])]
    for rd in cands:
        f = ((rd or {}).get("result") or {}).get("objective")
        if f is not None and math.isfinite(f) and f != 0.0:
            return abs(float(f))
    if family_unit is None or not family_unit > 0.0:
        raise ValueError(f"{problem.get('problem_id')}: no supplied objective and no family unit")
    return float(family_unit)


def log_gain(before: float, after: float, direction: str) -> float:
    """cap3: ln[(C_before + LOG_OFFSET) / (C_after + LOG_OFFSET)] for a minimised cost (the inverse ratio if maximised);
    costs clamped at 0."""
    b, a = max(0.0, float(before)) + LOG_OFFSET, max(0.0, float(after)) + LOG_OFFSET
    return math.log(b / a) if direction == "min" else math.log(a / b)


def call_reward(before: HeldState, after: HeldState, kind: str, direction: str, scale: float,
                phase0: str, cell: Optional[str] = None) -> Tuple[float, float]:
    """(r_j, u_j) for one decision. A free revisit leaves the held state unchanged: r = 0, u = 0.
    cap3: `cell` selects the improve utility (UTILITY); None or an unlisted cell = linear gain / s_P."""
    u = -KAPPA if kind in INVALID else 0.0
    if not before.feasible:
        if after.feasible:
            r = C_P * before.value + C_F
        else:
            r = C_P * max(0.0, before.value - after.value)
    elif phase0 == "repair":
        r = 0.0          # not reached: a repair-origin continuation ends at its first feasible design
    elif UTILITY.get(cell) == "log":
        r = C_O * max(0.0, log_gain(before.value, after.value, direction))
    else:
        gain = (before.value - after.value) if direction == "min" else (after.value - before.value)
        r = C_O * max(0.0, gain) / scale
    return float(r), float(u)


def session_returns(rs: List[float], cs: List[int], gamma: float) -> Tuple[float, float]:
    """(total G, discounted R) of one continuation; cs[j] = counted calls made before decision j."""
    return float(sum(rs)), float(sum(gamma ** c * x for c, x in zip(cs, rs)))
