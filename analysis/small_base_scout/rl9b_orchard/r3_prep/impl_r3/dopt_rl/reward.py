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
  phase0 = repair   L = -C_P * V while infeasible; once feasible (r3, coordinator 12-07 12:55, item 3)
                      L = max(REPAIR_FLOOR, C_F + C_O * sgn * (f - f_ref) / s_P)
                    f = objective of the incumbent, sgn = -1 for min / +1 for max, f_ref = objective_ref(problem):
                    the supplied objective s_P is taken from (design #0's, else the first prior evaluation's), 0
                    when s_P is the family unit. A feasible design as good as the reference earns C_F (run2's
                    flat level); the objective moves it by C_O per s_P. The floor keeps every feasible level at or
                    above 0, so above every infeasible level (-C_P * V < 0): the score's order (dopt/score.py:
                    q = 0 infeasible, q >= Q_FEAS = 0.5 feasible) is never inverted between two siblings.
                    r3: the continuation no longer ends at its first feasible design (harness_worker.py); it runs
                    to k calls like an improve-origin one, and calls after feasibility earn L(after) - L(before) =
                    C_O * gain / s_P above the floor, the improve-phase rule.
                    (run2: L = C_F once feasible and the continuation ended there.)
  phase0 = improve  L = C_O * (objective of the incumbent, signed by direction) / s_P.
                    s_P is fixed per problem (objective_scale), so the same physical gain earns the
                    same reward at every prefix of a problem.
  r_j = L(after) - L(before) >= 0 (with the floor at 0, the call that first reaches feasibility earns
  C_P * V_before + max(0, C_F + C_O * sgn * (f - f_ref) / s_P) >= C_P * V_before). A continuation's return
  telescopes to L(end) - L(start), so no path to a final design (for example bloat, then trim) earns more
  than the direct path to it. Under sibling centring the per-problem terms C_F, C_O * sgn * f_ref / s_P and
  L(start) cancel between siblings of one prefix that end in the same phase; between a sibling that ends
  feasible and one that does not, the reference f_ref is what keeps the feasibility bonus at C_F (without it,
  sgn * f / s_P is about -1 for a min objective, s_P = |f(design #0)|, and would erase C_F).

u_j (own row only, never propagated into returns): -KAPPA for refused / malformed / unfinished,
else 0. A solver failure ("divergence") is a valid action whose solve failed: the score treats it
as a call that did not improve (dopt/score.py), and so does the reward (r = 0, u = 0).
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
REPAIR_FLOOR = 0.0   # r3: lowest level of a feasible held state in a repair-origin continuation (above -C_P * V)
M_CAP = 1.0e3    # per-constraint cap before log1p: maps the -1e6 sentinel to log1p(1e3) = 6.91,
                 # above every finite margin in samples_v3 (worst: -14.46, T1_ldo_folded_cascode_0006)
INVALID = frozenset({"refused", "malformed", "unfinished"})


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


def objective_ref(problem: dict) -> float:
    """r3: reference objective f_ref of a problem = the supplied objective objective_scale takes s_P from
    (design #0's, else the first supplied prior evaluation with a finite nonzero objective); 0 when s_P is the
    family unit (no such objective is supplied: every T4 repair start, a bare board whose design #0 costs 0)."""
    cands = [problem.get("reading0")] + [e.get("reading") for e in (problem.get("prior_evals") or [])]
    for rd in cands:
        f = ((rd or {}).get("result") or {}).get("objective")
        if f is not None and math.isfinite(f) and f != 0.0:
            return float(f)
    return 0.0


def feasible_level(objective: float, direction: str, scale: float, ref: float) -> float:
    """r3: level of a feasible held state in a repair-origin continuation (module docstring)."""
    sgn = -1.0 if direction == "min" else 1.0
    return max(REPAIR_FLOOR, C_F + C_O * sgn * (float(objective) - float(ref)) / scale)


def call_reward(before: HeldState, after: HeldState, kind: str, direction: str, scale: float,
                phase0: str, ref: Optional[float] = None) -> Tuple[float, float]:
    """(r_j, u_j) for one decision. A free revisit leaves the held state unchanged: r = 0, u = 0.
    ref = None: run2's rule (flat C_F once feasible). ref = f_ref (r3): the feasible level of a repair-origin
    continuation credits the incumbent's objective (feasible_level)."""
    u = -KAPPA if kind in INVALID else 0.0
    if not before.feasible:
        if after.feasible:
            r = C_P * before.value + (C_F if ref is None else feasible_level(after.value, direction, scale, ref))
        else:
            r = C_P * max(0.0, before.value - after.value)
    elif phase0 == "repair":
        if ref is None:
            r = 0.0      # run2: not reached, a repair-origin continuation ended at its first feasible design
        else:            # r3: the incumbent only improves, so this is C_O * gain / s_P above the floor
            r = (feasible_level(after.value, direction, scale, ref)
                 - feasible_level(before.value, direction, scale, ref))
    else:
        gain = (before.value - after.value) if direction == "min" else (after.value - before.value)
        r = C_O * max(0.0, gain) / scale
    return float(r), float(u)


def session_returns(rs: List[float], cs: List[int], gamma: float) -> Tuple[float, float]:
    """(total G, discounted R) of one continuation; cs[j] = counted calls made before decision j."""
    return float(sum(rs)), float(sum(gamma ** c * x for c, x in zip(cs, rs)))
