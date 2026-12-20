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

imp1 (path stage 5, 12-16; the ONLY change against rs1k's reward.py 4a42cede): the reward of a cell (family | phase of
the start) is chosen BY NAME in the config (configs/b1_9b.yaml data.dopt_cell_reward; pool.py stamps the name on every
drawn start as extra_info["reward_fn"], harness_worker.py looks it up here with get_reward and calls it once per
decision with a Step). The registry REWARD_FNS:
  log_ratio   (first entry; the config's value for T1pub|improve and T2pub|improve) the log ratio of the feasible
              incumbent's objective, in place of the scaled gain:
                    r_j = ln(FOM_after / FOM_before) on T1pub (direction max, FOM = FOML + FOMS),
                    r_j = ln(CD_before / CD_after)   on T2pub (direction min),
              read from the same held state as every other cell (held_state: Episode.incumbent, the best feasible
              design held). The incumbent only changes to a better feasible design, so r_j >= 0; an unchanged
              incumbent (an infeasible, failed, worse, refused, malformed or unfinished call) pays 0; the return of
              a window telescopes to ln(objective at its end / objective at its start). u_j = -KAPPA on refused /
              malformed / unfinished rows. No scale enters. A non-positive or non-finite objective on either side
              has no log ratio and pays 0 (the pool builders take no improve start with such an incumbent).
  rs1k        call_reward below, rs1k's function unchanged (the config's value for every repair cell).
A further definition = one more function under @reward_fn("<name>") and that name in the config; a Step carries the
held state before / after the decision and at the window's start, the counted calls of the window before / after,
the window length, whether the decision is the window's last, the decision's outcome record and the episode.
s_P is 1 in the improve cells of the family ids in LOG_IMPROVE (T1pub, T2pub), whatever the physical scale rule gives
or fails to give (improve_scale): in the pool build (pool.py), the pool assembly (scripts/make_pool_rs1.py), the
learner entries (pool.py _admit) and the rollout (harness_worker.py).

imp1 reward as installed (coordinator 12-16 01:40, items 1-3 and 5; item 4, the hand-off, dropped by the owner 12-16
05:40): the config names "lsv1" for T1pub|improve and "rs1k" for every repair cell; log_ratio stays in the registry and
is named by no cell. No T2pub cell is drawn (configs/b1_9b.yaml), so LOG_IMPROVE's T2pub entry is never read.
  lsv1        r_j = H(c_after, d_after) - H(c_before, d_before),  H(c, d) = [0.3 + 0.7 (41 - c) / 40] V(d)
              c = ABSOLUTE counted calls of the episode (ep.calls before / after the decision), d = the raw-feasible
              incumbent on each side (Episode.incumbent, the node itself), V(d) = max(0, L(d) - L(d0)) / s with L the
              training-only local search, d0 the episode's first raw-feasible design and s the frozen per-circuit scale
              (dopt_rl/lsearch.py V, H, value, s_table). An unchanged incumbent across a counted call pays
              (w(c + 1) - w(c)) V(d) = -0.0175 V(d); a refused / malformed / unfinished reply (no call, no new design)
              pays r = 0 and u = -KAPPA. gamma = 1 for these rows (data.dopt_cell_gamma; agent_loop.py, adv.py,
              trainer.py). Repair cells: rs1k = call_reward unchanged.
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
LOG_IMPROVE = frozenset({"T1pub", "T2pub"})   # imp1: family ids whose improve cell runs with s_P = 1
S_P_LOG = 1.0


def log_improve(family_id: Optional[str], phase: str) -> bool:
    """imp1: True for an improve-origin start of a family in LOG_IMPROVE."""
    return str(phase) == "improve" and family_id in LOG_IMPROVE


def improve_scale(family_id: Optional[str], phase: str, s_P: Optional[float]) -> Optional[float]:
    """imp1: the s_P of a pool entry / session: 1 in the improve cells of LOG_IMPROVE whatever the physical scale
    rule gives (or fails to give), the given value everywhere else."""
    return S_P_LOG if log_improve(family_id, phase) else s_P


def log_gain(before: float, after: float, direction: str) -> float:
    """imp1: ln(after / before) for direction max, ln(before / after) for min; 0 when the value is unchanged or when
    either value is non-positive or non-finite. Never negative (the incumbent only changes to a better design)."""
    b, a = float(before), float(after)
    if not (math.isfinite(b) and math.isfinite(a) and b > 0.0 and a > 0.0) or a == b:
        return 0.0
    return max(0.0, math.log(b / a) if direction == "min" else math.log(a / b))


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


def call_reward(before: HeldState, after: HeldState, kind: str, direction: str, scale: float,
                phase0: str) -> Tuple[float, float]:
    """(r_j, u_j) for one decision. A free revisit leaves the held state unchanged: r = 0, u = 0."""
    u = -KAPPA if kind in INVALID else 0.0
    if not before.feasible:
        if after.feasible:
            r = C_P * before.value + C_F
        else:
            r = C_P * max(0.0, before.value - after.value)
    elif phase0 == "repair":
        r = 0.0          # not reached: a repair-origin continuation ends at its first feasible design
    else:
        gain = (before.value - after.value) if direction == "min" else (after.value - before.value)
        r = C_O * max(0.0, gain) / scale
    return float(r), float(u)


# ── imp1: the reward registry (one function per name; the cell's name comes from the config) ──────────────────────

@dataclass(frozen=True)
class Step:
    """One decision of a window, as harness_worker.op_step hands it to the cell's reward function."""
    before: HeldState    # held state before the decision
    after: HeldState     # held state after it
    start: HeldState     # held state at the window's start (the stored state of the drawn start)
    kind: str            # outcome kind of the decision (INVALID: refused / malformed / unfinished)
    direction: str       # "min" | "max" of the problem's objective
    scale: float         # s_P of the session (nan when the entry has none; 1 in the LOG_IMPROVE improve cells)
    phase0: str          # phase of the start: "repair" | "improve"
    c_before: int        # counted calls of the window made before the decision
    c_after: int         # ... and after it
    window: int          # counted calls the window may hold (the cell's config value capped by the calls left)
    last: bool           # True when no further decision of the window follows
    outcome: Optional[dict] = None   # the decision's outcome record (kind, call, parent, action_text, ...)
    ep: object = None    # the session's dopt Episode after the decision (nodes, problem); read only
    node_before: object = None   # imp1 lsv1: the raw-feasible incumbent node before the decision (None: none held)
    node_after: object = None    # ... and after it
    calls_before: int = 0        # imp1 lsv1: ABSOLUTE counted calls of the episode before the decision
    calls_after: int = 0         # ... and after it


REWARD_FNS: Dict[str, Callable[[Step], Tuple[float, float]]] = {}
_NO_SCALE = set()        # names whose function never reads Step.scale


def reward_fn(name: str, needs_scale: bool = True):
    def deco(fn):
        assert name not in REWARD_FNS, name
        REWARD_FNS[name] = fn
        if not needs_scale:
            _NO_SCALE.add(name)
        return fn
    return deco


def get_reward(name: str) -> Callable[[Step], Tuple[float, float]]:
    if name not in REWARD_FNS:
        raise KeyError(f"reward function '{name}' is not in dopt_rl.reward.REWARD_FNS {sorted(REWARD_FNS)}")
    return REWARD_FNS[name]


def reward_needs_scale(name: str) -> bool:
    return name not in _NO_SCALE


@reward_fn("log_ratio", needs_scale=False)
def reward_log_ratio(x: Step) -> Tuple[float, float]:
    """ln(FOM_after / FOM_before) (direction max) / ln(CD_before / CD_after) (direction min) of the feasible
    incumbent; 0 when the incumbent is unchanged or either side holds none; u = -KAPPA on an invalid row."""
    u = -KAPPA if x.kind in INVALID else 0.0
    r = log_gain(x.before.value, x.after.value, x.direction) if (x.before.feasible and x.after.feasible) else 0.0
    return float(r), float(u)


@reward_fn("rs1k")
def reward_rs1k(x: Step) -> Tuple[float, float]:
    """rs1k's reward, unchanged: call_reward (violation terms before feasibility, the scaled gain after)."""
    return call_reward(x.before, x.after, x.kind, x.direction, x.scale, x.phase0)


@reward_fn("lsv1", needs_scale=False)
def reward_lsv1(x: Step) -> Tuple[float, float]:
    """imp1: H(c_after, d_after) - H(c_before, d_before) of the local-search value (dopt_rl/lsearch.py); u = -KAPPA on an
    invalid row. A side without a raw-feasible incumbent has H = 0 (not reached in an improve-origin window)."""
    from dopt_rl import lsearch            # imported here: the pool builders import this module without numpy / dopt
    u = -KAPPA if x.kind in INVALID else 0.0
    if x.kind in INVALID:
        return 0.0, float(u)               # no call, no new design: the held state and the call count are unchanged
    hb = lsearch.H(x.ep, x.node_before, int(x.calls_before)) if x.node_before is not None else 0.0
    ha = lsearch.H(x.ep, x.node_after, int(x.calls_after)) if x.node_after is not None else 0.0
    return float(ha - hb), float(u)


@reward_fn("fcr1x", needs_scale=False)
def reward_fcr1x(x: Step) -> Tuple[float, float]:
    """fcr1 (path stage 9, 12-20; STAGE9_GEMINI.md 3.3 C 2): the feasibility crossing of a repair-origin window and nothing
    else. r = w(c_feas) q_join(F(d_feas)) on the decision whose held state turns raw-feasible (the session ends there,
    harness_worker.py), with c_feas the absolute counted call of that design (S_40's arrival weight) and q_join the stage's
    frozen training-split record levels (t1tree.q_join, DOPT_T1P_QTABLE). q_join is dopt.score.q_of's own q, already
    Q_FEAS + (1 - Q_FEAS) f = 0.5 + 0.5 f with f in [0, 1] the position between the ordinary and the better level, so
    w q_join is the spec's w (0.5 + 0.5 f): S_40's per-call term, span 0.5 .. 1.0 (impl_fcr1b; impl_fcr1 wrote
    w (0.5 + 0.5 q_join), span .75 .. 1.0). r = 0 on every other decision (no violation shaping). u = -KAPPA on an
    invalid row (the trainer's advantage uses its own length / validity term)."""
    u = -KAPPA if x.kind in INVALID else 0.0
    if x.before.feasible or not x.after.feasible or x.node_after is None or x.ep is None:
        return 0.0, float(u)
    from dopt_rl import t1tree             # imported here: the pool builders import this module without numpy / dopt
    c = int(x.node_after.call)
    w = 0.3 + 0.7 * (41 - c) / 40.0        # dopt/score.py S_40 arrival weight (= pkval.call_weight)
    q = t1tree.q_join(x.ep.problem, float(x.node_after.result.objective))
    return float(w * q), float(u)                      # q = 0.5 + 0.5 f (score.q_of)


def session_returns(rs: List[float], cs: List[int], gamma: float) -> Tuple[float, float]:   # imp1: the cell's gamma
    """(total G, discounted R) of one continuation; cs[j] = counted calls made before decision j."""
    return float(sum(rs)), float(sum(gamma ** c * x for c, x in zip(cs, rs)))
