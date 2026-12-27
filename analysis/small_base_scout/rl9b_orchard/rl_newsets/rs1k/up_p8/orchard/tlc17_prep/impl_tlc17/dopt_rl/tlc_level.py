"""tlc17 (path stage 17, 12-27; STAGE17_ORDER.md "Level of a design"): the level L(d) of the design a reply produced. Runs in the harness worker
(bundle python); harness quantities only.

  line score s   SLIC's published per-specification score (arXiv 2611.13452 App. C.1 Eq. 3; circuitop/rewards.py compute_performance_score):
                 achieved-to-target ratio in the passing direction, clipped to [0, 1]; 1 on a met line, 0 on a reading the solver did not
                 produce (no settling included). A line stated in dB is compared as the amplitude ratio 10^(-|v - limit| / 20), the form of
                 SLIC's own gain score.
  p(d)           mean of s over the problem's limit lines (the limits as the constraint list states them)
  infeasible     L = Q_FEAS (p - 1)
  feasible       T1pub: L = q_join(problem, objective) (t1tree.py, q_table_fcr1.json; Q_FEAS for a circuit without levels)
                 T1s:   L = Q_FEAS + (1 - Q_FEAS) x mean normalised slack, SLIC's success bonus (rewards.py success_secondary_term: slack
                 against the published targets, tolerance 5 %, cap 1; phase margin: closeness to the window's centre)
  T1s gate       a gain that is not positive leaves gain, bandwidth and phase margin at 0, a flatness above 6 dB too (t1s_env.verdict leaves the
                 gated readings out); the power line keeps its ratio
A reply that is refused, malformed or unfinished has no design and no level. A revisit has the level of the design it returns to.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from dopt.families.common import MISSING

from dopt_rl.reward import Step, reward_fn

Q_FEAS = 0.5                   # dopt/score.py
TOL = 0.05                     # t1s_env.TOL
SLACK_CAP = 1.0                # rewards.py success_slack_cap default


def line_score(value, limit: float, op: str, units: str, margin: float) -> float:
    if margin >= 0.0:
        return 1.0
    v = float(value)
    if not math.isfinite(v) or abs(v) >= MISSING or margin <= -1e6:
        return 0.0
    lim = float(limit)
    if str(units).strip() == "dB":
        s = 10.0 ** (-abs(v - lim) / 20.0)
    elif op == ">=":
        s = v / lim if lim > 0.0 else 0.0
    else:
        s = lim / v if v > 0.0 else 0.0
    return min(1.0, max(0.0, s))


def scores(problem: dict, res) -> Dict[str, float]:
    out = {str(c["name"]): 0.0 for c in problem["constraints"]}
    for c in list(res.constraints or []):
        if str(c.name) in out:
            out[str(c.name)] = line_score(c.value, c.limit, c.op, c.units, float(c.margin))
    return out


def _gated(problem: dict, res, s: Dict[str, float]) -> Dict[str, float]:
    """T1s: the gate zeroes gain, bandwidth and phase margin (the environment leaves a gated line unread; the gain line itself is still read at a
    non-positive gain). The power line is not gated: its ratio comes from the measured power of a valid simulation."""
    nat = (res.diagnostics or {}).get("native") or {}
    v, valid = nat.get("values") or {}, bool((nat.get("eval") or {}).get("valid"))
    g = v.get("gain_dB")
    if g is not None and math.isfinite(float(g)) and float(g) > 0.0 and valid:
        return s
    out = {k: 0.0 for k in s}
    pw = v.get("power_uW")
    if valid and pw is not None:
        lim = next(float(c["limit"]) for c in problem["constraints"] if c["name"] == "power_uW")
        out["power_uW"] = line_score(pw, lim, "<=", "uW", lim - float(pw))
    return out


def t1s_slack(problem: dict, res) -> float:
    t = {str(c["name"]): float(c["target"]) for c in problem["constraints"]}
    v = ((res.diagnostics or {}).get("native") or {}).get("values") or {}

    def z(raw: float) -> float:
        return min(1.0, max(0.0, (raw + TOL) / (SLACK_CAP + TOL)))

    terms = [z((float(v["gain_dB"]) - t["gain_dB"]) / abs(t["gain_dB"])),
             z((float(v["bandwidth_MHz"]) - t["bandwidth_MHz"]) / t["bandwidth_MHz"]),
             z((t["power_uW"] - float(v["power_uW"])) / t["power_uW"])]
    pm = v.get("phase_margin_deg")
    if pm is None:                                            # stable, no 0 dB crossing
        terms.append(1.0)
    else:
        lo, hi = t["phase_margin_deg"], t["phase_margin_deg_max"]
        terms.append(min(1.0, max(0.0, 1.0 - abs(float(pm) - 0.5 * (lo + hi)) / (0.5 * (hi - lo) * (1.0 + TOL)))))
    return sum(terms) / len(terms)


def level(problem: dict, res) -> Tuple[float, float, bool, Dict[str, float]]:
    """(L, p, feasible, line scores) of one solved design."""
    t1s = str(problem.get("family")) == "T1s"
    s = scores(problem, res)
    if t1s:
        s = _gated(problem, res, s)
    p = sum(s.values()) / len(s)
    if bool(res.feasible) and res.objective is not None and not res.failure:
        if t1s:
            return Q_FEAS + (1.0 - Q_FEAS) * t1s_slack(problem, res), 1.0, True, s
        from dopt_rl.t1tree import q_join
        return float(q_join(problem, float(res.objective))), 1.0, True, s
    return Q_FEAS * (p - 1.0), p, False, s


def record(ep, outcome: dict) -> dict:
    """The level record of one decision (op step's "tlc"): valued False when the reply produced no design."""
    nid = outcome.get("node")
    if nid is None or outcome.get("kind") not in ("solve", "divergence", "archive", "revisit"):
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
