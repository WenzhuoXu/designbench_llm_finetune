"""Shared pieces of the trained families T1-T4 on the harness interface
(dopt.env.DesignEnv): bundle-atomic apply with a whole-design check, a timed
solve that turns solver errors into failure results, and the spec_v1 §2
problem record in the harness's format.

apply() rules (cold-start format v1): an edit writes its values exactly or
is refused; nothing is clipped, snapped or normalised. A no-op edit returns
a design whose key equals the parent's (the harness counts it as a revisit).
"""

from __future__ import annotations

import copy
import hashlib
import math
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

from ..env import Bundle, ConstraintValue, DesignEnv, Edit, Result, canonical_json

DEFAULT_THINK_BUDGET = 8000       # spec_v1 §10 default; the harness may override
MISSING = 1.0e9                   # value written for a quantity the solver could not produce


def constraint(name: str, op: str, value: Optional[float], limit: float, units: str = "") -> ConstraintValue:
    """ConstraintValue with a finite stand-in when the solver produced no
    value (the margin is then strongly negative; diagnostics say why)."""
    if value is None or not math.isfinite(float(value)):
        # same margin the harness gives a non-finite value (ConstraintValue.make: -1e6)
        return ConstraintValue(name, op, -MISSING if op == ">=" else MISSING, float(limit), -1e6, units)
    return ConstraintValue.make(name, op, float(value), float(limit), units)


def measured(c: ConstraintValue) -> bool:
    return abs(c.value) < MISSING


class FamilyEnv(DesignEnv):
    """Base for T1-T4. Subclasses implement load(), grammar(), apply_edit()
    (in place on the copy it receives; return (design, None) or (None, why)),
    check_design(), _solve(), render(), describe(), legal_edits(),
    vector_space(), to_vector(), from_vector()."""

    family = "base"
    solver: Dict[str, Any] = {}

    # identity ------------------------------------------------------------
    def load(self, problem: dict) -> None:
        self.problem = problem
        static = {k: problem.get(k) for k in ("problem_id", "family", "spec")}
        self._fp = hashlib.sha256(canonical_json(static).encode()).hexdigest()[:16]

    def key(self, design: Any) -> str:
        # the design holds the editable state; the problem's static spec is
        # part of the solver input, so its fingerprint is part of the key
        return hashlib.sha256((self._fp + "|" + canonical_json(design)).encode()).hexdigest()[:24]

    def solver_id(self) -> dict:
        return dict(self.solver)

    # apply -----------------------------------------------------------------
    def check_design(self, design: Any) -> Optional[str]:
        return None

    def apply(self, design: Any, action) -> Tuple[Optional[Any], Optional[str]]:
        edits = [action] if isinstance(action, Edit) else list(action.edits)
        if not edits:
            return None, "empty bundle"
        d, states, ok = copy.deepcopy(design), [], True
        for i, e in enumerate(edits):
            nd, why = self.apply_edit(copy.deepcopy(d), e)
            if nd is None:
                ok = False
                states.append(f"[{i + 1}] {e.text()}: refused ({why})")
                if isinstance(action, Edit):
                    return None, why
            else:
                d = nd
                states.append(f"[{i + 1}] {e.text()}: applicable")
        if not ok:
            return None, "bundle refused as a whole; " + "; ".join(states)
        why = self.check_design(d)
        if why:
            if isinstance(action, Edit):
                return None, why
            return None, "bundle refused as a whole; " + "; ".join(states) + f"; resulting design: refused ({why})"
        return d, None

    # solve -----------------------------------------------------------------
    def solve(self, design: Any) -> Result:
        t0 = time.perf_counter()
        why = self.check_design(design)
        if why:
            res = self.failure_result(f"invalid design: {why}")
        else:
            try:
                res = self._solve(design)
            except Exception as e:  # the call still counts
                res = self.failure_result(f"solver error: {type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}")
                res.diagnostics["traceback"] = traceback.format_exc(limit=3)
        res.solver_seconds = time.perf_counter() - t0
        return res

    def failure_result(self, reason: str, objective: Optional[float] = None,
                       native: Optional[dict] = None) -> Result:
        cons = [constraint(c["name"], c["op"], None, c["limit"], c.get("units", ""))
                for c in self.problem.get("constraints", [])]
        return Result(objective, cons, False, {"native": native or {}}, reason, 0.0)

    def _solve(self, design: Any) -> Result:
        raise NotImplementedError


def reading(env: DesignEnv, res: Result) -> dict:
    return {"result": res.to_json(), "text": env.render(res)}


def witness_entry(env: DesignEnv, design: dict, how: str) -> Dict[str, Any]:
    res = env.solve(design)
    return {"objective": res.objective, "design": design, "feasible": res.feasible,
            "worst": res.worst()[1], "construction": how, "key": env.key(design)}


def make_record(env: DesignEnv, *, problem_id: str, family: str, split: str,
                group_id: str, source: Dict[str, Any], generator: Dict[str, Any],
                spec: Dict[str, Any], brief_text: str, design0: dict,
                objective: Dict[str, Any], constraints: List[Dict[str, Any]],
                validity_envelope: Dict[str, Any], budget_B: int,
                witnesses: Dict[str, Dict[str, Any]],
                scenario_seed: Optional[int] = None,
                prior_evals: Optional[List[Dict[str, Any]]] = None,
                extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """env must already be loaded with the static part (static_problem)."""
    t0 = time.perf_counter()
    r0 = env.solve(design0)
    rec = {
        "problem_id": problem_id,
        "family": family,
        "split": split,
        "group_id": group_id,
        "source": source,
        "generator": generator,
        "solver": env.solver_id(),
        "scenario_seed": scenario_seed,
        "brief_text": brief_text,
        "grammar_id": "%s/v2" % family,
        "spec": spec,
        "design0": design0,
        "design0_key": env.key(design0),
        "reading0": reading(env, r0),
        "prior_evals": prior_evals or [],
        "objective": objective,
        "constraints": constraints,
        "validity_envelope": validity_envelope,
        "budget_B": int(budget_B),
        "think_budget_tokens": DEFAULT_THINK_BUDGET,
        "witnesses_private": witnesses,
        "solve_seconds_design0": r0.solver_seconds,
        "record_seconds": time.perf_counter() - t0,
    }
    if extra:
        rec.update(extra)
    return rec


def static_problem(problem_id: str, family: str, spec: dict, solver: dict,
                   objective: dict, constraints: list) -> dict:
    return {"problem_id": problem_id, "family": family, "spec": spec, "solver": solver,
            "objective": objective, "constraints": constraints}


def seed_for(family: str, index: int, base: int = 20261202) -> int:
    h = hashlib.sha256(("%s|%d|%d" % (family, index, base)).encode()).hexdigest()
    return int(h[:8], 16)


def num(v: Any, sig: int = 4) -> str:
    if v is None:
        return "-"
    v = float(v)
    if not math.isfinite(v) or abs(v) >= MISSING:
        return "n/a"
    if v == 0:
        return "0"
    return ("%." + str(sig) + "g") % v
