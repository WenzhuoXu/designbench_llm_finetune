"""Bookkeeping shared by the family generators: the problem record of
spec_v1.md section 2. Physics, verbs and printouts stay in each family."""

from __future__ import annotations

import hashlib
import time
from typing import Any, Dict, List, Optional

from ..env import DesignEnv, Result, canonical_json

DEFAULT_THINK_BUDGET = 16384      # per-call thinking tokens; the harness may override


def witness_entry(env: DesignEnv, design: dict, how: str) -> Dict[str, Any]:
    res = env.solve(design)
    return {"design": design, "objective": res.objective.get("value"),
            "feasible": res.feasible, "worst_margin": res.worst_margin(),
            "construction": how, "key": env.key(design)}


def make_record(env: DesignEnv, *, problem_id: str, family: str, split: str,
                group_id: str, source: Dict[str, Any], generator: Dict[str, Any],
                spec: Dict[str, Any], brief_text: str, design0: dict,
                objective: Dict[str, Any], constraints: List[Dict[str, Any]],
                validity_envelope: Dict[str, Any], budget_B: int,
                witnesses: Dict[str, Dict[str, Any]],
                scenario_seed: Optional[int] = None,
                prior_evals: Optional[List[Dict[str, Any]]] = None,
                extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """env must already be loaded with a record carrying problem_id / family /
    spec / solver / objective / constraints (the static part)."""
    t0 = time.perf_counter()
    r0 = env.solve(design0)
    rec = {
        "problem_id": problem_id,
        "family": family,
        "split": split,
        "group_id": group_id,
        "source": source,
        "generator": generator,
        "solver": env.solver_info(),
        "scenario_seed": scenario_seed,
        "brief_text": brief_text,
        "grammar_id": "%s/v1" % family,
        "grammar": [v.to_dict() for v in env.grammar()],
        "grammar_text": env.grammar_text(),
        "spec": spec,
        "design0": design0,
        "design0_key": env.key(design0),
        "design0_text": env.render_design(design0),
        "reading0": r0.to_dict(),
        "reading0_text": env.render(r0),
        "prior_evals": prior_evals or [],
        "objective": objective,
        "constraints": constraints,
        "validity_envelope": validity_envelope,
        "budget_B": int(budget_B),
        "think_budget_tokens": DEFAULT_THINK_BUDGET,
        "witnesses_private": witnesses,
        "solve_seconds_design0": r0.seconds,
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


def time_solves(env: DesignEnv, designs: List[dict]) -> Dict[str, float]:
    ts = []
    for d in designs:
        r = env.solve(d)
        ts.append(r.seconds)
    ts.sort()
    n = len(ts)
    return {"n": n, "mean_s": sum(ts) / n if n else 0.0,
            "median_s": ts[n // 2] if n else 0.0,
            "p90_s": ts[min(n - 1, int(0.9 * n))] if n else 0.0,
            "max_s": ts[-1] if n else 0.0}


def design_hash(d: dict) -> str:
    return hashlib.sha256(canonical_json(d).encode()).hexdigest()[:16]
