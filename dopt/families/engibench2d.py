"""EngiBench Beams2D / HeatConduction2D as harness families (held out, evaluation only).

A thin wrapper so `dopt.cli llm` drives the held-out simulators with the same Episode,
prompt and scoring as T1-T4. Everything physical (pin, solve, feasibility rule, region
edits, density map, brief) is the benchmark adapter `dopt.bench.engibench2d.env`
(session "Benchmark harnesses", branch claude/serene-feistel-67df37); this file only
maps it onto `dopt.env` types:

- design: the adapter's encoded form {"family", "rho": {dtype, shape, b64}} (JSON).
- grammar: the adapter's verbs with fixed arity (the harness parser has no optional or
  default arguments): ADD_MEMBER / ADD_CHANNEL take the value as their 6th argument,
  MATCH_VOLUME takes v explicitly.
- constraint: EngiOpt's |mean - target| < 0.01 written as
  `volume fraction deviation <= 0.01` (one relative-margin normalisation, spec_v1 §10);
  `feasible` is the adapter's (EngiBench check_constraints + values in [0, 1] + that rule).
- render(result): solver label, objective, volume fraction and its target, deviation,
  feasibility; describe(design) is the adapter's density map.

No training row may come from these families (spec_v1 §1, split heldout_sim).
"""

from __future__ import annotations

import math
import os
from typing import Any, List, Optional, Tuple

from ..env import ArgSpec, ConstraintValue, DesignEnv, Edit, Result, VerbSpec

VOL_TOL = 0.01
CONS_NAME = "volume fraction deviation"


def _adapter(family: str):
    from ..bench.engibench2d import env as E
    if family == "engibench_heatconduction2d":
        wd = os.environ.get("ENGIBENCH_WORKDIR") or None
        sif = os.environ.get("ENGIBENCH_SIF") or None
        return E.HeatConduction2DEnv(workdir=wd, sif_path=sif)
    return E.ENVS[family]()


class EngiBench2DEnv(DesignEnv):
    family = "engibench2d"

    def __init__(self, family: str):
        self.family = family
        self.A = _adapter(family)

    # spec §3 ---------------------------------------------------------------
    def load(self, problem: dict) -> None:
        self.problem = problem
        self.A.load(problem)

    def grammar(self) -> List[VerbSpec]:
        out = []
        W, H = float(self.A.width), float(self.A.height)
        for v in self.A.grammar():
            args = []
            for name, _typ, rng in v.args:
                lo, hi = None, None
                if name in ("x0", "x1", "cx"):
                    lo, hi = 0.0, W
                elif name in ("y0", "y1", "cy"):
                    lo, hi = 0.0, H
                elif name in ("rho", "a", "v", "t"):
                    lo, hi = 0.0, 1.0
                elif name == "factor":
                    lo, hi = 0.0, 10.0
                elif name == "radius" and v.name == "FILTER":
                    lo, hi = self.A.filter_range
                args.append(ArgSpec(name, "float", "", lo, hi, None, rng))
            doc = v.doc
            if v.name in ("ADD_MEMBER", "ADD_CHANNEL"):
                doc += " The last argument is required (1 = solid)."
            if v.name == "MATCH_VOLUME":
                doc = doc.replace(" (omitted: the target)", "") + f" The target is {self.A.target:.4f}."
            out.append(VerbSpec(v.name, tuple(args), doc))
        return out

    def apply_edit(self, design: Any, edit: Edit) -> Tuple[Optional[Any], Optional[str]]:
        from ..bench.engibench2d.env import _Refusal, decode_design, encode_design
        d = decode_design(design)
        try:
            rho = self.A._apply_one(d["rho"], edit.verb, [float(x) for x in edit.args], {})
        except (_Refusal, ValueError) as e:
            return None, str(e)
        return encode_design({"family": self.family, "rho": rho}), None

    def solve(self, design: Any) -> Result:
        from ..bench.engibench2d.env import decode_design
        r = self.A.solve(decode_design(design))
        return self.from_adapter(r.to_dict())

    def from_adapter(self, r: dict) -> Result:
        """Adapter Result dict (also the records' reading0) -> harness Result."""
        val = r["objective"]["value"]
        obj = float(val) if val is not None and math.isfinite(float(val)) else None
        c = r["constraints"][0]
        dev = abs(float(c["value"]) - float(c["limit"]))
        cons = [ConstraintValue.make(CONS_NAME, "<=", dev, VOL_TOL)]
        diag = dict(r.get("diagnostics") or {})
        diag.update({"volume_fraction": float(c["value"]), "volume_target": float(c["limit"])})
        return Result(obj, cons, bool(r["feasible"]) and obj is not None, diag, r.get("failure"),
                      float(diag.get("solver_seconds", 0.0)))

    def render(self, result: Result) -> str:
        d = result.diagnostics or {}
        o = "n/a" if result.objective is None else f"{result.objective:.6g}"
        lines = [self.A.solver_label,
                 f"  {self.A.objective_name}: {o}   (minimize)"]
        if "volume_fraction" in d:
            dev = result.constraints[0].value if result.constraints else float("nan")
            lines.append(f"  volume fraction (mean): {d['volume_fraction']:.4f}   target {d['volume_target']:.4f}"
                         f"   deviation {dev:.4f} (required <= {VOL_TOL})")
        if result.failure:
            lines.append(f"  solver failure: {result.failure}")
        lines.append(f"  feasible: {'yes' if result.feasible else 'no'}")
        return "\n".join(lines)

    def key(self, design: Any) -> str:
        from ..bench.engibench2d.env import decode_design
        return self.A.key(decode_design(design))

    # harness helpers ---------------------------------------------------------
    def describe(self, design: Any) -> str:
        from ..bench.engibench2d.env import decode_design
        return self.A.render_design(decode_design(design))


def Beams2D() -> EngiBench2DEnv:
    return EngiBench2DEnv("engibench_beams2d")


def HeatConduction2D() -> EngiBench2DEnv:
    return EngiBench2DEnv("engibench_heatconduction2d")


def to_harness_record(rec: dict, budget: int = 40, think: int = 8000) -> dict:
    """Benchmark record (dopt/bench/engibench2d/problems.py) -> harness record (spec_v1 §2 as
    the Episode reads it). reading0 is converted without a new solve."""
    env = EngiBench2DEnv(rec["family"])
    env.load(rec)
    res = env.from_adapter(rec["reading0"])
    out = dict(rec)
    # the benchmark records write 'minimize'; the harness (prompt OBJECTIVE line, incumbent, score) reads
    # 'min' / 'max' and treats anything else as maximisation
    d = {"minimize": "min", "min": "min", "maximize": "max", "max": "max"}[rec["objective"]["direction"]]
    out["objective"] = {**rec["objective"], "direction": d}
    out["reading0"] = {"result": res.to_json(), "text": env.render(res)}
    out["constraints"] = [{"name": CONS_NAME, "op": "<=", "limit": VOL_TOL, "units": ""}]
    out["budget_B"], out["think_budget_tokens"] = budget, think
    w = rec["witnesses_private"]
    out["witnesses_private"] = {
        "ordinary": {**w["ordinary"], "objective": float(w["ordinary"]["value"])},
        "better": {**w["better"], "objective": float(w["better"]["value"])},
    }
    return out
