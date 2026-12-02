"""DesignEnv interface (spec_v1 §3) and the value types every family returns.

A family implements the six spec methods (load, grammar, apply, solve, render,
key). The harness also uses three helpers the spec leaves implicit:

  describe(design)            native printout of a design (shown for the current
                              and incumbent designs and the supplied ones);
  legal_edits(design, rng)    a finite list of single native edits legal on this
                              design (uniform / greedy / phi_select / μ+λ draw
                              from it);
  vector_space(design)        the full-vector encoding the reference optimizers
                              (BO/TuRBO, CMA-ES, NSGA-II) search over.

Designs are plain JSON-serialisable values (dicts of lists/numbers/strings):
every evaluated design is written to the episode log, and replay and branching
rebuild state from those records.

`apply` makes no solver call. Bundles are applied or refused whole; the base
class implements that on top of a per-edit `apply_edit`, and reports the state
of every element.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence, Tuple, Union


# ───────────────────────────── grammar types ──────────────────────────────

@dataclass(frozen=True)
class ArgSpec:
    """One argument of a native verb.

    kind: 'int' (an element index or count), 'float' (a physical value), or
    'enum' (one of `choices`, matched case-insensitively, written canonically).
    lo/hi are the legal range for int/float (inclusive); None = unbounded.
    """
    name: str
    kind: str
    unit: str = ""
    lo: Optional[float] = None
    hi: Optional[float] = None
    choices: Optional[Tuple[str, ...]] = None
    doc: str = ""

    def describe(self) -> str:
        s = f"{self.name}: {self.kind}"
        if self.choices:
            s += " in {" + ", ".join(self.choices) + "}"
        elif self.lo is not None or self.hi is not None:
            lo = "-inf" if self.lo is None else fmt_num(self.lo)
            hi = "inf" if self.hi is None else fmt_num(self.hi)
            s += f" in [{lo}, {hi}]"
        if self.unit:
            s += f" [{self.unit}]"
        if self.doc:
            s += f" - {self.doc}"
        return s


@dataclass(frozen=True)
class VerbSpec:
    name: str
    args: Tuple[ArgSpec, ...]
    doc: str = ""

    def signature(self) -> str:
        return f"{self.name}({', '.join(a.name for a in self.args)})"


def fmt_num(v: Any) -> str:
    """Display text for readings and index lines: floats with 6 significant digits."""
    if isinstance(v, bool):
        return str(int(v))
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if math.isfinite(v) and v == int(v) and abs(v) < 1e15:
            return f"{v:.1f}"
        return f"{v:.6g}"
    return str(v)


def fmt_exact(v: Any) -> str:
    """Action text: the exact value as written (shortest round-trip repr), so the
    canonical re-render never changes a value (coldstart_format_v1 §4)."""
    if isinstance(v, bool):
        return str(int(v))
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(v)
    return str(v)


@dataclass(frozen=True)
class Edit:
    """One native edit: verb name plus typed arguments."""
    verb: str
    args: Tuple[Any, ...]

    def text(self) -> str:
        return f"{self.verb}({', '.join(fmt_exact(a) for a in self.args)})"

    def to_json(self) -> list:
        return [self.verb, *self.args]

    @staticmethod
    def from_json(x: list) -> "Edit":
        return Edit(x[0], tuple(x[1:]))


@dataclass(frozen=True)
class Bundle:
    """An atomic bundle of native edits: applied or refused as a whole."""
    edits: Tuple[Edit, ...]

    def text(self) -> str:
        return "BUNDLE[" + "; ".join(e.text() for e in self.edits) + "]"

    def to_json(self) -> dict:
        return {"bundle": [e.to_json() for e in self.edits]}


Action = Union[Edit, Bundle]


def action_to_json(a: Action) -> Any:
    return a.to_json()


def action_from_json(x: Any) -> Action:
    if isinstance(x, dict) and "bundle" in x:
        return Bundle(tuple(Edit.from_json(e) for e in x["bundle"]))
    return Edit.from_json(x)


# ───────────────────────────── solver results ─────────────────────────────

@dataclass
class ConstraintValue:
    """value op limit. margin is signed and relative to |limit|, positive =
    satisfied: (limit - value)/|limit| for '<=', (value - limit)/|limit| for '>='.
    One fixed normalisation for every family (spec_v1 §10); a constraint must
    therefore be stated with a nonzero limit (write 'x <= 0' as a ratio)."""
    name: str
    op: str            # '<=' or '>='
    value: float
    limit: float
    margin: float
    units: str = ""

    @staticmethod
    def make(name: str, op: str, value: float, limit: float, units: str = "") -> "ConstraintValue":
        if op not in ("<=", ">="):
            raise ValueError(f"constraint {name}: op must be '<=' or '>=', got {op!r}")
        if limit == 0:
            raise ValueError(f"constraint {name}: limit 0 has no relative margin; restate it as a ratio")
        s = abs(limit)
        if not math.isfinite(value):
            m = -1e6
        elif op == "<=":
            m = (limit - value) / s
        else:
            m = (value - limit) / s
        return ConstraintValue(name, op, float(value), float(limit), float(m), units)

    @property
    def satisfied(self) -> bool:
        return self.margin >= 0.0

    def to_json(self) -> dict:
        return {"name": self.name, "op": self.op, "value": self.value,
                "limit": self.limit, "margin": self.margin, "units": self.units}

    @staticmethod
    def from_json(d: dict) -> "ConstraintValue":
        return ConstraintValue(d["name"], d["op"], d["value"], d["limit"], d["margin"],
                               d.get("units", ""))


@dataclass
class Result:
    """What one counted solver call returns."""
    objective: Optional[float]
    constraints: List[ConstraintValue]
    feasible: bool
    diagnostics: dict = field(default_factory=dict)
    failure: Optional[str] = None       # divergence / solver error, native text
    solver_seconds: float = 0.0

    def worst(self) -> Tuple[Optional[str], float]:
        if not self.constraints:
            return None, 0.0
        c = min(self.constraints, key=lambda c: c.margin)
        return c.name, c.margin

    def total_violation(self) -> float:
        return float(sum(max(0.0, -c.margin) for c in self.constraints))

    def to_json(self) -> dict:
        return {"objective": self.objective,
                "constraints": [c.to_json() for c in self.constraints],
                "feasible": bool(self.feasible), "diagnostics": self.diagnostics,
                "failure": self.failure, "solver_seconds": self.solver_seconds}

    @staticmethod
    def from_json(d: dict) -> "Result":
        return Result(d["objective"], [ConstraintValue.from_json(c) for c in d["constraints"]],
                      bool(d["feasible"]), d.get("diagnostics", {}) or {}, d.get("failure"),
                      d.get("solver_seconds", 0.0))


# ──────────────────────────── vector encoding ─────────────────────────────

@dataclass
class VectorSpace:
    """Full-vector view of a design for the reference optimizers.

    names/lo/hi per coordinate; kinds 'cont' | 'int' | 'cat' | 'bool'
    (non-continuous coordinates are relaxed to [lo, hi] and rounded by
    from_vector). `log` marks coordinates searched in log space.
    """
    names: List[str]
    lo: List[float]
    hi: List[float]
    kinds: List[str]
    log: List[bool]

    @property
    def dim(self) -> int:
        return len(self.names)


# ───────────────────────────── the interface ──────────────────────────────

class DesignEnv:
    """Base class. Families override the spec methods; `apply` handles bundles."""

    family: str = "base"

    # spec §3 --------------------------------------------------------------
    def load(self, problem: dict) -> None:
        self.problem = problem

    def grammar(self) -> List[VerbSpec]:
        raise NotImplementedError

    def apply(self, design: Any, action: Action) -> Tuple[Optional[Any], Optional[str]]:
        """No solver call. A bundle is applied whole or refused whole; the
        refusal text lists the state of every element."""
        if isinstance(action, Edit):
            return self.apply_edit(copy.deepcopy(design), action)
        states, d, ok = [], copy.deepcopy(design), True
        for i, e in enumerate(action.edits):
            nd, why = self.apply_edit(copy.deepcopy(d), e)
            if nd is None:
                ok = False
                states.append(f"[{i + 1}] {e.text()}: refused ({why})")
            else:
                d = nd
                states.append(f"[{i + 1}] {e.text()}: applicable")
        if not action.edits:
            return None, "empty bundle"
        if not ok:
            return None, "bundle refused as a whole; " + "; ".join(states)
        return d, None

    def solve(self, design: Any) -> Result:
        raise NotImplementedError

    def render(self, result: Result) -> str:
        raise NotImplementedError

    def key(self, design: Any) -> str:
        return hashlib.sha256(canonical_json(design).encode()).hexdigest()[:24]

    # harness helpers -------------------------------------------------------
    def apply_edit(self, design: Any, edit: Edit) -> Tuple[Optional[Any], Optional[str]]:
        raise NotImplementedError

    def describe(self, design: Any) -> str:
        return canonical_json(design)

    def legal_edits(self, design: Any, rng) -> List[Edit]:
        raise NotImplementedError

    def vector_space(self, design: Any) -> VectorSpace:
        raise NotImplementedError

    def to_vector(self, design: Any) -> List[float]:
        raise NotImplementedError

    def from_vector(self, x: Sequence[float], template: Any) -> Any:
        raise NotImplementedError

    def solver_id(self) -> dict:
        """Solver name, version and settings (exact-match archive key)."""
        return dict(self.problem.get("solver", {}))

    def objective_direction(self) -> str:
        return self.problem["objective"]["direction"]


def canonical_json(x: Any) -> str:
    return json.dumps(x, sort_keys=True, separators=(",", ":"), default=_json_default)


def _json_default(o):
    try:
        import numpy as np
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    raise TypeError(f"not JSON serialisable: {type(o)}")
