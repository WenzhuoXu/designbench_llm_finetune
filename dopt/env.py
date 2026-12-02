"""DesignEnv interface shared by every family (spec_v1.md section 3).

    class DesignEnv:
        family: str
        def load(self, problem: dict) -> None
        def grammar(self) -> list[VerbSpec]
        def apply(self, design, action) -> tuple[design | None, refusal_reason | None]
        def solve(self, design) -> Result      # ONE counted call
        def render(self, result) -> str         # native printout, no hints
        def key(self, design) -> str            # canonical hash

Designs are plain JSON-serialisable dicts, so a design can be stored in a
problem record, an archive or a call ledger and handed back unchanged.

Actions are native verbs, written as text the way the model writes them

    SET_W(M3, 4.5)
    BUNDLE[SET_W(M3, 4.5); SET_W(M4, 4.5); SET_CC(2.2)]

or as the parsed form {"verb": "SET_W", "args": ["M3", 4.5]} /
{"bundle": [{...}, {...}]}. A bundle is applied or refused as a whole; the
per-element state of the last apply() is kept in ``last_apply_report``.

Call accounting is the harness's job. solve() is the counted call; apply(),
key(), render() and render_design() never call the solver.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import time
import traceback
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# grammar description
# ---------------------------------------------------------------------------


@dataclass
class ArgSpec:
    name: str
    type: str                     # "int" | "float" | "name" | "enum" | "int_list"
    units: str = ""
    lo: Optional[float] = None
    hi: Optional[float] = None
    choices: Optional[List[str]] = None
    doc: str = ""


@dataclass
class VerbSpec:
    name: str
    args: List[ArgSpec]
    doc: str

    def signature(self) -> str:
        return "%s(%s)" % (self.name, ", ".join(a.name for a in self.args))

    def describe(self) -> str:
        parts = []
        for a in self.args:
            s = a.name
            if a.type == "enum" and a.choices:
                s += " in {%s}" % ", ".join(a.choices)
            elif a.lo is not None or a.hi is not None:
                s += " in [%s, %s]" % (_num(a.lo), _num(a.hi))
            if a.units:
                s += " " + a.units
            if a.doc:
                s += " (%s)" % a.doc
            parts.append(s)
        return "%s: %s%s" % (self.signature(), self.doc,
                             ("; " + "; ".join(parts)) if parts else "")

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# solver result
# ---------------------------------------------------------------------------


@dataclass
class Result:
    """Outcome of one counted solver call.

    constraints: [{name, op ('<=' | '>='), limit, value, margin, rel_margin,
    units}], margin > 0 means satisfied (limit - value for '<=', value - limit
    for '>='); rel_margin = margin / |limit| (margin itself when limit is 0).
    native: the solver's own output in structured form; render() prints it.
    """
    family: str
    objective: Dict[str, Any]                 # {name, value, units, direction}
    constraints: List[Dict[str, Any]]
    feasible: bool
    valid: bool                               # inside the validity envelope / solver ran
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    failure: Optional[str] = None
    native: Dict[str, Any] = field(default_factory=dict)
    solver: Dict[str, Any] = field(default_factory=dict)
    seconds: float = 0.0
    design_key: str = ""

    def worst_margin(self) -> Optional[float]:
        rm = [c["rel_margin"] for c in self.constraints
              if c.get("rel_margin") is not None and math.isfinite(c["rel_margin"])]
        return min(rm) if rm else None

    def to_dict(self) -> dict:
        return _jsonable(asdict(self))

    @staticmethod
    def from_dict(d: dict) -> "Result":
        return Result(**d)


def constraint(name: str, op: str, limit: float, value: Optional[float],
               units: str = "") -> Dict[str, Any]:
    if value is None or not math.isfinite(float(value)):
        return {"name": name, "op": op, "limit": limit, "value": value,
                "margin": None, "rel_margin": None, "units": units, "ok": False}
    v = float(value)
    m = (float(limit) - v) if op == "<=" else (v - float(limit))
    rel = m / abs(float(limit)) if float(limit) != 0.0 else m
    return {"name": name, "op": op, "limit": float(limit), "value": v,
            "margin": m, "rel_margin": rel, "units": units, "ok": m >= 0.0}


# ---------------------------------------------------------------------------
# action parsing
# ---------------------------------------------------------------------------

_SI = {"f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6, "m": 1e-3,
       "k": 1e3, "meg": 1e6, "g": 1e9}
_NUM_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")
_SI_RE = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)(meg|[fpnuµmkg])$",
                    re.IGNORECASE)


class ActionParseError(ValueError):
    pass


def _split_top(s: str, seps: str) -> List[str]:
    out, depth, cur = [], 0, []
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch in seps and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return [t.strip() for t in out if t.strip()]


def parse_value(tok: Any) -> Any:
    """Number (plain or with an SI suffix such as 2.2p, 10k, 1meg), list
    [a, b, ...], or a bare word (kept as a string)."""
    if not isinstance(tok, str):
        return tok
    t = tok.strip()
    if t.startswith("[") and t.endswith("]"):
        return [parse_value(x) for x in _split_top(t[1:-1], ",")]
    if (t.startswith('"') and t.endswith('"')) or (t.startswith("'") and t.endswith("'")):
        return t[1:-1]
    if _NUM_RE.match(t):
        v = float(t)
        return int(v) if re.match(r"^[+-]?\d+$", t) else v
    m = _SI_RE.match(t)
    if m:
        return float(m.group(1)) * _SI[m.group(2).lower()]
    return t


def parse_action(action: Any) -> List[Dict[str, Any]]:
    """Return the list of elements [{verb, args}] (one element for a single
    verb). Raises ActionParseError on malformed text."""
    if isinstance(action, dict):
        if "bundle" in action:
            return [dict(verb=str(e["verb"]).upper(), args=list(e.get("args", [])))
                    for e in action["bundle"]]
        return [dict(verb=str(action["verb"]).upper(), args=list(action.get("args", [])))]
    if isinstance(action, (list, tuple)):
        els = []
        for e in action:
            els.extend(parse_action(e))
        return els
    if not isinstance(action, str):
        raise ActionParseError("action must be text or a parsed dict")
    s = action.strip()
    s = re.sub(r"^ACTION\s*:\s*", "", s, flags=re.IGNORECASE)
    m = re.match(r"^BUNDLE\s*\[(.*)\]\s*$", s, flags=re.IGNORECASE | re.DOTALL)
    if m:
        inner = m.group(1)
        parts = _split_top(inner, ";,\n")
        if not parts:
            raise ActionParseError("empty BUNDLE")
        els = []
        for p in parts:
            els.extend(parse_action(p))
        return els
    m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\((.*)\)\s*$", s, flags=re.DOTALL)
    if not m:
        raise ActionParseError("cannot read action %r: expected VERB(args) or BUNDLE[...]" % s)
    args = [parse_value(t) for t in _split_top(m.group(2), ",")]
    return [{"verb": m.group(1).upper(), "args": args}]


def format_element(el: Dict[str, Any]) -> str:
    def f(v):
        if isinstance(v, list):
            return "[%s]" % ", ".join(f(x) for x in v)
        if isinstance(v, float):
            return _num(v)
        return str(v)
    return "%s(%s)" % (el["verb"], ", ".join(f(a) for a in el["args"]))


def format_action(action: Any) -> str:
    els = parse_action(action)
    if len(els) == 1:
        return format_element(els[0])
    return "BUNDLE[%s]" % "; ".join(format_element(e) for e in els)


# ---------------------------------------------------------------------------
# canonical hashing
# ---------------------------------------------------------------------------


def _canon(x: Any) -> Any:
    if isinstance(x, bool):
        return x
    if isinstance(x, float):
        if not math.isfinite(x):
            return repr(x)
        return float("%.10g" % x)
    if isinstance(x, int):
        return float(x)                    # 4 and 4.0 hash the same
    if isinstance(x, dict):
        return {str(k): _canon(v) for k, v in sorted(x.items())}
    if isinstance(x, (list, tuple)):
        return [_canon(v) for v in x]
    try:                                   # numpy scalars / arrays
        import numpy as np
        if isinstance(x, np.ndarray):
            return [_canon(v) for v in x.tolist()]
        if isinstance(x, np.generic):
            return _canon(x.item())
    except ImportError:
        pass
    return x


def canonical_json(x: Any) -> str:
    return json.dumps(_canon(x), sort_keys=True, separators=(",", ":"))


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    try:
        import numpy as np
        if isinstance(x, np.ndarray):
            return _jsonable(x.tolist())
        if isinstance(x, np.generic):
            return _jsonable(x.item())
    except ImportError:
        pass
    return x


def _num(v: Optional[float], sig: int = 4) -> str:
    if v is None:
        return "-"
    v = float(v)
    if v == 0:
        return "0"
    if not math.isfinite(v):
        return str(v)
    return ("%." + str(sig) + "g") % v


# ---------------------------------------------------------------------------
# the interface
# ---------------------------------------------------------------------------


class DesignEnv:
    """Base class. A family implements:

        _load(problem)                       parse the problem's static spec
        grammar()                            native verbs
        _apply_one(design, verb, args)       edit `design` in place; return None
                                             or a refusal reason (str)
        _check(design)                       whole-design validity after a bundle
                                             (None or a refusal reason)
        _solve(design) -> Result             the solver call
        render(result) -> str                native printout
        render_design(design) -> str         native printout of a design
    """

    family: str = ""
    solver_name: str = ""

    def __init__(self) -> None:
        self.problem: Optional[dict] = None
        self.last_apply_report: List[Dict[str, Any]] = []
        self._fingerprint = ""

    # --- interface -----------------------------------------------------------
    def load(self, problem: dict) -> None:
        self.problem = problem
        # the design key covers the problem's static spec; solver version and
        # settings are matched separately (spec_v1 section 3, archive answers)
        static = {k: problem.get(k) for k in ("problem_id", "family", "spec")}
        self._fingerprint = hashlib.sha256(canonical_json(static).encode()).hexdigest()[:16]
        self._load(problem)

    def grammar(self) -> List[VerbSpec]:
        raise NotImplementedError

    def grammar_text(self) -> str:
        lines = ["%s" % v.describe() for v in self.grammar()]
        lines.append("BUNDLE[VERB(...); VERB(...); ...]: several edits applied together as "
                     "one change; applied or refused as a whole.")
        return "\n".join(lines)

    def apply(self, design: dict, action: Any) -> Tuple[Optional[dict], Optional[str]]:
        self.last_apply_report = []
        try:
            els = parse_action(action)
        except ActionParseError as e:
            self.last_apply_report = [{"element": str(action), "state": "refused",
                                       "reason": str(e)}]
            return None, str(e)
        verbs = {v.name: v for v in self.grammar()}
        new = copy.deepcopy(design)
        report, bad = [], False
        for el in els:
            txt = format_element(el)
            if bad:
                report.append({"element": txt, "state": "not applied", "reason": None})
                continue
            spec = verbs.get(el["verb"])
            if spec is None:
                reason = "unknown verb %s (verbs: %s)" % (el["verb"], ", ".join(verbs))
            elif len(el["args"]) != len(spec.args):
                reason = "%s takes %d argument(s): %s" % (el["verb"], len(spec.args),
                                                          spec.signature())
            else:
                try:
                    reason = self._apply_one(new, el["verb"], el["args"])
                except (TypeError, ValueError, KeyError, IndexError) as e:
                    reason = "%s: bad argument (%s)" % (el["verb"], e)
            if reason:
                bad = True
                report.append({"element": txt, "state": "refused", "reason": reason})
            else:
                report.append({"element": txt, "state": "ok", "reason": None})
        if not bad:
            reason = self._check(new)
            if reason:
                bad = True
                for r in report:
                    r["state"] = "not applied"
                report.append({"element": "design after the change", "state": "refused",
                               "reason": reason})
        if not bad and self.key(new) == self.key(design):
            bad = True
            report.append({"element": "design after the change", "state": "refused",
                           "reason": "the change leaves the design as it was"})
        self.last_apply_report = report
        if bad:
            if len(els) > 1:
                msg = "BUNDLE refused as a whole: " + "; ".join(
                    "%s -> %s%s" % (r["element"], r["state"],
                                    (" (" + r["reason"] + ")") if r["reason"] else "")
                    for r in report)
            else:
                msg = "; ".join(r["reason"] for r in report if r["reason"])
            return None, msg
        return new, None

    def solve(self, design: dict) -> Result:
        t0 = time.perf_counter()
        try:
            res = self._solve(design)
        except Exception as e:                       # the call still counts
            res = self._failed(design, "solver error: %s: %s" % (
                type(e).__name__, str(e).splitlines()[0] if str(e) else ""))
            res.diagnostics["traceback"] = traceback.format_exc(limit=3)
        res.seconds = time.perf_counter() - t0
        res.design_key = self.key(design)
        res.solver = dict(self.solver_info())
        return res

    def render(self, result: Result) -> str:
        raise NotImplementedError

    def key(self, design: dict) -> str:
        return hashlib.sha256((self.family + "|" + self._fingerprint + "|"
                               + canonical_json(design)).encode()).hexdigest()[:24]

    # --- helpers ---------------------------------------------------------------
    def solver_info(self) -> Dict[str, Any]:
        return {"name": self.solver_name}

    def render_design(self, design: dict) -> str:
        return canonical_json(design)

    def _failed(self, design: dict, reason: str) -> Result:
        p = self.problem or {}
        obj = dict(p.get("objective", {}))
        obj["value"] = None
        cons = [constraint(c["name"], c["op"], c["limit"], None, c.get("units", ""))
                for c in p.get("constraints", [])]
        return Result(family=self.family, objective=obj, constraints=cons,
                      feasible=False, valid=False, failure=reason)

    def _load(self, problem: dict) -> None:
        raise NotImplementedError

    def _apply_one(self, design: dict, verb: str, args: Sequence[Any]) -> Optional[str]:
        raise NotImplementedError

    def _check(self, design: dict) -> Optional[str]:
        return None

    def _solve(self, design: dict) -> Result:
        raise NotImplementedError


def result_objective(res: Result) -> Optional[float]:
    v = res.objective.get("value")
    return None if v is None else float(v)


def better(a: Optional[float], b: Optional[float], direction: str) -> bool:
    """True when objective a is strictly better than b."""
    if a is None:
        return False
    if b is None:
        return True
    return a < b if direction == "min" else a > b
