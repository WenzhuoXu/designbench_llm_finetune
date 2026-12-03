"""EngiBench Beams2D and HeatConduction2D behind the DesignEnv interface (spec_v1 section 3).

Held-out simulators (spec_v1 section 1, split i): evaluation only, never training rows.

Pin: EngiBench commit 0a028c03d02b (reports 0.2.0), the commit EngiOpt's CI installs
and its leaderboard specs (beams2d/v2, heatconduction2d/v2) are frozen against.

One `solve` = one EngiBench `simulate` call = one counted call. `apply` never calls
the solver. Feasibility is EngiOpt's own rule (`EvaluationContext.is_infeasible`):
EngiBench `check_constraints` passes and |mean(design) - volume target| < 0.01.

Designs are dicts {"family": str, "rho": float64 array}. Beams2D: shape (nely, nelx),
row 0 = top edge (EngiBench image layout). HeatConduction2D: shape (101, 101) node
values, axis 0 = x index, axis 1 = y index (EngiBench / FEniCS layout).
Verb coordinates are x to the right, y upward, origin bottom-left, in each
simulator's own units (Beams2D: element widths; HeatConduction2D: unit square).
"""

from __future__ import annotations

import base64
import contextlib
import dataclasses
import hashlib
import math
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

# EngiBench picks its container runtime when engibench.utils.container is first
# imported; on trace Podman would be picked before Apptainer, so set it first.
os.environ.setdefault("CONTAINER_RUNTIME", "apptainer")

ENGIBENCH_PIN = "0a028c03d02b266cb4394968c386e45781f4605b"
VOLFRAC_TOL = 0.01  # EngiOpt spec volfrac_tol (beams2d/v2, heatconduction2d/v2)


def use_enroot_runtime(container_name: str = "pyadjoint_master") -> None:
    """Run HeatConduction2D's dolfin-adjoint image through enroot (Orchard GPU nodes).

    EngiBench's container layer knows docker, podman and apptainer only. Orchard
    nodes have enroot, so the same image (quay.io/dolfinadjoint/pyadjoint:master,
    imported once with `enroot import` + `enroot create -n <container_name>`) is
    started with `enroot start`, with EngiBench's own mounts, env and stdin.
    Set CONTAINER_RUNTIME=enroot before the first solve, or call this directly.
    Not yet exercised on Orchard (no GPU slot yet); trace uses apptainer.
    """
    import subprocess

    import engibench.utils.container as C

    class Enroot(C.ContainerRuntime):
        name = "enroot"
        executable = "enroot"

        @classmethod
        def pull(cls, image: str) -> None:  # imported ahead of time
            return None

        @classmethod
        def run(cls, command, image, mounts=(), env=None, name=None, stdin=None, sync_uid=False, timeout=None):  # noqa: ARG003
            args = [cls.executable, "start", "--rw"]
            for src, dst in mounts:
                args += ["--mount", f"{src}:{dst}"]
            for k, v in (env or {}).items():
                args += ["--env", f"{k}={v}"]
            args += [container_name, *command]
            return subprocess.run(args, check=False, input=stdin, capture_output=True, timeout=timeout)

    C.RUNTIME = Enroot


# ---------------------------------------------------------------------------
# Interface types (spec_v1 section 3). Field names follow the spec; swap for
# dopt.env's types once that module exists.
# ---------------------------------------------------------------------------


@dataclass
class VerbSpec:
    name: str
    args: list[tuple[str, str, str]]  # (name, type, allowed range / meaning)
    doc: str
    defaults: dict[str, float] = field(default_factory=dict)
    optional: tuple[str, ...] = ()  # may be omitted; the verb's doc says what omission means

    def signature(self) -> str:
        parts = []
        for name, _typ, _rng in self.args:
            if name in self.defaults:
                parts.append(f"{name}={self.defaults[name]:g}")
            elif name in self.optional:
                parts.append(f"[{name}]")
            else:
                parts.append(name)
        return f"{self.name}({', '.join(parts)})"


@dataclass
class Result:
    objective: dict[str, Any]  # {name, value, units, direction}
    constraints: list[dict[str, Any]]  # [{name, value, limit, op, margin, units}]
    feasible: bool
    diagnostics: dict[str, Any]
    failure: str | None
    design_key: str
    design: dict[str, Any] | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d.pop("design")
        return d


# ---------------------------------------------------------------------------
# Design (de)serialisation and keys
# ---------------------------------------------------------------------------


def encode_array(a: np.ndarray) -> dict[str, Any]:
    a = np.ascontiguousarray(a, dtype="<f8")
    return {"dtype": "<f8", "shape": list(a.shape), "b64": base64.b64encode(a.tobytes()).decode("ascii")}


def decode_array(d: dict[str, Any]) -> np.ndarray:
    return np.frombuffer(base64.b64decode(d["b64"]), dtype=d["dtype"]).reshape(d["shape"]).copy()


def encode_design(design: dict[str, Any]) -> dict[str, Any]:
    return {"family": design["family"], "rho": encode_array(design["rho"])}


def decode_design(d: dict[str, Any]) -> dict[str, Any]:
    return {"family": d["family"], "rho": decode_array(d["rho"])}


# ---------------------------------------------------------------------------
# Action parsing: VERB(a, b, k=v) or BUNDLE[VERB(...); VERB(...)]
# ---------------------------------------------------------------------------

_CALL = re.compile(r"^\s*([A-Z_][A-Z0-9_]*)\s*\((.*)\)\s*$", re.S)


def split_bundle(action: str | list[str]) -> list[str]:
    if isinstance(action, list):
        return [a.strip() for a in action if a.strip()]
    s = action.strip()
    if s.upper().startswith("BUNDLE"):
        m = re.match(r"^BUNDLE\s*\[(.*)\]\s*$", s, re.S | re.I)
        if not m:
            raise ValueError("BUNDLE must be written BUNDLE[VERB(...); VERB(...)]")
        body = m.group(1)
        parts, depth, cur = [], 0, []
        for ch in body:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            if ch in ";\n" and depth == 0:
                parts.append("".join(cur))
                cur = []
            else:
                cur.append(ch)
        parts.append("".join(cur))
        return [p.strip().rstrip(",").strip() for p in parts if p.strip().rstrip(",").strip()]
    return [s]


def parse_call(text: str) -> tuple[str, list[float], dict[str, float]]:
    m = _CALL.match(text)
    if not m:
        raise ValueError(f"not a verb call: {text!r}")
    verb, body = m.group(1), m.group(2).strip()
    pos: list[float] = []
    kw: dict[str, float] = {}
    if body:
        for tok in body.split(","):
            tok = tok.strip()
            if not tok:
                raise ValueError("empty argument")
            if "=" in tok:
                k, v = tok.split("=", 1)
                kw[k.strip()] = float(v)
            else:
                if kw:
                    raise ValueError("positional argument after keyword argument")
                pos.append(float(tok))
    return verb, pos, kw


# ---------------------------------------------------------------------------
# Field edits shared by both families (pure numpy; no solver call)
# ---------------------------------------------------------------------------


def _segment_distance(X: np.ndarray, Y: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    dx, dy = x1 - x0, y1 - y0
    L2 = dx * dx + dy * dy
    if L2 == 0.0:
        return np.hypot(X - x0, Y - y0)
    t = np.clip(((X - x0) * dx + (Y - y0) * dy) / L2, 0.0, 1.0)
    return np.hypot(X - (x0 + t * dx), Y - (y0 + t * dy))


def _cone_filter(rho: np.ndarray, X: np.ndarray, Y: np.ndarray, radius: float) -> np.ndarray:
    """Classic SIMP density filter: weights max(0, radius - distance), normalised per point."""
    from scipy.signal import fftconvolve

    h = float(np.median(np.diff(np.unique(X)))) if X.shape[1] > 1 or X.shape[0] > 1 else 1.0
    n = int(math.ceil(radius / h))
    k = np.arange(-n, n + 1) * h
    KX, KY = np.meshgrid(k, k, indexing="ij")
    kern = np.maximum(0.0, radius - np.hypot(KX, KY))
    num = fftconvolve(rho, kern, mode="same")
    den = fftconvolve(np.ones_like(rho), kern, mode="same")
    return np.clip(num / den, 0.0, 1.0)


def _match_volume(rho: np.ndarray, target: float) -> np.ndarray:
    """Uniform density offset eta (bisection) so that mean(clip(rho + eta)) = target."""
    lo, hi = -1.0, 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if np.clip(rho + mid, 0.0, 1.0).mean() < target:
            lo = mid
        else:
            hi = mid
    return np.clip(rho + 0.5 * (lo + hi), 0.0, 1.0)


class _Refusal(Exception):
    pass


# ---------------------------------------------------------------------------
# Base env
# ---------------------------------------------------------------------------


class _EngiBenchEnv:
    family: str = ""
    grammar_id: str = ""
    problem_key: str = ""  # EngiBench BUILTIN_PROBLEMS key
    volume_condition: str = ""
    unit: str = ""
    density_word: str = ""

    def __init__(self, workdir: str | None = None, view_stride: int | None = None) -> None:
        self.workdir = workdir
        self.view_stride = view_stride
        self.problem = None
        self.conditions: dict[str, Any] = {}
        self.record: dict[str, Any] | None = None
        self.X = self.Y = None

    # -- spec section 3 -------------------------------------------------------
    def load(self, problem: dict) -> None:
        from engibench.utils.all_problems import BUILTIN_PROBLEMS

        self.record = problem
        self.conditions = dict(problem["conditions"])
        self.problem = BUILTIN_PROBLEMS[self.problem_key]()
        self._setup_grid()

    def grammar(self) -> list[VerbSpec]:
        raise NotImplementedError

    def apply(self, design: dict, action: str | list[str]) -> tuple[dict | None, str | None]:
        try:
            calls = split_bundle(action)
        except ValueError as e:
            return None, f"refused: {e}"
        if not calls:
            return None, "refused: empty action"
        rho = np.array(design["rho"], dtype=np.float64, copy=True)
        states: list[str] = []
        for i, call in enumerate(calls, 1):
            try:
                verb, pos, kw = parse_call(call)
                rho = self._apply_one(rho, verb, pos, kw)
                states.append(f"[{i}] {call}: ok")
            except (_Refusal, ValueError) as e:
                states.append(f"[{i}] {call}: refused ({e})")
                states.extend(f"[{j}] {c}: not applied" for j, c in enumerate(calls[i:], i + 1))
                head = "BUNDLE refused as a whole" if len(calls) > 1 else "refused"
                return None, head + ": " + "; ".join(states)
        return {"family": self.family, "rho": rho}, None

    def solve(self, design: dict) -> Result:
        rho = np.asarray(design["rho"], dtype=np.float64)
        key = self.key(design)
        t0 = time.time()
        failure = None
        value = float("nan")
        try:
            value = float(np.atleast_1d(self._simulate(rho))[0])
            if not math.isfinite(value):
                failure = f"solver returned non-finite objective {value}"
        except Exception as e:  # solver failure is a native outcome, reported as such
            failure = f"{type(e).__name__}: {str(e).strip().splitlines()[-1] if str(e).strip() else ''}"
        secs = time.time() - t0
        cons, ok = self._constraints(rho)
        feasible = bool(ok and failure is None)
        return Result(
            objective={"name": self.objective_name, "value": value, "units": self.objective_units, "direction": "minimize"},
            constraints=cons,
            feasible=feasible,
            diagnostics={"solver_seconds": round(secs, 3), "engibench_pin": ENGIBENCH_PIN[:12]},
            failure=failure,
            design_key=key,
            design={"family": self.family, "rho": rho},
        )

    def render(self, result: Result) -> str:
        o = result.objective
        val = "n/a" if not math.isfinite(o["value"]) else f"{o['value']:.6g}"
        lines = [f"{self.solver_label}", f"  {o['name']}: {val}   ({o['direction']})"]
        for c in result.constraints:
            lines.append(
                f"  {c['name']}: {c['value']:.4f}   required {c['op']} {c['limit']:.4f} ± {VOLFRAC_TOL}   margin {c['margin']:+.4f}"
            )
        if result.failure:
            lines.append(f"  solver failure: {result.failure}")
        lines.append(f"  feasible: {'yes' if result.feasible else 'no'}")
        if result.design is not None:
            lines.append(self.render_design(result.design))
        return "\n".join(lines)

    def key(self, design: dict) -> str:
        rho = np.round(np.asarray(design["rho"], dtype=np.float64), 12) + 0.0  # +0.0 folds -0.0
        h = hashlib.sha1()
        h.update(self.family.encode())
        h.update(repr(rho.shape).encode())
        h.update(np.ascontiguousarray(rho, dtype="<f8").tobytes())
        h.update(repr(sorted(self.conditions.items())).encode())
        h.update(ENGIBENCH_PIN.encode())
        return h.hexdigest()[:20]

    # -- helpers ----------------------------------------------------------------
    @property
    def target(self) -> float:
        return float(self.conditions[self.volume_condition])

    def _constraints(self, rho: np.ndarray) -> tuple[list[dict[str, Any]], bool]:
        mean = float(rho.mean())
        margin = VOLFRAC_TOL - abs(mean - self.target)
        in_space = bool(np.all(rho >= 0.0) and np.all(rho <= 1.0))
        checked = self.problem.check_constraints(rho, dict(self.conditions))
        engibench_ok = not getattr(checked, "violations", None)
        cons = [
            {
                "name": "volume fraction",
                "value": mean,
                "limit": self.target,
                "op": "=",
                "margin": margin,
                "units": "",
            }
        ]
        return cons, bool(in_space and engibench_ok and margin > 0.0)

    def _region_mask(self, verb: str, a: list[float]) -> np.ndarray:
        X, Y = self.X, self.Y
        if verb in ("SET_RECT", "SCALE_RECT"):
            x0, y0, x1, y1 = a[:4]
            self._check_xy(x0, y0)
            self._check_xy(x1, y1)
            xa, xb = sorted((x0, x1))
            ya, yb = sorted((y0, y1))
            mask = (X >= xa) & (X <= xb) & (Y >= ya) & (Y <= yb)
        elif verb == "SET_DISK":
            cx, cy, r = a[:3]
            self._check_xy(cx, cy)
            if not r > 0:
                raise _Refusal("radius must be > 0")
            mask = np.hypot(X - cx, Y - cy) <= r
        elif verb in ("ADD_MEMBER", "ADD_CHANNEL"):
            x0, y0, x1, y1, w = a[:5]
            self._check_xy(x0, y0)
            self._check_xy(x1, y1)
            if not w > 0:
                raise _Refusal("width must be > 0")
            mask = _segment_distance(X, Y, x0, y0, x1, y1) <= w / 2.0
        else:  # pragma: no cover
            raise _Refusal(f"no region for {verb}")
        if not mask.any():
            raise _Refusal(f"the region contains no {self.point_word}")
        return mask

    def _check_xy(self, x: float, y: float) -> None:
        if not (0.0 <= x <= self.width and 0.0 <= y <= self.height):
            raise _Refusal(f"point ({x:g}, {y:g}) outside the domain [0, {self.width:g}] x [0, {self.height:g}]")

    def _args(self, spec: VerbSpec, pos: list[float], kw: dict[str, float]) -> list[float]:
        names = [n for n, _, _ in spec.args]
        if len(pos) > len(names):
            raise _Refusal(f"{spec.name} takes {len(names)} arguments, got {len(pos)}")
        vals: dict[str, float] = dict(zip(names, pos))
        for k, v in kw.items():
            if k not in names:
                raise _Refusal(f"{spec.name} has no argument {k!r}")
            if k in vals:
                raise _Refusal(f"argument {k!r} given twice")
            vals[k] = v
        for k, v in spec.defaults.items():
            vals.setdefault(k, v)
        missing = [n for n in names if n not in vals and n not in spec.optional]
        if missing:
            raise _Refusal(f"{spec.name} missing {', '.join(missing)}")
        given = [float(vals[n]) for n in names if n in vals]
        if not all(math.isfinite(v) for v in given):
            raise _Refusal("arguments must be finite numbers")
        return [float(vals[n]) if n in vals else math.nan for n in names]

    def _apply_one(self, rho: np.ndarray, verb: str, pos: list[float], kw: dict[str, float]) -> np.ndarray:
        specs = {v.name: v for v in self.grammar()}
        if verb not in specs:
            raise _Refusal(f"unknown verb {verb}; verbs: {', '.join(specs)}")
        a = self._args(specs[verb], pos, kw)
        rho = rho.copy()
        if verb in ("SET_RECT", "SET_DISK", "ADD_MEMBER", "ADD_CHANNEL"):
            val = a[-1]
            if not 0.0 <= val <= 1.0:
                raise _Refusal(f"{self.density_word} must be in [0, 1]")
            rho[self._region_mask(verb, a)] = val
        elif verb == "SCALE_RECT":
            f = a[4]
            if not 0.0 <= f <= 10.0:
                raise _Refusal("factor must be in [0, 10]")
            m = self._region_mask(verb, a)
            rho[m] = np.clip(rho[m] * f, 0.0, 1.0)
        elif verb == "FILTER":
            r = a[0]
            lo, hi = self.filter_range
            if not lo <= r <= hi:
                raise _Refusal(f"radius must be in [{lo:g}, {hi:g}]")
            rho = _cone_filter(rho, self.X, self.Y, r)
        elif verb == "THRESHOLD":
            t = a[0]
            if not 0.0 < t < 1.0:
                raise _Refusal("threshold must be in (0, 1)")
            rho = (rho >= t).astype(np.float64)
        elif verb == "MATCH_VOLUME":
            v = self.target if math.isnan(a[0]) else a[0]
            if not 0.0 < v < 1.0:
                raise _Refusal("volume fraction must be in (0, 1)")
            rho = _match_volume(rho, v)
        return rho

    @contextlib.contextmanager
    def _in_workdir(self):
        if not self.workdir:
            yield
            return
        old = os.getcwd()
        os.makedirs(self.workdir, exist_ok=True)
        os.chdir(self.workdir)
        try:
            yield
        finally:
            os.chdir(old)

    # -- design printout ----------------------------------------------------------
    def render_design(self, design: dict) -> str:
        """Density map at stride s: one digit per s x s block = floor(10 * mean), 9 for >= 0.9.

        Printed with y upward (top line = top edge) and x to the right.
        """
        rows = self._display_rows(np.asarray(design["rho"], dtype=np.float64))
        s = self._stride()
        head = (
            f"  {self.density_word} map, 1 digit = {s}x{s} {self.point_word}s, digit = floor(10*mean) "
            f"(0 = empty, 9 = full); top line = top edge (y = {self.height:g}), left column = x = 0:"
        )
        return "\n".join([head] + ["  " + "".join(str(min(9, int(10 * v))) for v in r) for r in rows])

    def _stride(self) -> int:
        return self.view_stride or self.default_stride

    def _display_rows(self, rho: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @staticmethod
    def _block_mean(img: np.ndarray, s: int) -> np.ndarray:
        H, W = img.shape
        h, w = math.ceil(H / s), math.ceil(W / s)
        pad = np.full((h * s, w * s), np.nan)
        pad[:H, :W] = img
        return np.nanmean(pad.reshape(h, s, w, s), axis=(1, 3))


# ---------------------------------------------------------------------------
# Beams2D
# ---------------------------------------------------------------------------


class Beams2DEnv(_EngiBenchEnv):
    family = "engibench_beams2d"
    grammar_id = "engibench_beams2d_regions_v1"
    problem_key = "beams2d"
    volume_condition = "volfrac"
    objective_name = "compliance"
    objective_units = "(nondimensional: unit load, E = 1)"
    density_word = "density"
    point_word = "element"
    default_stride = 2
    solver_label = "EngiBench Beams2D compliance solve (Q4 plane-stress FE, SIMP p = 3)"

    def _setup_grid(self) -> None:
        cfg = self.problem.config
        self.nelx, self.nely = int(cfg.nelx), int(cfg.nely)
        self.width, self.height = float(self.nelx), float(self.nely)
        c = np.arange(self.nelx) + 0.5
        r = np.arange(self.nely)
        # image row r (0 = top) has element centres at y = nely - r - 0.5
        self.X = np.broadcast_to(c[None, :], (self.nely, self.nelx)).copy()
        self.Y = np.broadcast_to((self.nely - r - 0.5)[:, None], (self.nely, self.nelx)).copy()
        self.filter_range = (1.0, 10.0)  # EngiBench rmin IMPL bounds

    def grammar(self) -> list[VerbSpec]:
        xy = "x in [0, 100], y in [0, 50] (element widths; x right from the symmetry line, y up from the bottom edge)"
        return [
            VerbSpec("SET_RECT", [("x0", "float", xy), ("y0", "float", xy), ("x1", "float", xy), ("y1", "float", xy), ("rho", "float", "[0, 1]")],
                     "Set the density of every element whose centre lies in the rectangle to rho."),
            VerbSpec("SET_DISK", [("cx", "float", xy), ("cy", "float", xy), ("r", "float", "> 0"), ("rho", "float", "[0, 1]")],
                     "Set the density of every element whose centre lies in the disk to rho."),
            VerbSpec("ADD_MEMBER", [("x0", "float", xy), ("y0", "float", xy), ("x1", "float", xy), ("y1", "float", xy), ("width", "float", "> 0"), ("rho", "float", "[0, 1]")],
                     "Straight member: set to rho every element whose centre is within width/2 of the segment (x0,y0)-(x1,y1). rho = 0 cuts a slot.",
                     defaults={"rho": 1.0}),
            VerbSpec("SCALE_RECT", [("x0", "float", xy), ("y0", "float", xy), ("x1", "float", xy), ("y1", "float", xy), ("factor", "float", "[0, 10]")],
                     "Multiply the densities in the rectangle by factor (result clipped to [0, 1])."),
            VerbSpec("FILTER", [("radius", "float", "[1, 10] elements")],
                     "Smooth the whole field with the cone density filter of the given radius."),
            VerbSpec("THRESHOLD", [("t", "float", "(0, 1)")],
                     "Make the design solid/void: density 1 where density >= t, else 0."),
            VerbSpec("MATCH_VOLUME", [("v", "float", "(0, 1); default = the volume fraction target")],
                     "Add one uniform offset to every density (clipped to [0, 1]) so that the mean density equals v (omitted: the target).",
                     optional=("v",)),
        ]

    def brief(self) -> str:
        c = self.conditions
        x_load = float(c["forcedist"]) * self.nelx
        return "\n".join(
            [
                "DESIGN BRIEF: 2-D beam layout (EngiBench Beams2D, half of a simply supported MBB beam)",
                f"Domain: rectangle of {self.nelx} x {self.nely} square elements. x = 0..{self.nelx} to the right, y = 0..{self.nely} upward; unit = one element width.",
                "Only the right half of a symmetric beam is modelled.",
                "Supports: the left edge x = 0 is the symmetry line (horizontal displacement fixed along the whole edge);",
                f"  the bottom-right corner (x = {self.nelx}, y = 0) is a roller (vertical displacement fixed).",
                f"Load: one downward unit point load on the top edge (y = {self.nely}) at x = {x_load:g}.",
                "Material: each element has a density rho in [0, 1]; Young's modulus E = 1e-9 + rho^3 * (1 - 1e-9), Poisson ratio 0.3",
                "  (SIMP, penalty 3); linear elasticity, plane stress, bilinear square elements.",
                "Objective: minimise the compliance c = f.u (the work done by the load).",
                f"Constraint: mean density = {float(c['volfrac']):.4f} within +-{VOLFRAC_TOL} (feasible only if |mean - {float(c['volfrac']):.4f}| < {VOLFRAC_TOL}).",
                f"Case parameter: minimum feature length rmin = {float(c['rmin']):g} elements (an EngiBench condition; the compliance solve evaluates the densities as given).",
            ]
        )

    def _simulate(self, rho: np.ndarray) -> np.ndarray:
        self.problem.reset()  # EngiBench caches the load set-up per instance; reset like EngiOpt does
        return self.problem.simulate(rho, config=dict(self.conditions))

    def _display_rows(self, rho: np.ndarray) -> np.ndarray:
        return self._block_mean(rho, self._stride())  # image rows already run top -> bottom


# ---------------------------------------------------------------------------
# HeatConduction2D
# ---------------------------------------------------------------------------


class HeatConduction2DEnv(_EngiBenchEnv):
    family = "engibench_heatconduction2d"
    grammar_id = "engibench_heatconduction2d_regions_v1"
    problem_key = "heatconduction2d"
    volume_condition = "volume"
    objective_name = "thermal compliance"
    objective_units = "(nondimensional)"
    density_word = "conductive-material fraction"
    point_word = "node"
    default_stride = 3
    solver_label = "EngiBench HeatConduction2D solve (FEniCS P1, 100 x 100 mesh, dolfin-adjoint container)"

    def __init__(self, workdir: str | None = None, view_stride: int | None = None, sif_path: str | None = None) -> None:
        super().__init__(workdir=workdir, view_stride=view_stride)
        self.sif_path = sif_path

    def _setup_grid(self) -> None:
        n = int(self.problem.config.resolution)
        self.n = n
        self.width = self.height = 1.0
        g = np.arange(n) / (n - 1)
        self.X, self.Y = np.meshgrid(g, g, indexing="ij")  # axis 0 = x, axis 1 = y
        self.filter_range = (0.01, 0.1)
        if self.workdir and self.sif_path:
            os.makedirs(self.workdir, exist_ok=True)
            link = os.path.join(self.workdir, "pyadjoint_master.sif")
            if not os.path.exists(link):
                os.symlink(self.sif_path, link)

    def grammar(self) -> list[VerbSpec]:
        xy = "x, y in [0, 1] (unit square; x right, y up)"
        return [
            VerbSpec("SET_RECT", [("x0", "float", xy), ("y0", "float", xy), ("x1", "float", xy), ("y1", "float", xy), ("a", "float", "[0, 1]")],
                     "Set the material fraction of every node in the rectangle to a."),
            VerbSpec("SET_DISK", [("cx", "float", xy), ("cy", "float", xy), ("r", "float", "> 0"), ("a", "float", "[0, 1]")],
                     "Set the material fraction of every node in the disk to a."),
            VerbSpec("ADD_CHANNEL", [("x0", "float", xy), ("y0", "float", xy), ("x1", "float", xy), ("y1", "float", xy), ("width", "float", "> 0"), ("a", "float", "[0, 1]")],
                     "Straight conductive channel: set to a every node within width/2 of the segment (x0,y0)-(x1,y1). a = 0 cuts a gap.",
                     defaults={"a": 1.0}),
            VerbSpec("SCALE_RECT", [("x0", "float", xy), ("y0", "float", xy), ("x1", "float", xy), ("y1", "float", xy), ("factor", "float", "[0, 10]")],
                     "Multiply the material fractions in the rectangle by factor (clipped to [0, 1])."),
            VerbSpec("FILTER", [("radius", "float", "[0.01, 0.1]")],
                     "Smooth the whole field with the cone filter of the given radius."),
            VerbSpec("THRESHOLD", [("t", "float", "(0, 1)")],
                     "Make the design binary: 1 where the fraction >= t, else 0."),
            VerbSpec("MATCH_VOLUME", [("v", "float", "(0, 1); default = the volume target")],
                     "Add one uniform offset to every node value (clipped to [0, 1]) so that the mean equals v (omitted: the target).",
                     optional=("v",)),
        ]

    def brief(self) -> str:
        c = self.conditions
        w = float(c["length"])
        lo, hi = 0.5 - w / 2, 0.5 + w / 2
        return "\n".join(
            [
                "DESIGN BRIEF: 2-D heat-conduction layout (EngiBench HeatConduction2D)",
                f"Domain: unit square, x = 0..1 to the right, y = 0..1 upward. The design is the fraction a in [0, 1] of highly conductive material,",
                f"  given at the {self.n} x {self.n} nodes of a uniform grid (spacing {1 / (self.n - 1):g}) and interpolated linearly (P1 elements, {self.n - 1} x {self.n - 1} mesh).",
                "Physics: steady heat conduction -div(k(a) grad T) = f with a uniform heat source f = 0.01 everywhere;",
                "  conductivity k(a) = 1e-3 + (1 - 1e-3) * a^5.",
                f"Boundaries: T = 0 on the left edge, the top edge, the right edge, and the bottom edge outside {lo:.3f} <= x <= {hi:.3f};",
                f"  that bottom window (length {w:g}) is insulated (zero heat flux).",
                "Objective: minimise the thermal compliance J = integral of f*T over the domain (+ 1e-8 * integral of |grad a|^2, as the solver computes it).",
                f"Constraint: mean of the node values = {float(c['volume']):.4f} within +-{VOLFRAC_TOL} (feasible only if |mean - {float(c['volume']):.4f}| < {VOLFRAC_TOL}).",
            ]
        )

    def _simulate(self, rho: np.ndarray) -> np.ndarray:
        if os.environ.get("CONTAINER_RUNTIME", "").lower() == "enroot":
            use_enroot_runtime(os.environ.get("ENGIBENCH_ENROOT_CONTAINER", "pyadjoint_master"))
        with self._in_workdir(), self._solver_output_to_log():
            self.problem.reset()
            return self.problem.simulate(rho, config=dict(self.conditions))

    @contextlib.contextmanager
    def _solver_output_to_log(self):
        """The container's FEniCS/IPOPT console output goes to <workdir>/solver.log, not the caller's stdout."""
        if not self.workdir:
            yield
            return
        import sys

        sys.stdout.flush()
        sys.stderr.flush()
        saved = (os.dup(1), os.dup(2))
        fd = os.open(os.path.join(self.workdir, "solver.log"), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        os.dup2(fd, 1)
        os.dup2(fd, 2)
        try:
            yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            for f in (fd, *saved):
                os.close(f)

    def _display_rows(self, rho: np.ndarray) -> np.ndarray:
        img = rho.T[::-1, :]  # rows = y from top (y = 1) to bottom, columns = x
        return self._block_mean(img, self._stride())


ENVS: dict[str, Callable[..., _EngiBenchEnv]] = {
    Beams2DEnv.family: Beams2DEnv,
    HeatConduction2DEnv.family: HeatConduction2DEnv,
}


def get_env(family: str, **kw: Any) -> _EngiBenchEnv:
    return ENVS[family](**kw)
