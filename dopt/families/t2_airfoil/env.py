"""T2: airfoil shaping, XFOIL 6.99 (Drela, GPL) as the solver of record.

Shape: Kulfan CST, class function C(x) = sqrt(x) (1 - x), Bernstein order
N = 5 on each surface, fixed trailing-edge thickness:
    y_u = C(x) sum_i A_u,i K_i x^i (1-x)^(N-i) + x dte/2
    y_l = C(x) sum_i A_l,i K_i x^i (1-x)^(N-i) - x dte/2
Camber / thickness split (exact, CST is linear): c_i = (A_u,i + A_l,i)/2,
t_i = (A_u,i - A_l,i)/2. Leading-edge radius r_le = t_0^2 / 2.

Native verbs:
    MOVE_CP(side, i, dy)   control point i = 1..5 of a surface; the surface
                           rises by dy (chord fractions) at the point's station
                           x_i (the peak of its Bernstein bump), smoothly around it
    SCALE_THICKNESS(scale) multiply the parent design's thickness distribution by
                           scale (relative; repeated scales compound; LE radius x scale^2)
    SET_CAMBER(m, p)       mean line replaced by the NACA 4-digit mean line
                           (max camber m at p), least-squares in CST, thickness kept
    SET_LE_RADIUS(r)       leading-edge radius r (chord fractions), camber kept
Objective: L/D = CL/CD at the stated (Re, Mach, alpha, Ncrit).
Constraints: CL >= CL_min, max t/c >= t_min, CM >= CM_min (quarter chord).
"""

from __future__ import annotations

import copy
import math
import os
import re
import shutil
import subprocess
import tempfile
from math import comb
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ...env import ArgSpec, Edit, Result, VectorSpace, VerbSpec
from ..common import (FamilyEnv, constraint, make_record, num, seed_for, static_problem,
                      witness_entry)

FAMILY = "T2"
N_CST = 5
BUDGET_B = 40
XFOIL_VERSION = "6.99"
N_PANEL = 160
X_STATIONS = None
XFOIL_CPU_LIMIT = 60          # RLIMIT_CPU per XFOIL process (load-independent cut-off)
XFOIL_WALL_BACKSTOP = 600     # wall-clock backstop only
IMPROVE_EVALS = 480           # better-witness pattern search (3x the v1-v3 160 calls)
NOT_CONVERGED = "XFOIL viscous solution did not converge at alpha = %g deg"


def _cpu_limit():
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (XFOIL_CPU_LIMIT, XFOIL_CPU_LIMIT + 5))


def xfoil_path() -> str:
    p = os.environ.get("DOPT_XFOIL")
    if p:
        return p
    for c in ("/trace/home/wxu2/dopt/envs/bin/xfoil", shutil.which("xfoil") or ""):
        if c and os.path.exists(c):
            return c
    return "xfoil"


def _bern(x: np.ndarray, n: int = N_CST) -> np.ndarray:
    return np.stack([comb(n, i) * x ** i * (1 - x) ** (n - i) for i in range(n + 1)], axis=1)


def _class(x: np.ndarray) -> np.ndarray:
    return np.sqrt(x) * (1.0 - x)


def _stations() -> np.ndarray:
    """x of the peak of C(x) B_i(x) for i = 0..N (i = 0 at the leading edge)."""
    global X_STATIONS
    if X_STATIONS is None:
        x = np.linspace(1e-6, 1 - 1e-6, 20001)
        f = _class(x)[:, None] * _bern(x)
        X_STATIONS = x[np.argmax(f, axis=0)]
    return X_STATIONS


def surfaces(d: dict, x: np.ndarray, dte: float) -> Tuple[np.ndarray, np.ndarray]:
    B = _bern(x)
    C = _class(x)
    yu = C * (B @ np.asarray(d["upper"])) + x * dte / 2
    yl = C * (B @ np.asarray(d["lower"])) - x * dte / 2
    return yu, yl


def cosine_x(n: int = 121) -> np.ndarray:
    b = np.linspace(0.0, math.pi, n)
    return 0.5 * (1.0 - np.cos(b))


def geometry(d: dict, dte: float) -> Dict[str, float]:
    x = cosine_x(801)
    yu, yl = surfaces(d, x, dte)
    t = yu - yl
    c = 0.5 * (yu + yl)
    i, j = int(np.argmax(t)), int(np.argmax(np.abs(c)))
    t0 = 0.5 * (d["upper"][0] - d["lower"][0])
    inner = (x > 0.002) & (x < 0.998)
    return {"t_max": float(t[i]), "x_t_max": float(x[i]), "camber_max": float(c[j]),
            "x_camber_max": float(x[j]), "le_radius": float(t0 * t0 / 2.0),
            "t_min_inner": float(t[inner].min()), "te_thickness": dte}


def naca4_cst(m: float, p: float, t: float, dte: float) -> dict:
    """Least-squares CST fit of a NACA 4-digit section (closed-TE thickness
    form, then the fixed TE thickness of this family added)."""
    x = cosine_x(301)[1:-1]
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4)
    yc = _naca_mean(x, m, p)
    A = _class(x)[:, None] * _bern(x)
    cu, *_ = np.linalg.lstsq(A, yc + yt - x * dte / 2, rcond=None)
    cl, *_ = np.linalg.lstsq(A, yc - yt + x * dte / 2, rcond=None)
    return {"upper": [round(float(v), 6) for v in cu], "lower": [round(float(v), 6) for v in cl]}


def _naca_mean(x, m, p):
    if m <= 0 or p <= 0:
        return np.zeros_like(x)
    return np.where(x < p, m / p ** 2 * (2 * p * x - x ** 2),
                    m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x ** 2))


def _camber_coefs(m, p) -> np.ndarray:
    x = cosine_x(301)[1:-1]
    A = _class(x)[:, None] * _bern(x)
    c, *_ = np.linalg.lstsq(A, _naca_mean(x, m, p), rcond=None)
    return c


_f = num


class AirfoilEnv(FamilyEnv):
    family = FAMILY

    def load(self, problem: dict) -> None:
        super().load(problem)
        self.sp = problem["spec"]
        self.dte = float(self.sp["te_thickness"])
        self.xs = _stations()
        sp = self.sp
        self.solver = {"name": "XFOIL", "version": XFOIL_VERSION,
                       "settings": {"Re": sp["Re"], "Mach": sp["Mach"], "alpha_deg": sp["alpha_deg"],
                                    "Ncrit": sp["ncrit"], "panels": N_PANEL, "iter": 250,
                                    "alpha_ramp_step_deg": 1.0,
                                    "retry": "second fresh process with a 0.5 deg alpha ramp",
                                    "process": "fresh per call", "cpu_limit_s": XFOIL_CPU_LIMIT,
                                    "wall_backstop_s": XFOIL_WALL_BACKSTOP}}

    # ---------------------------------------------------------------- grammar
    def grammar(self) -> List[VerbSpec]:
        st = ", ".join("%d at x=%.3f" % (i, self.xs[i]) for i in range(1, N_CST + 1))
        return [
            VerbSpec("MOVE_CP", (ArgSpec("side", "enum", choices=("upper", "lower")),
                                 ArgSpec("i", "int", "", 1, N_CST, doc="control point (%s)" % st),
                                 ArgSpec("dy", "float", "chord", -0.03, 0.03)),
                     "raise (dy > 0) or lower one surface by dy at a control point's station, "
                     "smoothly around it"),
            VerbSpec("SCALE_THICKNESS", (ArgSpec("scale", "float", "", 0.5, 2.0),),
                     "multiply the PARENT design's thickness distribution by scale (relative; repeated "
                     "scales compound; LE radius scales by scale^2)"),
            VerbSpec("SET_CAMBER", (ArgSpec("m", "float", "chord", 0.0, 0.09),
                                    ArgSpec("p", "float", "chord", 0.15, 0.7)),
                     "replace the mean line by the NACA 4-digit mean line with maximum camber m at x = p; "
                     "the thickness distribution is kept"),
            VerbSpec("SET_LE_RADIUS", (ArgSpec("r", "float", "chord", 0.002, 0.04),),
                     "set the leading-edge radius; the camber line is kept"),
        ]

    def apply_edit(self, d: dict, e: Edit) -> Tuple[Optional[dict], Optional[str]]:
        v, a = e.verb, e.args
        u, l = np.asarray(d["upper"], float), np.asarray(d["lower"], float)
        c, t = 0.5 * (u + l), 0.5 * (u - l)
        if v == "MOVE_CP":
            i, dy = int(a[1]), float(a[2])
            xi = float(self.xs[i])
            bump = _class(np.array([xi]))[0] * _bern(np.array([xi]))[0, i]
            (u if a[0] == "upper" else l)[i] += dy / bump
        elif v == "SCALE_THICKNESS":
            s = float(a[0])
            u, l = c + s * t, c - s * t
        elif v == "SET_CAMBER":
            cn = _camber_coefs(float(a[0]), float(a[1]))
            u, l = cn + t, cn - t
        elif v == "SET_LE_RADIUS":
            t0 = math.sqrt(2.0 * float(a[0]))
            u[0], l[0] = c[0] + t0, c[0] - t0
        else:
            return None, "unknown verb %s" % v
        d["upper"] = [float(x) for x in u]
        d["lower"] = [float(x) for x in l]
        return d, None

    def check_design(self, d: dict) -> Optional[str]:
        g = geometry(d, self.dte)
        if g["t_min_inner"] <= 0.0:
            return "upper and lower surfaces cross (thickness <= 0 at some x)"
        if g["t_max"] > 0.35:
            return "maximum thickness %.3f above 0.35 chord" % g["t_max"]
        if 0.5 * (d["upper"][0] - d["lower"][0]) <= 0:
            return "leading-edge radius must be positive"
        return None

    # ----------------------------------------------------------------- solve
    def coordinates(self, d: dict, n: int = 121) -> np.ndarray:
        x = cosine_x(n)
        yu, yl = surfaces(d, x, self.dte)
        up = np.stack([x[::-1], yu[::-1]], axis=1)
        lo = np.stack([x[1:], yl[1:]], axis=1)
        return np.concatenate([up, lo], axis=0)

    def _run_xfoil(self, d: dict, alphas: List[float]):
        """One fresh XFOIL process (no warm start carried between calls)."""
        sp = self.sp
        tmp = tempfile.mkdtemp(prefix="xf_")
        try:
            with open(os.path.join(tmp, "af.dat"), "w") as fh:
                fh.write("dopt\n")
                for x, y in self.coordinates(d):
                    fh.write("%.7f %.7f\n" % (x, y))
            cmd = ["PLOP", "G F", "", "LOAD af.dat", "PANE",
                   "OPER", "VISC %g" % sp["Re"], "MACH %g" % sp["Mach"], "VPAR",
                   "N %g" % sp["ncrit"], "", "ITER 250", "PACC", "polar.txt", ""]
            cmd += ["ALFA %.4f" % a for a in alphas]
            cmd += ["PACC", "CPWR cp.txt", "", "QUIT"]
            try:
                # CPU-time limit (SIGXCPU) instead of a wall timeout: the cut-off does not
                # depend on node load; the wall timeout is only a backstop
                p = subprocess.run([xfoil_path()], input="\n".join(cmd) + "\n", cwd=tmp,
                                   capture_output=True, text=True, timeout=XFOIL_WALL_BACKSTOP,
                                   preexec_fn=_cpu_limit)
                out = p.stdout
            except subprocess.TimeoutExpired:
                return None, [], []
            polar = []
            pf = os.path.join(tmp, "polar.txt")
            if os.path.exists(pf):
                seen = False
                for line in open(pf):
                    if line.strip().startswith("------"):
                        seen = True
                        continue
                    if seen and line.strip():
                        try:
                            polar.append([float(v) for v in line.split()[:7]])
                        except ValueError:
                            pass
            cp = []
            cf = os.path.join(tmp, "cp.txt")
            if os.path.exists(cf):
                for line in open(cf):
                    if line.strip() and not line.lstrip().startswith("#"):
                        try:
                            vals = [float(s) for s in line.split()]
                            cp.append([vals[0], vals[-1]])
                        except ValueError:
                            pass
            return out, polar, cp
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def _solve(self, d: dict) -> Result:
        sp = self.sp
        a_t = float(sp["alpha_deg"])
        n = max(1, int(math.ceil(abs(a_t) / 1.0)))
        out, polar, cp = self._run_xfoil(d, [a_t * k / n for k in range(0, n + 1)])
        row = None if out is None else next((r for r in polar if abs(r[0] - a_t) < 1e-3), None)
        attempts = 1
        if row is None:            # second fresh process, finer alpha ramp
            attempts = 2
            n2 = max(2, int(math.ceil(abs(a_t) / 0.5)))
            out, polar, cp = self._run_xfoil(d, [a_t * k / n2 for k in range(0, n2 + 1)])
            row = None if out is None else next((r for r in polar if abs(r[0] - a_t) < 1e-3), None)
        g = geometry(d, self.dte)
        xf_geo = {}
        m = re.search(r"Max thickness\s*=\s*([-\d.Ee+]+)\s+at x =\s*([-\d.Ee+]+)", out or "")
        if m:
            xf_geo["t_max"], xf_geo["x_t_max"] = float(m.group(1)), float(m.group(2))
        m = re.search(r"Max camber\s*=\s*([-\d.Ee+]+)\s+at x =\s*([-\d.Ee+]+)", out or "")
        if m:
            xf_geo["camber_max"], xf_geo["x_camber_max"] = float(m.group(1)), float(m.group(2))
        native = {"geometry": g, "xfoil_geometry": xf_geo, "polar": polar, "attempts": attempts,
                  "condition": {"Re": sp["Re"], "Mach": sp["Mach"], "alpha": a_t, "Ncrit": sp["ncrit"]}}
        tcon = constraint("t_max", ">=", g["t_max"], float(sp["t_min"]), "chord")
        if row is None:
            native["cp"] = []
            why = NOT_CONVERGED % a_t        # the same text for a cut-off run
            cons = [constraint("CL", ">=", None, float(sp["cl_min"])), tcon,
                    constraint("CM", ">=", None, float(sp["cm_min"]))]
            return Result(None, cons, False, {"native": native}, why, 0.0)
        a, cl, cd, cdp, cm, xtr_t, xtr_b = row
        ld = cl / cd if cd > 0 else None
        native.update({"cl": cl, "cd": cd, "cdp": cdp, "cm": cm, "xtr_top": xtr_t, "xtr_bot": xtr_b,
                       "cp": cp})
        cons = [constraint("CL", ">=", cl, float(sp["cl_min"])), tcon,
                constraint("CM", ">=", cm, float(sp["cm_min"]))]
        if ld is None:
            return Result(None, cons, False, {"native": native}, "XFOIL returned CD <= 0", 0.0)
        return Result(float(ld), cons, all(c.satisfied for c in cons), {"native": native}, None, 0.0)

    # ---------------------------------------------------------------- render
    def render(self, res: Result) -> str:
        n = res.diagnostics.get("native") or {}
        c = n.get("condition", {})
        out = ["XFOIL %s  viscous analysis  Re = %s  Mach = %s  Ncrit = %s  alpha = %s deg" % (
            XFOIL_VERSION, _f(c.get("Re")), _f(c.get("Mach")), _f(c.get("Ncrit")), _f(c.get("alpha")))]
        g = n.get("geometry", {})
        xg = n.get("xfoil_geometry", {})
        if g:
            out.append("Geometry: max thickness %s at x = %s; max camber %s at x = %s; LE radius %s; "
                       "TE thickness %s" % (_f(xg.get("t_max", g["t_max"])), _f(xg.get("x_t_max", g["x_t_max"]), 3),
                                            _f(xg.get("camber_max", g["camber_max"])),
                                            _f(xg.get("x_camber_max", g["x_camber_max"]), 3),
                                            _f(g["le_radius"]), _f(g["te_thickness"])))
        if "cl" not in n:
            out.append("NO CONVERGED POINT: %s" % (res.failure or "solver failure"))
            if n.get("polar"):
                out.append("converged points of the alpha ramp: " + "; ".join(
                    "a %s CL %s CD %s" % (_f(r[0]), _f(r[1]), _f(r[2])) for r in n["polar"]))
            out.append("t_max  >= %s : %s" % (_f(res.constraints[1].limit), _f(res.constraints[1].value)))
            out.append("FEASIBLE: no")
            return "\n".join(out)
        out.append("   alpha    CL        CD       CDp       CM     Top_Xtr  Bot_Xtr")
        out.append("  %6.3f  %7.4f  %8.5f  %8.5f  %7.4f  %6.4f  %6.4f" % (
            c["alpha"], n["cl"], n["cd"], n["cdp"], n["cm"], n["xtr_top"], n["xtr_bot"]))
        out.append("L/D = %s" % _f(res.objective, 5))
        cp = n.get("cp") or []
        if cp:
            arr = np.asarray(cp)
            ile = int(np.argmin(arr[:, 0]))
            up, lo = arr[: ile + 1][::-1], arr[ile:]
            stn = [0.0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
            out.append("Cp      x: " + " ".join("%6.3f" % x for x in stn))
            out.append("Cp  upper: " + " ".join("%6.3f" % float(np.interp(x, up[:, 0], up[:, 1])) for x in stn))
            out.append("Cp  lower: " + " ".join("%6.3f" % float(np.interp(x, lo[:, 0], lo[:, 1])) for x in stn))
        for k in res.constraints:
            out.append("%-6s %s %s : %s %s (margin %+.4f)" % (k.name, k.op, _f(k.limit), _f(k.value),
                                                              "ok" if k.satisfied else "VIOLATED", k.margin))
        out.append("FEASIBLE: %s" % ("yes" if res.feasible else "no"))
        return "\n".join(out)

    def describe(self, d: dict) -> str:
        g = geometry(d, self.dte)
        u, l = np.asarray(d["upper"]), np.asarray(d["lower"])
        x = np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        yu, yl = surfaces(d, x, self.dte)
        return "\n".join([
            "DESIGN (CST order %d; control points 1..%d at x = %s)" % (
                N_CST, N_CST, ", ".join("%.3f" % v for v in self.xs[1:])),
            "upper A = [%s]" % ", ".join("%.6g" % v for v in u),
            "lower A = [%s]" % ", ".join("%.6g" % v for v in l),
            "x:       " + " ".join("%7.3f" % v for v in x),
            "y upper: " + " ".join("%7.4f" % v for v in yu),
            "y lower: " + " ".join("%7.4f" % v for v in yl),
            "max t/c %.4f at x %.3f; max camber %.4f at x %.3f; LE radius %.5f" % (
                g["t_max"], g["x_t_max"], g["camber_max"], g["x_camber_max"], g["le_radius"])])

    # ------------------------------------------------------- comparator helpers
    def legal_edits(self, d: dict, rng=None) -> List[Edit]:
        out = []
        for side in ("upper", "lower"):
            for i in range(1, N_CST + 1):
                for dy in (-0.004, 0.004):
                    out.append(Edit("MOVE_CP", (side, i, dy)))
        for s in (0.95, 1.05):
            out.append(Edit("SCALE_THICKNESS", (s,)))
        g = geometry(d, self.dte)
        for f in (0.8, 1.25):
            r = round(g["le_radius"] * f, 5)
            if 0.002 <= r <= 0.04:
                out.append(Edit("SET_LE_RADIUS", (r,)))
        m0 = round(min(0.09, max(0.0, g["camber_max"])), 4)
        p0 = round(min(0.7, max(0.15, g["x_camber_max"])), 3)
        for m, p in ((m0 + 0.005, p0), (m0 - 0.005, p0), (m0, p0 + 0.05), (m0, p0 - 0.05)):
            if 0.0 <= m <= 0.09 and 0.15 <= p <= 0.7:
                out.append(Edit("SET_CAMBER", (round(m, 4), round(p, 3))))
        return [e for e in out if self.apply(d, e)[0] is not None]

    def vector_space(self, d: dict) -> VectorSpace:
        ref = self.problem.get("design0", d)
        names, lo, hi = [], [], []
        for side in ("upper", "lower"):
            for i in range(N_CST + 1):
                names.append("%s_A%d" % (side, i))
                lo.append(float(ref[side][i]) - 0.25)
                hi.append(float(ref[side][i]) + 0.25)
        k = len(names)
        return VectorSpace(names, lo, hi, ["cont"] * k, [False] * k)

    def to_vector(self, d: dict) -> List[float]:
        return [float(v) for v in d["upper"]] + [float(v) for v in d["lower"]]

    def from_vector(self, x: Sequence[float], template: dict) -> dict:
        n = N_CST + 1
        return {"upper": [float(v) for v in x[:n]], "lower": [float(v) for v in x[n:2 * n]]}

    def brief(self) -> str:
        sp = self.sp
        return "\n".join([
            "DESIGN BRIEF: 2-D airfoil section, chord 1.",
            "CONDITION: Re = %g, Mach = %g, angle of attack %g deg, transition by e^N with Ncrit = %g "
            "(free transition)." % (sp["Re"], sp["Mach"], sp["alpha_deg"], sp["ncrit"]),
            "SHAPE: CST (class function sqrt(x)(1-x), Bernstein order %d) on each surface; trailing-edge "
            "thickness fixed at %g chord. Control points 1..%d of each surface sit at x = %s; the "
            "leading-edge radius is set separately." % (
                N_CST, self.dte, N_CST, ", ".join("%.3f" % v for v in self.xs[1:])),
            "REQUIREMENTS: CL >= %g; maximum thickness t/c >= %g; quarter-chord CM >= %g." % (
                sp["cl_min"], sp["t_min"], sp["cm_min"]),
            "INVALID: surfaces crossing, t/c above 0.35, or no converged viscous solution at the condition.",
            "OBJECTIVE: maximise L/D = CL / CD at the condition.",
            "Solver: XFOIL %s viscous-inviscid panel method, %d panels." % (XFOIL_VERSION, N_PANEL),
        ])

    # ------------------------------------------------------------ witnesses
    def evaluate(self, d):
        r = self.solve(d)
        return r.feasible, (r.objective if r.objective is not None else -1e9), r

    def naca_reference(self, t_req: float) -> Optional[dict]:
        """Ordinary witness: the best feasible NACA 4-digit section on a coarse
        catalogue grid at the thickness the brief requires (+0.005)."""
        best = None
        t = round(t_req + 0.005, 3)
        for m in (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06):
            for p in ((0.4,) if m == 0 else (0.3, 0.4, 0.5)):
                d = naca4_cst(m, p, t, self.dte)
                if self.check_design(d):
                    continue
                ok, ld, _ = self.evaluate(d)
                if ok and (best is None or ld > best[0]):
                    best = (ld, d, (m, p, t))
        return None if best is None else best[1]

    def improve(self, d: dict, rng: np.random.Generator, evals: int = IMPROVE_EVALS) -> dict:
        """Better witness: pattern search on the 12 CST coefficients (steps
        halve on failure), keeping only feasible L/D gains."""
        ok, ld, _ = self.evaluate(d)
        if not ok:
            return d
        cur = copy.deepcopy(d)
        step = 0.02
        used = 0
        while used < evals and step > 1e-3:
            gained = False
            for side in ("upper", "lower"):
                for i in range(N_CST + 1):
                    for sgn in (1.0, -1.0):
                        e = copy.deepcopy(cur)
                        e[side][i] = round(e[side][i] + sgn * step, 6)
                        if self.check_design(e):
                            continue
                        o, l2, _ = self.evaluate(e)
                        used += 1
                        if o and l2 > ld + 1e-6:
                            cur, ld, gained = e, l2, True
                            break
                    if used >= evals:
                        break
                if used >= evals:
                    break
            if not gained:
                step *= 0.5
        return cur


# ---------------------------------------------------------------------------
# generator
# ---------------------------------------------------------------------------

OBJECTIVE = {"name": "L/D", "units": "", "direction": "max"}


def make_problem(index: int, split: str = "train", base_seed: int = 20261202,
                 witnesses: bool = True) -> dict:
    seed = seed_for(FAMILY, index, base_seed)
    rng = np.random.default_rng(seed)
    for attempt in range(12):
        rec = _try(index, rng, split, seed, attempt, witnesses)
        if rec is not None:
            return rec
    raise RuntimeError("T2 generator: no acceptable problem for index %d" % index)


def _try(index, rng, split, seed, attempt, witnesses):
    # AirfRANS-like conditions (Re 2e6-6e6, NACA 4-digit starts), incompressible-ish Mach
    m0 = float(round(rng.uniform(0.0, 0.06), 3))
    p0 = float(round(rng.uniform(0.2, 0.6), 2))
    t0 = float(round(rng.uniform(0.08, 0.18), 3))
    spec = {"Re": float(round(rng.uniform(2e6, 6e6), -4)), "Mach": float(round(rng.uniform(0.05, 0.3), 2)),
            "alpha_deg": float(round(rng.uniform(1.0, 6.0), 1)), "ncrit": 9.0,
            "te_thickness": 0.0025, "start_naca": [m0, p0, t0]}
    pid = "T2_naca_%04d" % index
    env = AirfoilEnv()
    spec.update({"cl_min": 0.01, "t_min": 0.01, "cm_min": -1.0})
    env.load(static_problem(pid, FAMILY, spec, {"name": "XFOIL"}, OBJECTIVE, []))
    d0 = naca4_cst(m0, p0, t0, spec["te_thickness"])
    if env.check_design(d0):
        return None
    r0 = env.solve(d0)
    n0 = r0.diagnostics.get("native", {})
    if n0.get("cl") is None:
        return None
    cl0, cm0 = n0["cl"], n0["cm"]
    start = "repair" if rng.random() < 0.5 else "headroom"
    if start == "repair":
        # the start misses the lift and/or thickness requirement
        spec["cl_min"] = float(round(cl0 + rng.uniform(0.08, 0.3), 3))
        spec["t_min"] = float(round(t0 + (rng.uniform(0.005, 0.02) if rng.random() < 0.5 else -0.01), 3))
    else:
        spec["cl_min"] = float(max(0.05, round(cl0 - rng.uniform(0.05, 0.2), 3)))
        spec["t_min"] = float(round(t0 - rng.uniform(0.0, 0.02), 3))
    spec["t_min"] = float(max(0.06, spec["t_min"]))
    spec["cm_min"] = float(round(min(cm0, -0.02) - rng.uniform(0.02, 0.06), 3))
    cons = [{"name": "CL", "op": ">=", "limit": spec["cl_min"], "units": ""},
            {"name": "t_max", "op": ">=", "limit": spec["t_min"], "units": "chord"},
            {"name": "CM", "op": ">=", "limit": spec["cm_min"], "units": ""}]
    env.load(static_problem(pid, FAMILY, spec, {"name": "XFOIL"}, OBJECTIVE, cons))
    r0 = env.solve(d0)
    if (start == "repair") == r0.feasible:
        return None
    wit = {}
    if witnesses:
        ordinary = env.naca_reference(spec["t_min"])
        if ordinary is None:
            return None
        better = env.improve(ordinary, np.random.default_rng(seed + 1))
        bo = env.solve(better)
        oo = env.solve(ordinary)
        if not (bo.feasible and oo.feasible):
            return None
        if not bo.objective > oo.objective:       # better must be strictly better (q is a ratio)
            return None
        wit = {"ordinary": witness_entry(env, ordinary, "best feasible NACA 4-digit section on the "
                                         "catalogue grid m 0..6%, p 0.3/0.4/0.5 at t = t_min + 0.005"),
               "better": witness_entry(env, better, "ordinary + pattern search on the 12 CST "
                                       "coefficients (%d XFOIL calls), feasible L/D gains only" % IMPROVE_EVALS)}
    row_id = "NACA %d%d%02d" % (round(m0 * 100), round(p0 * 10), round(t0 * 100))
    return make_record(
        env, problem_id=pid, family=FAMILY, split=split,
        group_id="T2/naca4/" + row_id,             # the start section (about 385 groups)
        source={"name": "AirfRANS-style NACA 4-digit start, re-evaluated in XFOIL",
                "url": "https://github.com/Extrality/AirfRANS", "licence": "ODbL-1.0 (conditions only)",
                "row_id": row_id},
        generator={"name": "t2_airfoil.make_problem", "version": "v1", "seed": seed, "index": index,
                   "attempt": attempt, "start": start},
        spec=spec, brief_text=env.brief(), design0=d0, objective=OBJECTIVE, constraints=cons,
        validity_envelope={"geometry": "no crossing, t/c <= 0.35", "solver": "converged viscous point"},
        budget_B=BUDGET_B, witnesses=wit, extra={"start": start})
