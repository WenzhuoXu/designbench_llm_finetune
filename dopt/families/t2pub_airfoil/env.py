"""T2pub: the published low-speed airfoil drag problem of Adler, Gray and Martins (2022 sweep, CMPLXFOIL
tutorial bounds), XFOIL 6.99 as the solver of record. It replaces the in-house T2 statement.

Problem (as the sources state it):
    minimise CD at CL = 0.5, Mach 0.3, free transition (e^N, Ncrit 9), Re per instance
    design variables: pygeo DVGeometryCST weights, 4 per surface (Bernstein order 3), class function
        sqrt(x)(1-x), the first lower weight equal to minus the first upper weight, trailing edge fixed at
        +-0.00126 chord (the NACA 0012 file's); bounds upper [-0.1, 0.5], lower [-0.5, 0.1]
    constraints: thickness >= 0.25 of the initial NACA 0012's at 100 stations; area >= 0.85 of the initial;
        leading-edge radius >= 0.85 of the initial; angle of attack in [-10, 10] deg
    start: NACA 0012 (least-squares CST fit)
Instances vary only Re, inside the sweep of the source (4e5 to 1e7 at Mach 0.3, CL 0.5).

Reading of record: every call solves the design with XFOIL at 284 panels (the source's paneling) and at 160
panels. A design is feasible only when it is feasible at both; its objective is the larger of the two CDs.
When the 284-panel solution does not converge the design is already infeasible and the 160-panel solve is
not run.

Solver details are those of t2pub.py (analysis/b27_eval_20261207/T2_PUBLISHED_PROBLEMS_20261212.md):
one fresh XFOIL process runs the point; if it fails, a second process runs it again from a fresh boundary
layer (INIT); ITER 100 (the CMPLXFOIL default); 60 s of CPU per process.

Native verbs (each writes values exactly or is refused; a design outside the published bounds is refused):
    SET_WEIGHT(side, i, value)   set CST weight i of a surface (upper 0..3, lower 1..3; lower 0 = -upper 0)
    MOVE_CP(side, i, dy)         raise a surface by dy (chord) at control point i's station (i = 1..3)
    SCALE_THICKNESS(scale)       multiply the thickness weights by scale (camber weights kept)
    SET_CAMBER(m, p)             camber weights from the NACA 4-digit mean line (m at x = p), least squares
    SET_LE_RADIUS(r)             analytic CST leading-edge radius r = u0^2 / 2 (sets upper 0 and lower 0)
"""

from __future__ import annotations

import copy
import math
import os
import re
import resource
import shutil
import subprocess
import tempfile
from math import comb
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ...env import ArgSpec, Edit, Result, VectorSpace, VerbSpec
from ..common import FamilyEnv, constraint, make_record, num, static_problem, witness_entry

FAMILY = "T2pub"
XFOIL_VERSION = "6.99"
BUDGET_B = 40
MACH = 0.3
CL_TARGET = 0.5
NCRIT = 9.0
ITER = 100                      # CMPLXFOIL default maxIters
PANELS = (284, 160)             # the source's paneling first, then the second paneling of the reading of record
YTE = 0.00126                   # trailing-edge half thickness of the NACA 0012 file
LO = np.array([-0.1] * 4 + [-0.5] * 3)
HI = np.array([0.5] * 4 + [0.1] * 3)
NAMES = ["u0", "u1", "u2", "u3", "l1", "l2", "l3"]
CPU_LIMIT = 60                  # s of CPU per XFOIL process (the T2 family's limit)
WALL_BACKSTOP = 600
RE_LO, RE_HI, N_INSTANCES = 4.0e5, 1.0e7, 60
OBJECTIVE = {"name": "CD", "units": "", "direction": "min"}
CONSTRAINTS = [
    {"name": "t_over_t0_min", "op": ">=", "limit": 0.25, "units": ""},
    {"name": "area_over_A0", "op": ">=", "limit": 0.85, "units": ""},
    {"name": "rLE_over_rLE0", "op": ">=", "limit": 0.85, "units": ""},
    {"name": "alpha_min", "op": ">=", "limit": -10.0, "units": "deg"},
    {"name": "alpha_max", "op": "<=", "limit": 10.0, "units": "deg"},
]
_f = num


# ----------------------------------------------------------------------------- shape (pygeo DVGeometryCST)
def cosspace(n):
    return 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n)))


def bern(w, x):
    n = len(w) - 1
    return sum(w[i] * comb(n, i) * x ** i * (1.0 - x) ** (n - i) for i in range(n + 1))


def cst_y(x, uw, lw, yte=YTE):
    x = np.asarray(x, float)
    C = x ** 0.5 * (1 - x)
    return C * bern(uw, x) + yte * x, C * bern(lw, x) - yte * x


def cst_fit(xs, ys, yte, n=4):
    C = xs ** 0.5 * (1 - xs)
    A = np.stack([comb(n - 1, i) * xs ** i * (1 - xs) ** (n - 1 - i) for i in range(n)], 1) * C[:, None]
    return np.linalg.lstsq(A, ys - yte * xs, rcond=None)[0]


def cst_coords(uw, lw, n=200):
    x = cosspace(n)
    yu, yl = cst_y(x, uw, lw)
    return np.concatenate([x[::-1], x[1:]]), np.concatenate([yu[::-1], yl[1:]])


def circ_radius(p1, p2, p3):
    a, b, c = np.linalg.norm(p2 - p3), np.linalg.norm(p1 - p3), np.linalg.norm(p1 - p2)
    area = 0.5 * abs((p2[0] - p1[0]) * (p3[1] - p1[1]) - (p3[0] - p1[0]) * (p2[1] - p1[1]))
    return a * b * c / (4 * area) if area > 0 else float("inf")


def naca4_sym_coords(t=0.12, n=200):
    x = cosspace(n)
    yt = 5 * t * (0.2969 * x ** 0.5 - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1015 * x ** 4)
    return np.concatenate([x[::-1], x[1:]]), np.concatenate([yt[::-1], -yt[1:]])


def naca4_coords(m, p, t, n=200):
    """NACA 4-digit section (thickness normal to the mean line, open trailing edge as the start)."""
    x = cosspace(n)
    yt = 5 * t * (0.2969 * x ** 0.5 - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1015 * x ** 4)
    if m <= 0:
        yc, dyc = np.zeros_like(x), np.zeros_like(x)
    else:
        yc = np.where(x < p, m / p ** 2 * (2 * p * x - x ** 2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x ** 2))
        dyc = np.where(x < p, 2 * m / p ** 2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    th = np.arctan(dyc)
    xu, yu = x - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = x + yt * np.sin(th), yc - yt * np.cos(th)
    return xu, yu, xl, yl


def cst_fit_tied(xu, yu, xl, yl):
    """Joint least-squares fit of upper weights u0..u3 and lower weights l1..l3 with l0 = -u0 (points with x
    outside [0, 1], which the thickness-normal construction gives near a cambered nose, are left out)."""
    ku, kl = (xu >= 0) & (xu <= 1), (xl >= 0) & (xl <= 1)
    xu, yu, xl, yl = xu[ku], yu[ku], xl[kl], yl[kl]

    def basis(x):
        C = x ** 0.5 * (1 - x)
        return np.stack([comb(3, i) * x ** i * (1 - x) ** (3 - i) for i in range(4)], 1) * C[:, None]
    Bu, Bl = basis(xu), basis(xl)
    A = np.zeros((len(xu) + len(xl), 7))
    A[:len(xu), :4] = Bu
    A[len(xu):, 0] = -Bl[:, 0]
    A[len(xu):, 4:] = Bl[:, 1:]
    rhs = np.concatenate([yu - YTE * xu, yl + YTE * xl])
    return np.linalg.lstsq(A, rhs, rcond=None)[0]


def shape(v):
    v = np.asarray(v, float)
    return v[:4], np.concatenate([[-v[0]], v[4:7]])


def design_from_v(v) -> dict:
    v = [float(q) for q in v]
    return {"upper": v[:4], "lower": [-v[0]] + v[4:7]}


def v_from_design(d: dict) -> np.ndarray:
    return np.array(list(d["upper"]) + list(d["lower"][1:]), float)


_XS = 0.0001 + np.linspace(0, 1, 100) * 0.9998


def thickness(v):
    yu, yl = cst_y(_XS, *shape(v))
    return yu - yl


def area(t):
    return float(np.trapezoid(t, _XS))


def le_radius(v):
    """Radius of the circle through the surface points at x = 0.01 and the leading-edge point (t2pub.P3._rle)."""
    uw, lw = shape(v)
    yu, yl = cst_y(np.array([0.01]), uw, lw)
    xx = np.linspace(0.0, 0.01, 2001)
    a, b = cst_y(xx, uw, lw)
    inside = (a >= 0) & (b <= 0)
    x3 = 0.0
    if not inside[1:].all():
        j = np.where(~inside[1:])[0][-1] + 1
        x3 = float(xx[j])
    return circ_radius(np.array([0.01, yu[0]]), np.array([0.01, yl[0]]), np.array([x3, 0.0]))


def _start():
    X0, Y0 = naca4_sym_coords()
    i0 = int(np.argmin(X0))
    uw = cst_fit(X0[:i0 + 1], Y0[:i0 + 1], YTE)
    lw = cst_fit(X0[i0:], Y0[i0:], -YTE)
    return np.concatenate([uw, lw[1:]])


V0 = _start()
T0 = thickness(V0)
A0 = area(T0)
R0 = le_radius(V0)


def geometry(v) -> Dict[str, float]:
    t = thickness(v)
    ratio = t / T0
    x = cosspace(401)
    yu, yl = cst_y(x, *shape(v))
    tt, cc = yu - yl, 0.5 * (yu + yl)
    i, j = int(np.argmax(tt)), int(np.argmax(np.abs(cc)))
    k = int(np.argmin(ratio))
    return {"t_over_t0_min": float(ratio.min()), "x_t_over_t0_min": float(_XS[k]), "area_over_A0": area(t) / A0,
            "rLE_over_rLE0": le_radius(v) / R0, "t_max": float(tt[i]), "x_t_max": float(x[i]),
            "camber_max": float(cc[j]), "x_camber_max": float(x[j])}


# ----------------------------------------------------------------------------- XFOIL (t2pub.py)
_NUM = r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"
RE_A = re.compile(r"a =\s*" + _NUM + r"\s+CL =\s*" + _NUM)
RE_CD = re.compile(r"Cm =\s*" + _NUM + r"\s+CD =\s*" + _NUM + r"\s+=>\s+CDf =\s*" + _NUM + r"\s+CDp =\s*" + _NUM)
RE_TR = re.compile(r"Side\s+(\d)\s+(free|forced)\s+transition at x/c =\s*" + _NUM)


def xfoil_path() -> str:
    p = os.environ.get("DOPT_XFOIL") or os.environ.get("XFOIL")
    if p:
        return p
    for c in ("/trace/home/wxu2/dopt/envs/bin/xfoil", "/trace/scratch/biosimmlab/wxu2/dopt/bin/xfoil",
              shutil.which("xfoil") or ""):
        if c and os.path.exists(c):
            return c
    return "xfoil"


def _parse(seg):
    a, cd, tr = RE_A.findall(seg), RE_CD.findall(seg), RE_TR.findall(seg)
    if not a or not cd:
        return None
    out = {"alpha": float(a[-1][0]), "CL": float(a[-1][1]), "CM": float(cd[-1][0]), "CD": float(cd[-1][1]),
           "CDf": float(cd[-1][2]), "CDp": float(cd[-1][3])}
    for s, kind, xt in tr[-2:]:
        out["xtr_top" if s == "1" else "xtr_bot"] = float(xt)
    return out


def _limit():
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_LIMIT, CPU_LIMIT + 5))


def _run(X, Y, re_, npan, fresh):
    """One XFOIL process at the CL target. Returns (point or None, cpu_s, cp)."""
    with tempfile.TemporaryDirectory(dir=os.environ.get("XF_TMP") or None) as td:
        with open(os.path.join(td, "af.dat"), "w") as f:
            f.write("af\n")
            for x, y in zip(X, Y):
                f.write("%.8f %.8f\n" % (x, y))
        c = ["PLOP", "G F", "", "LOAD af.dat", "PPAR", "N %d" % npan, "", "", "OPER",
             "VISC %.1f" % re_, "MACH %.4f" % MACH, "VPAR", "N %.2f" % NCRIT, "", "ITER %d" % ITER]
        if fresh:
            c.append("INIT")
        c += ["CL %.6f" % CL_TARGET, "ZAAQ", "CPWR cp.txt", "", "QUIT"]
        r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
        try:
            p = subprocess.run([xfoil_path()], input="\n".join(c) + "\n", capture_output=True, text=True, cwd=td,
                               timeout=WALL_BACKSTOP, preexec_fn=_limit)
            out = p.stdout
            if p.returncode != 0:
                out += "\nKILLED rc=%d\n" % p.returncode
        except subprocess.TimeoutExpired as e:
            so = e.stdout
            out = (so.decode(errors="replace") if isinstance(so, bytes) else (so or "")) + "\nTIMEOUT\n"
        r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu = (r1.ru_utime + r1.ru_stime) - (r0.ru_utime + r0.ru_stime)
        cp = []
        fn = os.path.join(td, "cp.txt")
        if os.path.exists(fn):
            for line in open(fn):
                if line.strip() and not line.lstrip().startswith("#"):
                    try:
                        vals = [float(s) for s in line.split()]
                        cp.append([vals[0], vals[-1]])
                    except ValueError:
                        pass
    i = out.find("ZAAQ command")
    seg = out[:i] if i >= 0 else ""
    r = None if (i < 0 or "VISCAL:  Convergence failed" in seg) else _parse(seg)
    return r, cpu, (cp if r is not None else [])


def xfoil_point(X, Y, re_, npan):
    """Pass 1 from the start; pass 2 (only if pass 1 failed) in a fresh process from a new boundary layer."""
    r, cpu, cp = _run(X, Y, re_, npan, False)
    passes = 1
    if r is not None:
        r["retry"] = False
    else:
        r, cpu2, cp = _run(X, Y, re_, npan, True)
        cpu += cpu2
        passes = 2
        if r is not None:
            r["retry"] = True
    return r, cpu, passes, cp


def condition_re(k: int) -> float:
    """Instance k = 0..59: the centre of the k-th of 60 equal cells of log10 Re over [4e5, 1e7], 3 significant
    figures."""
    lg = math.log10(RE_LO) + (k + 0.5) / N_INSTANCES * (math.log10(RE_HI) - math.log10(RE_LO))
    return float("%.3g" % (10 ** lg))


def split_of(k: int) -> str:
    return "heldout" if k % 6 == 3 else "train"


# ----------------------------------------------------------------------------- environment
class PubAirfoilEnv(FamilyEnv):
    family = FAMILY

    def load(self, problem: dict) -> None:
        super().load(problem)
        self.sp = problem["spec"]
        self.re = float(self.sp["Re"])
        self.solver = {"name": "XFOIL", "version": XFOIL_VERSION,
                       "settings": {"Re": self.re, "Mach": MACH, "CL": CL_TARGET, "Ncrit": NCRIT,
                                    "panels": list(PANELS), "iter": ITER,
                                    "retry": "second fresh process from a new boundary layer (INIT)",
                                    "process": "fresh per paneling per call", "cpu_limit_s": CPU_LIMIT,
                                    "reading": "feasible only if feasible at 284 and 160 panels; CD of record is "
                                               "the larger of the two"}}

    # ---------------------------------------------------------------- grammar
    def grammar(self) -> List[VerbSpec]:
        xs = ", ".join("%d at x=%.3f" % (i, self._station(i)) for i in (1, 2, 3))
        return [
            VerbSpec("SET_WEIGHT", (ArgSpec("side", "enum", choices=("upper", "lower")),
                                    ArgSpec("i", "int", "", 0, 3, doc="CST weight index (lower 0 is -upper 0)"),
                                    ArgSpec("value", "float", "", -0.5, 0.5,
                                            doc="published bounds: upper [-0.1, 0.5], lower [-0.5, 0.1]")),
                     "set one CST weight of a surface; upper 0 also sets lower 0 = -upper 0"),
            VerbSpec("MOVE_CP", (ArgSpec("side", "enum", choices=("upper", "lower")),
                                 ArgSpec("i", "int", "", 1, 3, doc="control point (%s)" % xs),
                                 ArgSpec("dy", "float", "chord", -0.3, 0.3)),
                     "raise (dy > 0) or lower one surface by dy at a control point's station, smoothly around it"),
            VerbSpec("SCALE_THICKNESS", (ArgSpec("scale", "float", "", 0.1, 5.0),),
                     "multiply the PARENT design's thickness weights by scale; camber weights kept (relative; "
                     "repeated scales compound)"),
            VerbSpec("SET_CAMBER", (ArgSpec("m", "float", "chord", 0.0, 0.09),
                                    ArgSpec("p", "float", "chord", 0.15, 0.7)),
                     "replace the camber weights by a least-squares fit of the NACA 4-digit mean line with maximum "
                     "camber m at x = p; thickness weights kept"),
            VerbSpec("SET_LE_RADIUS", (ArgSpec("r", "float", "chord", 0.0005, 0.125),),
                     "set the analytic CST leading-edge radius u0^2/2 (upper 0 and lower 0); the published "
                     "constraint measures the radius by the circle through x = 0.01 and the nose"),
        ]

    @staticmethod
    def _station(i: int) -> float:
        x = np.linspace(1e-6, 1 - 1e-6, 20001)
        f = x ** 0.5 * (1 - x) * comb(3, i) * x ** i * (1 - x) ** (3 - i)
        return float(x[int(np.argmax(f))])

    def apply_edit(self, d: dict, e: Edit) -> Tuple[Optional[dict], Optional[str]]:
        v, a = e.verb, e.args
        u, l = np.asarray(d["upper"], float), np.asarray(d["lower"], float)
        c, t = 0.5 * (u + l), 0.5 * (u - l)
        if v == "SET_WEIGHT":
            side, i, val = a[0], int(a[1]), float(a[2])
            if side == "lower" and i == 0:
                return None, "lower weight 0 is tied to -upper 0; set upper 0"
            if side == "upper":
                u[i] = val
                if i == 0:
                    l[0] = -val
            else:
                l[i] = val
        elif v == "MOVE_CP":
            i, dy = int(a[1]), float(a[2])
            xi = self._station(i)
            bump = xi ** 0.5 * (1 - xi) * comb(3, i) * xi ** i * (1 - xi) ** (3 - i)
            (u if a[0] == "upper" else l)[i] += dy / bump
        elif v == "SCALE_THICKNESS":
            s = float(a[0])
            u, l = c + s * t, c - s * t
        elif v == "SET_CAMBER":
            x = cosspace(301)[1:-1]
            m, p = float(a[0]), float(a[1])
            yc = np.zeros_like(x) if m <= 0 else np.where(
                x < p, m / p ** 2 * (2 * p * x - x ** 2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x ** 2))
            C = x ** 0.5 * (1 - x)
            B = np.stack([comb(3, i) * x ** i * (1 - x) ** (3 - i) for i in range(1, 4)], 1) * C[:, None]
            cn = np.concatenate([[0.0], np.linalg.lstsq(B, yc, rcond=None)[0]])   # camber weight 0 is 0 (tied)
            u, l = cn + t, cn - t
        elif v == "SET_LE_RADIUS":
            u0 = math.sqrt(2.0 * float(a[0]))
            u[0], l[0] = u0, -u0
        else:
            return None, "unknown verb %s" % v
        d["upper"] = [float(x) for x in u]
        d["lower"] = [float(x) for x in l]
        return d, None

    def check_design(self, d: dict) -> Optional[str]:
        u, l = d["upper"], d["lower"]
        if len(u) != 4 or len(l) != 4:
            return "a design has 4 upper and 4 lower weights"
        if any(not math.isfinite(float(q)) for q in list(u) + list(l)):
            return "non-finite weight"
        if abs(float(l[0]) + float(u[0])) > 1e-12:
            return "lower weight 0 must equal -upper weight 0"
        v = v_from_design(d)
        bad = ["%s %.6g outside [%g, %g]" % (NAMES[k], v[k], LO[k], HI[k])
               for k in range(7) if not (LO[k] <= v[k] <= HI[k])]
        if bad:
            return "outside the published bounds: " + "; ".join(bad)
        return None

    # ----------------------------------------------------------------- solve
    def _solve(self, d: dict) -> Result:
        v = v_from_design(d)
        X, Y = cst_coords(*shape(v))
        g = geometry(v)
        pts, cpu, passes = {}, 0.0, {}
        for npan in PANELS:
            r, c1, ps, cp = xfoil_point(X, Y, self.re, npan)
            cpu += c1
            passes[npan] = ps
            pts[npan] = r
            if r is not None:
                r["cp"] = cp
            if r is None:          # infeasible under the reading of record; the second paneling is not run
                break
        alphas = [pts[n]["alpha"] for n in PANELS if pts.get(n) is not None]
        both = all(pts.get(n) is not None for n in PANELS)
        cons = [constraint("t_over_t0_min", ">=", g["t_over_t0_min"], 0.25),
                constraint("area_over_A0", ">=", g["area_over_A0"], 0.85),
                constraint("rLE_over_rLE0", ">=", g["rLE_over_rLE0"], 0.85),
                constraint("alpha_min", ">=", min(alphas) if both else None, -10.0, "deg"),
                constraint("alpha_max", "<=", max(alphas) if both else None, 10.0, "deg")]
        native = {"geometry": g, "points": {str(n): pts.get(n) for n in PANELS}, "passes": passes,
                  "cpu_s": round(cpu, 3), "condition": {"Re": self.re, "Mach": MACH, "CL": CL_TARGET, "Ncrit": NCRIT}}
        if not both:
            miss = [n for n in PANELS if pts.get(n) is None]
            why = "XFOIL viscous solution did not converge at CL = %g with %d panels" % (CL_TARGET, miss[0])
            return Result(None, cons, False, {"native": native}, why, 0.0)
        cd = max(pts[n]["CD"] for n in PANELS)
        return Result(float(cd), cons, all(k.satisfied for k in cons), {"native": native}, None, 0.0)

    # ---------------------------------------------------------------- render
    def render(self, res: Result) -> str:
        n = res.diagnostics.get("native") or {}
        c = n.get("condition", {})
        out = ["XFOIL %s viscous analysis  Re = %s  Mach = %s  Ncrit = %s  target CL = %s (alpha solved)" % (
            XFOIL_VERSION, _f(c.get("Re")), _f(c.get("Mach")), _f(c.get("Ncrit")), _f(c.get("CL")))]
        g = n.get("geometry") or {}
        if g:
            out.append("Geometry: max thickness %s at x = %s; max camber %s at x = %s" % (
                _f(g["t_max"]), _f(g["x_t_max"], 3), _f(g["camber_max"]), _f(g["x_camber_max"], 3)))
        pts = n.get("points") or {}
        if pts:
            out.append("panels   alpha     CL       CD       CDf      CDp       CM    Top_Xtr Bot_Xtr")
            for npan in PANELS:
                r = pts.get(str(npan))
                if r is None:
                    ran = str(npan) in pts and (npan == PANELS[0] or pts.get(str(PANELS[0])) is not None)
                    out.append("%5d   %s" % (npan, "NOT CONVERGED" if ran else "not run (284-panel solution failed)"))
                else:
                    out.append("%5d  %7.3f  %7.4f  %8.5f  %8.5f  %8.5f  %7.4f  %6.4f  %6.4f" % (
                        npan, r["alpha"], r["CL"], r["CD"], r["CDf"], r["CDp"], r["CM"],
                        r.get("xtr_top", float("nan")), r.get("xtr_bot", float("nan"))))
            r = pts.get(str(PANELS[0]))
            if r and r.get("cp"):
                arr = np.asarray(r["cp"])
                ile = int(np.argmin(arr[:, 0]))
                up, lo = arr[: ile + 1][::-1], arr[ile:]
                stn = [0.0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
                out.append("Cp (284 panels)  x: " + " ".join("%6.3f" % x for x in stn))
                out.append("Cp upper:           " + " ".join("%6.3f" % float(np.interp(x, up[:, 0], up[:, 1])) for x in stn))
                out.append("Cp lower:           " + " ".join("%6.3f" % float(np.interp(x, lo[:, 0], lo[:, 1])) for x in stn))
        if res.objective is not None:
            out.append("CD of record (larger of the two panelings) = %s" % _f(res.objective, 5))
        else:
            out.append("NO CD OF RECORD: %s" % (res.failure or "solver failure"))
        for k in res.constraints:
            out.append("%-14s %s %s : %s %s (margin %+.4f)" % (k.name, k.op, _f(k.limit), _f(k.value),
                                                              "ok" if k.satisfied else "VIOLATED", k.margin))
        out.append("FEASIBLE (both panelings): %s" % ("yes" if res.feasible else "no"))
        return "\n".join(out)

    def describe(self, d: dict) -> str:
        v = v_from_design(d)
        g = geometry(v)
        x = np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        yu, yl = cst_y(x, *shape(v))
        return "\n".join([
            "DESIGN (CST, 4 weights per surface; control points 1..3 at x = %s)" % ", ".join(
                "%.3f" % self._station(i) for i in (1, 2, 3)),
            "upper weights = [%s]" % ", ".join("%.6g" % q for q in d["upper"]),
            "lower weights = [%s]" % ", ".join("%.6g" % q for q in d["lower"]),
            "x:       " + " ".join("%7.3f" % q for q in x),
            "y upper: " + " ".join("%7.4f" % q for q in yu),
            "y lower: " + " ".join("%7.4f" % q for q in yl),
            "max t/c %.4f at x %.3f; max camber %.4f at x %.3f" % (g["t_max"], g["x_t_max"], g["camber_max"],
                                                                 g["x_camber_max"]),
            "relative to NACA 0012: min thickness ratio %.4f (at x %.3f); area ratio %.4f; LE radius ratio %.4f" % (
                g["t_over_t0_min"], g["x_t_over_t0_min"], g["area_over_A0"], g["rLE_over_rLE0"])])

    # ------------------------------------------------------- comparator helpers
    def legal_edits(self, d: dict, rng=None) -> List[Edit]:
        out = []
        for side in ("upper", "lower"):
            for i in (1, 2, 3):
                for dy in (-0.004, 0.004):
                    out.append(Edit("MOVE_CP", (side, i, dy)))
        for s in (0.95, 1.05):
            out.append(Edit("SCALE_THICKNESS", (s,)))
        r = float(d["upper"][0]) ** 2 / 2.0
        for f in (0.8, 1.25):
            out.append(Edit("SET_LE_RADIUS", (round(r * f, 6),)))
        g = geometry(v_from_design(d))
        m0 = round(min(0.09, max(0.0, g["camber_max"])), 4)
        p0 = round(min(0.7, max(0.15, g["x_camber_max"])), 3)
        for m, p in ((m0 + 0.005, p0), (m0 - 0.005, p0), (m0, p0 + 0.05), (m0, p0 - 0.05)):
            if 0.0 <= m <= 0.09 and 0.15 <= p <= 0.7:
                out.append(Edit("SET_CAMBER", (round(m, 4), round(p, 3))))
        return [e for e in out if self.apply(d, e)[0] is not None]

    def vector_space(self, d: dict) -> VectorSpace:
        return VectorSpace(list(NAMES), [float(q) for q in LO], [float(q) for q in HI], ["cont"] * 7, [False] * 7)

    def to_vector(self, d: dict) -> List[float]:
        return [float(q) for q in v_from_design(d)]

    def from_vector(self, x: Sequence[float], template: dict) -> dict:
        return design_from_v(x)

    def brief(self) -> str:
        return "\n".join([
            "DESIGN BRIEF: 2-D airfoil section, chord 1 (Adler, Gray and Martins' drag minimisation with the "
            "CMPLXFOIL tutorial bounds).",
            "CONDITION: Re = %g, Mach = %g, lift coefficient CL = %g (XFOIL sets the angle of attack to meet it), "
            "transition by e^N with Ncrit = %g (free transition)." % (self.re, MACH, CL_TARGET, NCRIT),
            "SHAPE: CST (pygeo DVGeometryCST): class function sqrt(x)(1-x), 4 Bernstein weights per surface "
            "(order 3); the first lower weight equals minus the first upper weight; trailing edge fixed at "
            "+-%g chord. Weight bounds: upper [-0.1, 0.5], lower [-0.5, 0.1]. Control points 1..3 of each surface "
            "sit at x = %s." % (YTE, ", ".join("%.3f" % self._station(i) for i in (1, 2, 3))),
            "START: NACA 0012 (least-squares CST fit).",
            "CONSTRAINTS: thickness at least 25 % of the initial NACA 0012's at each of 100 stations; area at "
            "least 85 % of the initial; leading-edge radius at least 85 % of the initial; angle of attack between "
            "-10 and 10 deg.",
            "OBJECTIVE: minimise the drag coefficient CD at CL = %g." % CL_TARGET,
            "READING OF RECORD: each call solves the design with XFOIL at 284 and at 160 panels. The design is "
            "feasible only if it is feasible at both, and its CD is the larger of the two. If the 284-panel "
            "solution does not converge, the design is infeasible and the 160-panel solve is not run.",
            "INVALID: weights outside the bounds.",
            "Solver: XFOIL %s viscous-inviscid panel method, %d iterations per point." % (XFOIL_VERSION, ITER),
        ])

    # ------------------------------------------------------------ witnesses
    def catalogue_reference(self):
        """Ordinary witness: the best feasible NACA 4-digit section on the catalogue grid (m 0..6 %,
        p 0.3/0.4/0.5) at 12 % thickness, fitted into the CST space (joint least squares, l0 = -u0)."""
        best, tried = None, []
        for m in (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06):
            for p in ((0.4,) if m == 0 else (0.3, 0.4, 0.5)):
                xu, yu, xl, yl = naca4_coords(m, p, 0.12)
                d = design_from_v(cst_fit_tied(xu, yu, xl, yl))
                d = {"upper": [round(q, 6) for q in d["upper"]], "lower": [round(q, 6) for q in d["lower"]]}
                d["lower"][0] = -d["upper"][0]
                if self.check_design(d):
                    tried.append((m, p, None, False))
                    continue
                r = self.solve(d)
                tried.append((m, p, r.objective, r.feasible))
                if r.feasible and (best is None or r.objective < best[0]):
                    best = (r.objective, d, (m, p, 0.12))
        return (None if best is None else best[1]), (None if best is None else best[2]), tried


def make_problem(index: int, split: Optional[str] = None, witnesses: bool = True, **kw) -> dict:
    k = int(index)
    if not 0 <= k < N_INSTANCES:
        raise ValueError("T2pub instance index must be 0..%d" % (N_INSTANCES - 1))
    sp_ = split_of(k)
    if split is not None and split != sp_:
        raise ValueError("instance %d belongs to split %s" % (k, sp_))
    re_ = condition_re(k)
    pid = "T2pub_%02d" % k
    spec = {"Re": re_, "Mach": MACH, "cl_target": CL_TARGET, "ncrit": NCRIT, "panels": list(PANELS),
            "te_half_thickness": YTE, "bounds": {"upper": [-0.1, 0.5], "lower": [-0.5, 0.1]},
            "reference_shape": "NACA 0012 (least-squares CST fit)"}
    env = PubAirfoilEnv()
    env.load(static_problem(pid, FAMILY, spec, {"name": "XFOIL"}, OBJECTIVE, CONSTRAINTS))
    d0 = design_from_v([round(float(q), 8) for q in V0])
    d0["lower"][0] = -d0["upper"][0]
    wit = {}
    extra = {}
    if witnesses:
        ordinary, mpt, tried = env.catalogue_reference()
        if ordinary is not None:
            wit["ordinary"] = witness_entry(env, ordinary, "best feasible NACA 4-digit section on the catalogue grid "
                                            "m 0..6 %%, p 0.3/0.4/0.5 at 12 %% thickness (NACA %d%d12), CST fit "
                                            "(joint least squares, l0 = -u0)" % (round(mpt[0] * 100), round(mpt[1] * 10)))
        extra["catalogue"] = [{"m": m, "p": p, "objective": o, "feasible": f} for (m, p, o, f) in tried]
    return make_record(
        env, problem_id=pid, family=FAMILY, split=sp_, group_id="T2pub/Re%02d" % k,
        source={"name": "Adler, Gray, Martins (2022) XFOIL drag minimisation at CL 0.5, Mach 0.3, Re 4e5-1e7; "
                        "constraints and bounds of the CMPLXFOIL tutorial (pygeo DVGeometryCST)",
                "row_id": "Re %g" % re_},
        generator={"name": "t2pub_airfoil.make_problem", "version": "v1", "index": k,
                   "rule": "Re = centre of cell k of 60 equal log10 cells over [4e5, 1e7], 3 significant figures; "
                           "held-out = cells with k mod 6 = 3"},
        spec=spec, brief_text=env.brief(), design0=d0, objective=OBJECTIVE, constraints=CONSTRAINTS,
        validity_envelope={"design": "weights inside the published bounds",
                           "solver": "converged viscous point at CL 0.5 at 284 and 160 panels"},
        budget_B=BUDGET_B, witnesses=wit, extra=extra)
