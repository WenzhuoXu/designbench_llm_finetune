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
    SET_THICKNESS(scale)   thickness distribution x scale about the camber line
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

from ...env import ArgSpec, DesignEnv, Result, VerbSpec, constraint
from ..common import make_record, seed_for, static_problem, witness_entry

FAMILY = "T2_airfoil"
N_CST = 5
BUDGET_B = 40
XFOIL_VERSION = "6.99"
N_PANEL = 160
X_STATIONS = None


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


def _f(v, sig=4):
    if v is None:
        return "-"
    v = float(v)
    if not math.isfinite(v):
        return "inf"
    return ("%." + str(sig) + "g") % v


class AirfoilEnv(DesignEnv):
    family = FAMILY
    solver_name = "XFOIL"

    def _load(self, problem: dict) -> None:
        self.sp = problem["spec"]
        self.dte = float(self.sp["te_thickness"])
        self.xs = _stations()

    def solver_info(self) -> Dict[str, Any]:
        sp = self.sp
        return {"name": "XFOIL", "version": XFOIL_VERSION,
                "settings": {"Re": sp["Re"], "Mach": sp["Mach"], "alpha_deg": sp["alpha_deg"],
                             "Ncrit": sp["ncrit"], "panels": N_PANEL, "iter": 250,
                             "alpha_ramp_step_deg": 1.0}}

    # ---------------------------------------------------------------- grammar
    def grammar(self) -> List[VerbSpec]:
        return [
            VerbSpec("MOVE_CP", [ArgSpec("side", "enum", choices=["upper", "lower"]),
                                 ArgSpec("i", "int", "", 1, N_CST,
                                         "control point at x = %s" % ", ".join(
                                             "%d:%.3f" % (i, self.xs[i]) for i in range(1, N_CST + 1))),
                                 ArgSpec("dy", "float", "chord", -0.03, 0.03)],
                     "raise (dy > 0) or lower one surface around a control point's station"),
            VerbSpec("SET_THICKNESS", [ArgSpec("scale", "float", "", 0.5, 2.0)],
                     "scale the thickness distribution about the camber line"),
            VerbSpec("SET_CAMBER", [ArgSpec("m", "float", "chord", 0.0, 0.09),
                                    ArgSpec("p", "float", "chord", 0.15, 0.7)],
                     "replace the mean line by the NACA 4-digit mean line (max camber m at x = p)"),
            VerbSpec("SET_LE_RADIUS", [ArgSpec("r", "float", "chord", 0.002, 0.04)],
                     "set the leading-edge radius"),
        ]

    def _apply_one(self, d: dict, verb: str, args: Sequence[Any]) -> Optional[str]:
        u, l = np.asarray(d["upper"], float), np.asarray(d["lower"], float)
        c, t = 0.5 * (u + l), 0.5 * (u - l)
        if verb == "MOVE_CP":
            side = str(args[0]).strip().lower()
            if side not in ("upper", "lower"):
                return "MOVE_CP: side must be upper or lower"
            i = int(args[1])
            if not (1 <= i <= N_CST):
                return "MOVE_CP: i must be 1..%d" % N_CST
            dy = float(args[2])
            if abs(dy) > 0.03 + 1e-12:
                return "MOVE_CP: |dy| must be <= 0.03 chord"
            xi = float(self.xs[i])
            bump = _class(np.array([xi]))[0] * _bern(np.array([xi]))[0, i]
            (u if side == "upper" else l)[i] += dy / bump
        elif verb == "SET_THICKNESS":
            s = float(args[0])
            if not (0.5 - 1e-12 <= s <= 2.0 + 1e-12):
                return "SET_THICKNESS: scale must be 0.5..2"
            u, l = c + s * t, c - s * t
        elif verb == "SET_CAMBER":
            m, p = float(args[0]), float(args[1])
            if not (0.0 <= m <= 0.09 + 1e-12) or not (0.15 - 1e-12 <= p <= 0.7 + 1e-12):
                return "SET_CAMBER: m must be 0..0.09 and p 0.15..0.7"
            cn = _camber_coefs(m, p)
            u, l = cn + t, cn - t
        elif verb == "SET_LE_RADIUS":
            r = float(args[0])
            if not (0.002 - 1e-12 <= r <= 0.04 + 1e-12):
                return "SET_LE_RADIUS: r must be 0.002..0.04"
            t0 = math.sqrt(2 * r)
            u[0], l[0] = c[0] + t0, c[0] - t0
        else:
            return "unknown verb %s" % verb
        d["upper"] = [round(float(v), 6) for v in u]
        d["lower"] = [round(float(v), 6) for v in l]
        return None

    def _check(self, d: dict) -> Optional[str]:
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

    def _run_xfoil(self, d: dict, alphas: List[float], init_each: bool = False):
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
            for a in alphas:
                if init_each:
                    cmd.append("INIT")
                cmd.append("ALFA %.4f" % a)
            cmd += ["PACC", "CPWR cp.txt", "", "QUIT"]
            p = subprocess.run([xfoil_path()], input="\n".join(cmd) + "\n", cwd=tmp,
                               capture_output=True, text=True, timeout=60)
            out = p.stdout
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
                            v = [float(s) for s in line.split()]
                            cp.append([v[0], v[-1]])
                        except ValueError:
                            pass
            return out, polar, cp
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def _solve(self, d: dict) -> Result:
        sp = self.sp
        a_t = float(sp["alpha_deg"])
        n = max(1, int(math.ceil(abs(a_t) / 1.0)))
        ramp = [a_t * k / n for k in range(0, n + 1)]
        out, polar, cp = self._run_xfoil(d, ramp)
        row = next((r for r in polar if abs(r[0] - a_t) < 1e-3), None)
        attempt = 1
        if row is None:
            attempt = 2
            n2 = max(2, int(math.ceil(abs(a_t) / 0.5)))
            ramp2 = [a_t * k / n2 for k in range(0, n2 + 1)]
            out, polar, cp = self._run_xfoil(d, ramp2, init_each=False)
            row = next((r for r in polar if abs(r[0] - a_t) < 1e-3), None)
        g = geometry(d, self.dte)
        xf_geo = {}
        m = re.search(r"Max thickness\s*=\s*([-\d.Ee+]+)\s+at x =\s*([-\d.Ee+]+)", out)
        if m:
            xf_geo["t_max"], xf_geo["x_t_max"] = float(m.group(1)), float(m.group(2))
        m = re.search(r"Max camber\s*=\s*([-\d.Ee+]+)\s+at x =\s*([-\d.Ee+]+)", out)
        if m:
            xf_geo["camber_max"], xf_geo["x_camber_max"] = float(m.group(1)), float(m.group(2))
        native = {"geometry": g, "xfoil_geometry": xf_geo, "polar": polar, "attempts": attempt,
                  "condition": {"Re": sp["Re"], "Mach": sp["Mach"], "alpha": a_t, "Ncrit": sp["ncrit"]}}
        tcon = constraint("t_max", ">=", float(sp["t_min"]), g["t_max"])
        if row is None:
            native["cp"] = []
            cons = [constraint("CL", ">=", float(sp["cl_min"]), None), tcon,
                    constraint("CM", ">=", float(sp["cm_min"]), None)]
            return Result(family=FAMILY, objective={"name": "L/D", "units": "", "direction": "max",
                                                    "value": None},
                          constraints=cons, feasible=False, valid=False,
                          failure="XFOIL viscous solution did not converge at alpha = %g deg" % a_t,
                          native=native)
        a, cl, cd, cdp, cm, xtr_t, xtr_b = row
        ld = cl / cd if cd > 0 else None
        native.update({"cl": cl, "cd": cd, "cdp": cdp, "cm": cm, "xtr_top": xtr_t, "xtr_bot": xtr_b,
                       "cp": cp})
        cons = [constraint("CL", ">=", float(sp["cl_min"]), cl), tcon,
                constraint("CM", ">=", float(sp["cm_min"]), cm)]
        feas = ld is not None and all(c["ok"] for c in cons)
        return Result(family=FAMILY, objective={"name": "L/D", "units": "", "direction": "max",
                                                "value": ld},
                      constraints=cons, feasible=feas, valid=ld is not None, native=native,
                      diagnostics={"cd_friction": cd - cdp})

    # ---------------------------------------------------------------- render
    def render(self, res: Result) -> str:
        n = res.native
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
        if res.failure and "cl" not in n:
            out.append("NO CONVERGED POINT: %s" % res.failure)
            if n.get("polar"):
                out.append("converged points of the alpha ramp: " + "; ".join(
                    "a %s CL %s CD %s" % (_f(r[0]), _f(r[1]), _f(r[2])) for r in n["polar"]))
            for k in res.constraints:
                out.append("%-6s %s %s : %s %s" % (k["name"], k["op"], _f(k["limit"]), _f(k["value"]),
                                                   "ok" if k["ok"] else "VIOLATED"))
            out.append("FEASIBLE: no")
            return "\n".join(out)
        out.append("   alpha    CL        CD       CDp       CM     Top_Xtr  Bot_Xtr")
        out.append("  %6.3f  %7.4f  %8.5f  %8.5f  %7.4f  %6.4f  %6.4f" % (
            c["alpha"], n["cl"], n["cd"], n["cdp"], n["cm"], n["xtr_top"], n["xtr_bot"]))
        out.append("L/D = %s" % _f(res.objective["value"], 5))
        cp = n.get("cp") or []
        if cp:
            arr = np.asarray(cp)
            ile = int(np.argmin(arr[:, 0]))
            up, lo = arr[: ile + 1][::-1], arr[ile:]
            st = [0.0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
            def at(seg, x):
                return float(np.interp(x, seg[:, 0], seg[:, 1]))
            out.append("Cp      x: " + " ".join("%6.3f" % x for x in st))
            out.append("Cp  upper: " + " ".join("%6.3f" % at(up, x) for x in st))
            out.append("Cp  lower: " + " ".join("%6.3f" % at(lo, x) for x in st))
        for k in res.constraints:
            out.append("%-6s %s %s : %s %s (margin %s)" % (k["name"], k["op"], _f(k["limit"]), _f(k["value"]),
                                                           "ok" if k["ok"] else "VIOLATED", _f(k["margin"])))
        out.append("FEASIBLE: %s" % ("yes" if res.feasible else "no"))
        return "\n".join(out)

    def render_design(self, d: dict) -> str:
        g = geometry(d, self.dte)
        u, l = np.asarray(d["upper"]), np.asarray(d["lower"])
        x = np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        yu, yl = surfaces(d, x, self.dte)
        return "\n".join([
            "DESIGN (CST order %d; control points 1..%d at x = %s)" % (
                N_CST, N_CST, ", ".join("%.3f" % v for v in self.xs[1:])),
            "upper A = [%s]" % ", ".join("%.5f" % v for v in u),
            "lower A = [%s]" % ", ".join("%.5f" % v for v in l),
            "x:       " + " ".join("%7.3f" % v for v in x),
            "y upper: " + " ".join("%7.4f" % v for v in yu),
            "y lower: " + " ".join("%7.4f" % v for v in yl),
            "max t/c %.4f at x %.3f; max camber %.4f at x %.3f; LE radius %.5f" % (
                g["t_max"], g["x_t_max"], g["camber_max"], g["x_camber_max"], g["le_radius"])])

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
        return r.feasible, (r.objective["value"] if r.objective["value"] is not None else -1e9), r

    def naca_reference(self, t_req: float) -> Optional[dict]:
        """Ordinary witness: the best feasible NACA 4-digit section on a coarse
        catalogue grid at the thickness the brief requires (+0.005)."""
        best = None
        t = round(t_req + 0.005, 3)
        for m in (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06):
            for p in ((0.4,) if m == 0 else (0.3, 0.4, 0.5)):
                d = naca4_cst(m, p, t, self.dte)
                if self._check(d):
                    continue
                ok, ld, _ = self.evaluate(d)
                if ok and (best is None or ld > best[0]):
                    best = (ld, d, (m, p, t))
        return None if best is None else best[1]

    def improve(self, d: dict, rng: np.random.Generator, evals: int = 160) -> dict:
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
                        if self._check(e):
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
    spec.update({"cl_min": 0.0, "t_min": 0.0, "cm_min": -1.0})
    env.load(static_problem(pid, FAMILY, spec, {"name": "XFOIL"}, OBJECTIVE, []))
    d0 = naca4_cst(m0, p0, t0, spec["te_thickness"])
    if env._check(d0):
        return None
    r0 = env.solve(d0)
    if r0.native.get("cl") is None:
        return None
    cl0, cm0 = r0.native["cl"], r0.native["cm"]
    start = "repair" if rng.random() < 0.5 else "headroom"
    if start == "repair":
        # the start misses the lift and/or thickness requirement
        spec["cl_min"] = float(round(cl0 + rng.uniform(0.08, 0.3), 3))
        spec["t_min"] = float(round(t0 + (rng.uniform(0.005, 0.02) if rng.random() < 0.5 else -0.01), 3))
    else:
        spec["cl_min"] = float(round(cl0 - rng.uniform(0.05, 0.2), 3))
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
        wit = {"ordinary": witness_entry(env, ordinary, "best feasible NACA 4-digit section on the "
                                         "catalogue grid m 0..6%, p 0.3/0.4/0.5 at t = t_min + 0.005"),
               "better": witness_entry(env, better, "ordinary + pattern search on the 12 CST "
                                       "coefficients (160 XFOIL calls), feasible L/D gains only")}
    return make_record(
        env, problem_id=pid, family=FAMILY, split=split,
        group_id="T2/naca4/Re%d" % int(spec["Re"] // 1e6),
        source={"name": "AirfRANS-style NACA 4-digit start, re-evaluated in XFOIL",
                "url": "https://github.com/Extrality/AirfRANS", "licence": "ODbL-1.0 (conditions only)",
                "row_id": "NACA %d%d%02d" % (round(m0 * 100), round(p0 * 10), round(t0 * 100))},
        generator={"name": "t2_airfoil.make_problem", "version": "v1", "seed": seed, "index": index,
                   "attempt": attempt, "start": start},
        spec=spec, brief_text=env.brief(), design0=d0, objective=OBJECTIVE, constraints=cons,
        validity_envelope={"geometry": "no crossing, t/c <= 0.35", "solver": "converged viscous point"},
        budget_B=BUDGET_B, witnesses=wit, extra={"start": start})
