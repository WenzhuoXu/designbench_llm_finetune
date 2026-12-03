"""Toy family for harness development: a planar pin-jointed truss bridge.

Not one of the trained families (T1-T4 come from session dopt-families); it
exists so the harness, score and comparators run end to end on a cheap solver
with the same DesignEnv interface. numpy only, about 1 ms per solve.

Physics: linear direct-stiffness analysis of a 2-D pin-jointed truss (2 DOF
per node), thin-walled circular tubes (wall t = 0.15 r):
  A = pi r^2 (1 - 0.85^2),  I = pi/4 r^4 (1 - 0.85^4)
  FOS_yield    = sigma_y / |N/A|                 (every active member)
  FOS_buckling = pi^2 E I / (L^2 |N|)            (compression, pin-ended)
  deflection   = largest nodal displacement magnitude
  mass         = sum rho A L                     (objective, minimise)
A free-DOF stiffness matrix that is not positive definite is a mechanism: the
call returns a failure, FOS 0 and a deflection of 1 m.

Geometry: Pratt bridge, n panels (4-6), bottom chord B0..Bn (deck, loaded),
top chord T1..T(n-1) above B1..B(n-1); pin at B0, roller at Bn. The base
truss (statically determinate) plus optional crossing diagonals in the
interior panels. Top-chord nodes are joints J0..J(n-2) that move vertically.

The design is the complete solver input (nodes, members, supports, loads and
the editable state), so solve() is a pure function of it.
"""

from __future__ import annotations

import copy
import math
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from ..env import ArgSpec, ConstraintValue, DesignEnv, Edit, Result, VectorSpace, VerbSpec, fmt_num

MATS = {"Al6061T6": (68.9e9, 276e6, 2700.0),
        "S355": (210e9, 355e6, 7850.0),
        "Ti6Al4V": (113.8e9, 880e6, 4430.0)}
MAT_NAMES = ("Al6061T6", "S355", "Ti6Al4V")
A_COEF = math.pi * (1 - 0.85 ** 2)
I_COEF = math.pi / 4 * (1 - 0.85 ** 4)
R_MIN, R_MAX = 0.005, 0.15
FOS_T = 1.5
GROUPS = ("bottom", "top", "vertical", "diagonal", "all")
SOLVER = {"name": "dopt-toy-truss2d", "version": "1",
          "settings": {"wall_ratio": 0.15, "buckling": "euler_pinned_K1", "mechanism_rel_pivot": 1e-10}}


def _round_r(v: float) -> float:
    return float(min(R_MAX, max(R_MIN, round(v, 5))))


# ───────────────────────────── analysis ─────────────────────────────

def analyse(d: dict) -> dict:
    X = np.array(d["nodes"], dtype=float)
    for j, nid in enumerate(d["joints"]):
        X[nid, 1] += d["dy"][j]
    nn = len(X)
    mem = d["members"]
    act = np.array(d["active"], dtype=bool)
    r = np.array(d["r"], dtype=float)
    E = np.array([MATS[m][0] for m in d["mat"]])
    sy = np.array([MATS[m][1] for m in d["mat"]])
    rho = np.array([MATS[m][2] for m in d["mat"]])
    A = A_COEF * r ** 2
    I = I_COEF * r ** 4
    ii = np.array([m[0] for m in mem])
    jj = np.array([m[1] for m in mem])
    dX = X[jj] - X[ii]
    L = np.hypot(dX[:, 0], dX[:, 1])
    c, s = dX[:, 0] / L, dX[:, 1] / L
    K = np.zeros((2 * nn, 2 * nn))
    for m in np.nonzero(act)[0]:
        k = E[m] * A[m] / L[m]
        v = np.array([-c[m], -s[m], c[m], s[m]])
        dofs = [2 * ii[m], 2 * ii[m] + 1, 2 * jj[m], 2 * jj[m] + 1]
        K[np.ix_(dofs, dofs)] += k * np.outer(v, v)
    fixed = set()
    for nid, fx, fy in d["supports"]:
        if fx:
            fixed.add(2 * nid)
        if fy:
            fixed.add(2 * nid + 1)
    free = [q for q in range(2 * nn) if q not in fixed]
    F = np.zeros(2 * nn)
    for nid, fx, fy in d["loads"]:
        F[2 * nid] += fx
        F[2 * nid + 1] += fy
    mass = float(np.sum((rho * A * L)[act]))
    Kff = K[np.ix_(free, free)]
    diag = np.diag(Kff)
    mech = None
    if np.any(diag <= 0):
        mech = "free degree of freedom with no stiffness"
    else:
        try:
            Lc = np.linalg.cholesky(Kff)
            piv = np.diag(Lc) ** 2
            if np.min(piv / diag) < SOLVER["settings"]["mechanism_rel_pivot"]:
                mech = "stiffness matrix singular (relative pivot below 1e-10)"
        except np.linalg.LinAlgError:
            mech = "stiffness matrix not positive definite"
    if mech:
        return {"mechanism": mech, "mass": mass, "L": L, "X": X}
    u = np.zeros(2 * nn)
    u[free] = np.linalg.solve(Kff, F[free])
    du = u[2 * jj] - u[2 * ii], u[2 * jj + 1] - u[2 * ii + 1]
    N = E * A / L * (c * du[0] + s * du[1])
    N[~act] = 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        fos_y = np.where(act & (np.abs(N) > 1e-9), sy / (np.abs(N) / A), np.inf)
        fos_b = np.where(act & (N < -1e-9), math.pi ** 2 * E * I / (L ** 2 * np.abs(N)), np.inf)
    disp = np.hypot(u[0::2], u[1::2])
    return {"mechanism": None, "mass": mass, "L": L, "X": X, "N": N, "fos_y": fos_y, "fos_b": fos_b,
            "disp": disp, "u": u}


def _node_name(d: dict, nid: int) -> str:
    return d["node_names"][nid]


# ───────────────────────────── the env ──────────────────────────────

class ToyTruss2DEnv(DesignEnv):
    family = "toy_truss2d"

    def load(self, problem: dict) -> None:
        self.problem = problem
        d = problem["design0"]
        self.M = len(d["members"])
        self.J = len(d["joints"])
        self.limit_mm = next(c["limit"] for c in problem["constraints"] if c["name"] == "deflection_max")
        self.dy_lo, self.dy_hi = d["dy_bounds"]
        self.step = d["joint_step"]

    def grammar(self) -> List[VerbSpec]:
        m = ArgSpec("member", "int", lo=0, hi=self.M - 1, doc="member id")
        f = ArgSpec("factor", "float", lo=0.5, hi=2.0)
        return [
            VerbSpec("SET_RADIUS", (m, ArgSpec("r", "float", "m", R_MIN, R_MAX)),
                     "set a member's tube outer radius"),
            VerbSpec("SCALE_RADIUS", (m, f), "multiply a member's radius (refused if the result leaves "
                                             f"[{R_MIN}, {R_MAX}] m)"),
            VerbSpec("SCALE_GROUP", (ArgSpec("group", "enum", choices=GROUPS), f),
                     "multiply the radius of every installed member of a group (refused if any result "
                     "leaves the radius range)"),
            VerbSpec("SET_MATERIAL", (m, ArgSpec("material", "enum", choices=MAT_NAMES)),
                     "change a member's material"),
            VerbSpec("INSTALL_MEMBER", (m,), "install a ground-structure member (keeps its stored radius and material)"),
            VerbSpec("REMOVE_MEMBER", (m,), "remove an installed member"),
            VerbSpec("MOVE_JOINT", (ArgSpec("joint", "int", lo=0, hi=self.J - 1, doc="joint id"),
                                    ArgSpec("dy", "float", "m", self.dy_lo, self.dy_hi,
                                            doc="total vertical offset from the joint's initial height")),
                     "set a top-chord joint's vertical offset"),
        ]

    def apply_edit(self, d: dict, e: Edit) -> Tuple[Optional[dict], Optional[str]]:
        """Executes the written values exactly or refuses: no clip, no snap
        (coldstart_format_v1 §4)."""
        v, a = e.verb, e.args
        if v == "SET_RADIUS":
            d["r"][a[0]] = float(a[1])
        elif v == "SCALE_RADIUS":
            nr = d["r"][a[0]] * a[1]
            if not R_MIN <= nr <= R_MAX:
                return None, (f"member {a[0]} radius would be {nr * 1000:.4g} mm, outside "
                              f"[{R_MIN * 1000:.0f}, {R_MAX * 1000:.0f}] mm")
            d["r"][a[0]] = nr
        elif v == "SCALE_GROUP":
            hit = [k for k in range(self.M) if d["active"][k] and (a[0] == "all" or d["groups"][k] == a[0])]
            if not hit:
                return None, f"no installed member in group {a[0]}"
            out = [k for k in hit if not R_MIN <= d["r"][k] * a[1] <= R_MAX]
            if out:
                return None, (f"members {out} would leave the radius range "
                              f"[{R_MIN * 1000:.0f}, {R_MAX * 1000:.0f}] mm")
            for k in hit:
                d["r"][k] = d["r"][k] * a[1]
        elif v == "SET_MATERIAL":
            if d["mat"][a[0]] == a[1]:
                return None, f"member {a[0]} is already {a[1]}"
            d["mat"][a[0]] = a[1]
        elif v == "INSTALL_MEMBER":
            if d["active"][a[0]]:
                return None, f"member {a[0]} is already installed"
            d["active"][a[0]] = 1
        elif v == "REMOVE_MEMBER":
            if not d["active"][a[0]]:
                return None, f"member {a[0]} is not installed"
            d["active"][a[0]] = 0
        elif v == "MOVE_JOINT":
            d["dy"][a[0]] = float(a[1])          # range checked by the grammar
        else:
            return None, f"unknown verb {v}"
        return d, None

    def solve(self, d: dict) -> Result:
        import time
        t0 = time.time()
        an = analyse(d)
        lim = self.limit_mm
        if an["mechanism"]:
            cons = [ConstraintValue.make("FOS_yield_min", ">=", 0.0, FOS_T),
                    ConstraintValue.make("FOS_buckling_min", ">=", 0.0, FOS_T),
                    ConstraintValue.make("deflection_max", "<=", 1000.0, lim, "mm")]
            return Result(an["mass"], cons, False, {"mechanism": an["mechanism"]},
                          f"mechanism: {an['mechanism']}", time.time() - t0)
        fy, fb = an["fos_y"], an["fos_b"]
        my, mb = int(np.argmin(fy)), int(np.argmin(fb))
        vy = float(min(fy[my], 999.0))
        vb = float(min(fb[mb], 999.0))
        k = int(np.argmax(an["disp"]))
        dm = float(an["disp"][k] * 1000.0)
        cons = [ConstraintValue.make("FOS_yield_min", ">=", vy, FOS_T),
                ConstraintValue.make("FOS_buckling_min", ">=", vb, FOS_T),
                ConstraintValue.make("deflection_max", "<=", dm, lim, "mm")]
        diag = {"N_kN": [round(float(x) / 1e3, 4) for x in an["N"]],
                "fos_y": [round(float(min(x, 999.0)), 4) for x in fy],
                "fos_b": [round(float(min(x, 999.0)), 4) for x in fb],
                "L_m": [round(float(x), 4) for x in an["L"]],
                "max_disp_node": _node_name(d, k), "fos_y_member": my, "fos_b_member": mb,
                "r_mm": [round(x * 1000, 3) for x in d["r"]], "mat": list(d["mat"]),
                "active": list(d["active"]), "members": d["members"], "node_names": d["node_names"],
                "groups": d["groups"]}
        feas = all(c.satisfied for c in cons)
        return Result(float(an["mass"]), cons, feas, diag, None, time.time() - t0)

    def render(self, res: Result) -> str:
        g = res.diagnostics
        out = ["ANALYSIS (2-D pin-jointed truss, linear static)"]
        if res.failure:
            out.append(f"FAILED: {res.failure}")
            out.append(f"total mass {res.objective:.2f} kg (no forces: the structure is a mechanism)")
            return "\n".join(out)
        n_act = sum(g["active"])
        out.append(f"total mass {res.objective:.2f} kg | installed members {n_act} of {len(g['active'])}")
        out.append("  id  nodes    L[m]   mat       r[mm]    N[kN]   FOS_y   FOS_b")
        for k, (a, b) in enumerate(g["members"]):
            if not g["active"][k]:
                continue
            nm = f"{g['node_names'][a]}-{g['node_names'][b]}"
            fb = "-" if g["fos_b"][k] >= 999 else f"{g['fos_b'][k]:.2f}"
            fy = "-" if g["fos_y"][k] >= 999 else f"{g['fos_y'][k]:.2f}"
            out.append(f"{k:4d}  {nm:7s} {g['L_m'][k]:5.2f}  {g['mat'][k]:9s} {g['r_mm'][k]:6.2f}  "
                       f"{g['N_kN'][k]:+8.1f}  {fy:>6s}  {fb:>6s}")
        for c in res.constraints:
            u = f" {c.units}" if c.units else ""
            where = ""
            if c.name == "FOS_yield_min":
                where = f" (member {g['fos_y_member']})"
            elif c.name == "FOS_buckling_min":
                where = f" (member {g['fos_b_member']})"
            elif c.name == "deflection_max":
                where = f" (node {g['max_disp_node']})"
            out.append(f"{c.name} = {c.value:.3f}{u}{where}  {c.op} {fmt_num(c.limit)}{u}  "
                       f"{'OK' if c.satisfied else 'VIOLATED'} (margin {c.margin:+.3f})")
        out.append("STATUS: " + ("FEASIBLE" if res.feasible else "INFEASIBLE"))
        return "\n".join(out)

    # key(): the base class hashes the whole design, which is the complete
    # solver input (geometry, loads, supports and the editable state).

    def describe(self, d: dict) -> str:
        X = np.array(d["nodes"], dtype=float)
        jn = {nid: j for j, nid in enumerate(d["joints"])}
        out = ["DESIGN"]
        rows = []
        for nid, nm in enumerate(d["node_names"]):
            y = X[nid, 1] + (d["dy"][jn[nid]] if nid in jn else 0.0)
            tag = f" J{jn[nid]} dy {d['dy'][jn[nid]]:+.3f}" if nid in jn else ""
            rows.append(f"{nm} ({X[nid, 0]:.2f}, {y:.3f}){tag}")
        out.append("nodes [m]: " + " | ".join(rows))
        out.append("  id  nodes    group     installed  mat       r[mm]")
        for k, (a, b) in enumerate(d["members"]):
            nm = f"{d['node_names'][a]}-{d['node_names'][b]}"
            out.append(f"{k:4d}  {nm:7s}  {d['groups'][k]:9s} {'yes' if d['active'][k] else 'no ':3s}        "
                       f"{d['mat'][k]:9s} {d['r'][k] * 1000:6.2f}")
        return "\n".join(out)

    # comparator helpers ------------------------------------------------
    def legal_edits(self, d: dict, rng=None) -> List[Edit]:
        out = []
        for k in range(self.M):
            if d["active"][k]:
                for f in (0.8, 0.9, 1.1, 1.25):
                    if R_MIN <= d["r"][k] * f <= R_MAX:
                        out.append(Edit("SCALE_RADIUS", (k, f)))
                for mname in MAT_NAMES:
                    if mname != d["mat"][k]:
                        out.append(Edit("SET_MATERIAL", (k, mname)))
                out.append(Edit("REMOVE_MEMBER", (k,)))
            else:
                out.append(Edit("INSTALL_MEMBER", (k,)))
        for j in range(self.J):
            for sgn in (-1, 1):
                v = round(d["dy"][j] + sgn * self.step, 4)
                if self.dy_lo <= v <= self.dy_hi:
                    out.append(Edit("MOVE_JOINT", (j, v)))
        for g in GROUPS:
            mem = [k for k in range(self.M) if d["active"][k] and (g == "all" or d["groups"][k] == g)]
            for f in (0.9, 1.1):
                if mem and all(R_MIN <= d["r"][k] * f <= R_MAX for k in mem):
                    out.append(Edit("SCALE_GROUP", (g, f)))
        return out

    def vector_space(self, d: dict) -> VectorSpace:
        names, lo, hi, kinds, log = [], [], [], [], []
        for k in range(self.M):
            names.append(f"r{k}"); lo.append(R_MIN); hi.append(R_MAX); kinds.append("cont"); log.append(True)
        for k in range(self.M):
            names.append(f"mat{k}"); lo.append(0.0); hi.append(len(MAT_NAMES) - 1e-6); kinds.append("cat"); log.append(False)
        for k in self.optional(d):
            names.append(f"active{k}"); lo.append(0.0); hi.append(1.0); kinds.append("bool"); log.append(False)
        for j in range(self.J):
            names.append(f"dy{j}"); lo.append(self.dy_lo); hi.append(self.dy_hi); kinds.append("cont"); log.append(False)
        return VectorSpace(names, lo, hi, kinds, log)

    @staticmethod
    def optional(d: dict) -> List[int]:
        return [k for k, o in enumerate(d["optional"]) if o]

    def to_vector(self, d: dict) -> List[float]:
        x = list(d["r"]) + [MAT_NAMES.index(m) + 0.5 for m in d["mat"]]
        x += [float(d["active"][k]) for k in self.optional(d)]
        x += list(d["dy"])
        return x

    def from_vector(self, x: Sequence[float], template: dict) -> dict:
        d = copy.deepcopy(template)
        M = self.M
        d["r"] = [_round_r(float(v)) for v in x[:M]]
        d["mat"] = [MAT_NAMES[min(len(MAT_NAMES) - 1, max(0, int(math.floor(v))))] for v in x[M:2 * M]]
        opt = self.optional(d)
        for k, v in zip(opt, x[2 * M:2 * M + len(opt)]):
            d["active"][k] = int(v >= 0.5)
        off = 2 * M + len(opt)
        d["dy"] = [float(round(min(self.dy_hi, max(self.dy_lo, v)), 4)) for v in x[off:off + self.J]]
        return d
