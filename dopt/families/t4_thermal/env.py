"""T4: 2-D continuum thermal layout of a populated board, steady conduction
solved with scikit-fem (P1 triangles, scipy sparse direct solve).

Backend: scikit-fem + scipy. EngiBench HeatConduction2D (withheld whole,
split i) runs on FEniCS/dolfin-adjoint; nothing here imports or shares its
code, meshes, geometries or data.

Physics (steady, 2-D, thin board of thickness t_b with optional spreader
sheets bonded to it):
    -div( G(x,y) grad T ) + 2 h_air (T - T_air) + h_sink chi_sink (T - T_cool) = q(x,y)
    G = k_board(x,y) t_b + k_sheet t_sheet         (in-plane conductance, W/K)
    q = P_i / footprint_i over each component's footprint (W/m^2)
Edges are adiabatic. Heat leaves through both faces to air (h_air) and
through the cold-plate pads under the board (h_sink to the coolant).
Junction temperature of component i: Tj_i = max board T under its footprint
+ theta_jb,i P_i.

Design (all lengths in mm in verbs and printouts):
    components  centre (x, y) and rotation (0 / 90 deg) of each movable part
    sinks       centre (x, y) of each cold-plate pad, inside the cold-plate zone
    spreader    per region of the A1..E4 grid: none or (material, thickness)
    k           per region: in-plane board conductivity (copper fill)
Objective: added thermal-management cost (USD, the brief's price table):
spreader sheets (per area + per area-thickness) and copper fill (per area x
fill fraction). Judged on cost past feasibility (r2_resolution.md, T4).
Constraints: Tj_i <= limit_i for every component; board max T <= limit;
added mass (sheets + fill above the laminate) <= the brief's mass budget.
"""

from __future__ import annotations

import copy
import math
import string
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ...env import ArgSpec, Edit, Result, VectorSpace, VerbSpec
from ..common import (FamilyEnv, constraint, make_record, num, seed_for, static_problem,
                      witness_entry)

FAMILY = "T4"
BUDGET_B = 40
SOLVER_VERSION = "scikit-fem P1 steady conduction v1"

SHEETS = {  # name: (in-plane k W/mK, density kg/m3, t_min mm, t_max mm, description,
            #        price USD per cm2, price USD per cm2 per mm of thickness)
    "Cu": (390.0, 8960.0, 0.035, 2.0, "copper sheet", 0.05, 0.10),
    "Al": (205.0, 2700.0, 0.1, 3.0, "aluminium 1100 sheet", 0.04, 0.03),
    "PGS": (1000.0, 2100.0, 0.017, 0.10, "pyrolytic graphite sheet", 0.45, 2.5),
}
RHO_CU, RHO_BOARD, K_CU = 8960.0, 1850.0, 390.0
FILL_MAX = 0.5                     # copper fill fraction ceiling for SET_REGION_K
FILL_PRICE = 0.25                  # USD per cm2 per unit fill fraction
SHEET_CHOICES = ("none", "Cu", "Al", "PGS")


_f = num


def region_names(nc: int, nr: int) -> List[str]:
    return ["%s%d" % (string.ascii_uppercase[c], r + 1) for r in range(nr) for c in range(nc)]


class ThermalEnv(FamilyEnv):
    family = FAMILY

    # ------------------------------------------------------------------ load
    def load(self, problem: dict) -> None:
        super().load(problem)
        sp = problem["spec"]
        self.sp = sp
        self.Lx, self.Ly = float(sp["Lx_mm"]), float(sp["Ly_mm"])
        self.nc, self.nr = int(sp["grid_cols"]), int(sp["grid_rows"])
        self.regions = region_names(self.nc, self.nr)
        self.comps = {c["name"]: c for c in sp["components"]}
        self.sinks = {s["name"]: s for s in sp["sinks"]}
        self._mesh_ready = False
        import skfem
        self.solver = {"name": "scikit-fem", "version": getattr(skfem, "__version__", "?"),
                       "settings": {"element": "P1 triangle", "h_mm": sp.get("mesh_h_mm"),
                                    "intorder": 3, "linear_solver": "scipy spsolve"}}

    def _ensure_mesh(self):
        if self._mesh_ready:
            return
        from skfem import Basis, ElementTriP1, MeshTri
        h = float(self.sp["mesh_h_mm"])
        nx = max(8, int(round(self.Lx / h)))
        ny = max(8, int(round(self.Ly / h)))
        xs = np.linspace(0.0, self.Lx * 1e-3, nx + 1)
        ys = np.linspace(0.0, self.Ly * 1e-3, ny + 1)
        self.mesh = MeshTri.init_tensor(xs, ys)
        self.basis = Basis(self.mesh, ElementTriP1(), intorder=3)
        self.nodes_mm = self.mesh.p * 1e3
        self._mesh_ready = True

    # ---------------------------------------------------------------- grammar
    def movable(self) -> List[str]:
        return [n for n, c in self.comps.items() if not c.get("fixed")]

    def grammar(self) -> List[VerbSpec]:
        mov = tuple(self.movable())
        reg = ArgSpec("region", "enum", choices=tuple(self.regions),
                      doc="grid cell; several cells take a BUNDLE")
        return [
            VerbSpec("PLACE", (ArgSpec("component", "enum", choices=mov),
                               ArgSpec("x", "float", "mm", 0.0, self.Lx),
                               ArgSpec("y", "float", "mm", 0.0, self.Ly)),
                     "move a component's centre to (x, y)"),
            VerbSpec("ROTATE", (ArgSpec("component", "enum", choices=mov),),
                     "turn a component's footprint by 90 deg about its centre"),
            VerbSpec("MOVE_SINK", (ArgSpec("sink", "enum", choices=tuple(self.sinks)),
                                   ArgSpec("x", "float", "mm", 0.0, self.Lx),
                                   ArgSpec("y", "float", "mm", 0.0, self.Ly)),
                     "move a cold-plate pad's centre to (x, y); the pad stays inside the rail"),
            VerbSpec("ADD_SPREADER", (reg, ArgSpec("material", "enum", choices=tuple(SHEETS)),
                                      ArgSpec("t", "float", "mm", 0.017, 3.0,
                                              doc="thickness within the material's range in the brief")),
                     "bond a spreader sheet over the region (replaces a sheet already there)"),
            VerbSpec("REMOVE_SPREADER", (reg,), "remove the spreader sheet from the region"),
            VerbSpec("SET_REGION_K", (reg, ArgSpec("k", "float", "W/mK", float(self.sp["k_board"]),
                                                   self.k_max())),
                     "set the board's in-plane conductivity in the region (copper fill)"),
        ]

    def k_max(self) -> float:
        k0 = float(self.sp["k_board"])
        return round(k0 + FILL_MAX * (K_CU - k0), 1)

    def apply_edit(self, d: dict, e: Edit) -> Tuple[Optional[dict], Optional[str]]:
        v, a = e.verb, e.args
        if v == "PLACE":
            d["components"][a[0]][0] = float(a[1])
            d["components"][a[0]][1] = float(a[2])
        elif v == "ROTATE":
            d["components"][a[0]][2] = 1 - int(d["components"][a[0]][2])
        elif v == "MOVE_SINK":
            d["sinks"][a[0]] = [float(a[1]), float(a[2])]
        elif v == "ADD_SPREADER":
            k_, rho, tmin, tmax = SHEETS[a[1]][:4]
            t = float(a[2])
            if not (tmin <= t <= tmax):
                return None, "%s sheet thickness %g mm outside %g..%g mm" % (a[1], t, tmin, tmax)
            d["spreader"][a[0]] = [a[1], t]
        elif v == "REMOVE_SPREADER":
            d["spreader"][a[0]] = None
        elif v == "SET_REGION_K":
            d["k"][a[0]] = float(a[1])
        else:
            return None, "unknown verb %s" % v
        return d, None

    def _rect(self, name: str, d: dict) -> Tuple[float, float, float, float]:
        c = self.comps[name]
        x, y, rot = d["components"][name]
        w, h = (c["h_mm"], c["w_mm"]) if int(rot) else (c["w_mm"], c["h_mm"])
        return (x - w / 2, y - h / 2, x + w / 2, y + h / 2)

    def _sink_rect(self, name: str, d: dict):
        s = self.sinks[name]
        x, y = d["sinks"][name]
        return (x - s["w_mm"] / 2, y - s["h_mm"] / 2, x + s["w_mm"] / 2, y + s["h_mm"] / 2)

    @staticmethod
    def _overlap(a, b, gap=0.0) -> bool:
        # 1e-9 tolerance: a flush placement (34.8 - 15.4/2 = 27.099999999999998 vs 27.1) is legal
        eps = 1e-9
        return not (a[2] + gap <= b[0] + eps or b[2] + gap <= a[0] + eps
                    or a[3] + gap <= b[1] + eps or b[3] + gap <= a[1] + eps)

    def check_design(self, d: dict) -> Optional[str]:
        gap = float(self.sp["clearance_mm"])
        names = list(self.comps)
        rects = {n: self._rect(n, d) for n in names}
        for n, r in rects.items():
            if r[0] < gap - 1e-9 or r[1] < gap - 1e-9 or r[2] > self.Lx - gap + 1e-9 or r[3] > self.Ly - gap + 1e-9:
                return "%s footprint (%s) leaves the board's %g mm edge clearance" % (
                    n, ", ".join(_f(v) for v in r), gap)
            for ko in self.sp["keepouts"]:
                if self._overlap(r, ko["rect_mm"]):
                    return "%s footprint overlaps keep-out %s" % (n, ko["name"])
            if self._overlap(r, self.sp["sink_zone_mm"]):
                return "%s footprint sits on the cold-plate rail (clamp zone, no components)" % n
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                if self._overlap(rects[a], rects[b], gap):
                    return "%s and %s footprints closer than %g mm" % (a, b, gap)
        z = self.sp["sink_zone_mm"]
        srects = {n: self._sink_rect(n, d) for n in self.sinks}
        for n, r in srects.items():
            if r[0] < z[0] - 1e-9 or r[1] < z[1] - 1e-9 or r[2] > z[2] + 1e-9 or r[3] > z[3] + 1e-9:
                return "%s pad (%s) leaves the cold-plate zone" % (n, ", ".join(_f(v) for v in r))
        sn = list(self.sinks)
        for i, a in enumerate(sn):
            for b in sn[i + 1:]:
                if self._overlap(srects[a], srects[b]):
                    return "%s and %s pads overlap" % (a, b)
        return None

    # ----------------------------------------------------------------- fields
    def _region_index(self, xm, ym):
        c = np.clip((xm / (self.Lx * 1e-3) * self.nc).astype(int), 0, self.nc - 1)
        r = np.clip((ym / (self.Ly * 1e-3) * self.nr).astype(int), 0, self.nr - 1)
        return r * self.nc + c

    def _fields(self, d: dict):
        k0 = float(self.sp["k_board"])
        tb = float(self.sp["t_board_mm"]) * 1e-3
        G = np.zeros(len(self.regions))
        for i, r in enumerate(self.regions):
            g = float(d["k"][r]) * tb
            if d["spreader"][r] is not None:
                m, t = d["spreader"][r]
                g += SHEETS[m][0] * float(t) * 1e-3
            G[i] = g
        comps = []
        for n, c in self.comps.items():
            x0, y0, x1, y1 = [v * 1e-3 for v in self._rect(n, d)]
            comps.append((x0, y0, x1, y1, float(c["power_w"]) / ((x1 - x0) * (y1 - y0))))
        sinks = [[v * 1e-3 for v in self._sink_rect(n, d)] for n in self.sinks]
        return G, comps, sinks

    @staticmethod
    def _inside(x, y, r):
        return (x >= r[0]) & (x <= r[2]) & (y >= r[1]) & (y <= r[3])

    def added_mass_g(self, d: dict) -> Tuple[float, float, float]:
        area = (self.Lx / self.nc) * (self.Ly / self.nr) * 1e-6
        k0 = float(self.sp["k_board"])
        tb = float(self.sp["t_board_mm"]) * 1e-3
        ms = mf = 0.0
        for r in self.regions:
            if d["spreader"][r] is not None:
                m, t = d["spreader"][r]
                ms += SHEETS[m][1] * float(t) * 1e-3 * area
            phi = (float(d["k"][r]) - k0) / (K_CU - k0)
            mf += phi * (RHO_CU - RHO_BOARD) * tb * area
        return 1e3 * (ms + mf), 1e3 * ms, 1e3 * mf

    def added_cost(self, d: dict) -> Tuple[float, float, float]:
        cm2 = (self.Lx / self.nc) * (self.Ly / self.nr) / 100.0
        k0 = float(self.sp["k_board"])
        cs = cf = 0.0
        for r in self.regions:
            if d["spreader"][r] is not None:
                m, t = d["spreader"][r]
                cs += cm2 * (SHEETS[m][5] + SHEETS[m][6] * float(t))
            cf += cm2 * FILL_PRICE * (float(d["k"][r]) - k0) / (K_CU - k0)
        return cs + cf, cs, cf

    # ----------------------------------------------------------------- solve
    def _solve(self, d: dict) -> Result:
        from scipy.sparse.linalg import spsolve
        from skfem import BilinearForm, Functional, LinearForm, asm
        from skfem.helpers import dot, grad
        self._ensure_mesh()
        sp = self.sp
        G, comps, sinks = self._fields(d)
        h_air, T_air = float(sp["h_air"]), float(sp["T_air_c"])
        h_s, T_c = float(sp["h_sink"]), float(sp["T_cool_c"])
        env = self

        def gfield(x, y):
            return G[env._region_index(x, y)]

        def sinkchi(x, y):
            s = np.zeros_like(x)
            for r in sinks:
                s = np.where(env._inside(x, y, r), 1.0, s)
            return s

        def qfield(x, y):
            q = np.zeros_like(x)
            for (x0, y0, x1, y1, qq) in comps:
                q = q + np.where((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1), qq, 0.0)
            return q

        @BilinearForm
        def a(u, v, w):
            x, y = w.x
            return gfield(x, y) * dot(grad(u), grad(v)) + (2 * h_air + h_s * sinkchi(x, y)) * u * v

        @LinearForm
        def l(v, w):
            x, y = w.x
            return (qfield(x, y) + 2 * h_air * T_air + h_s * sinkchi(x, y) * T_c) * v

        A = asm(a, self.basis)
        b = asm(l, self.basis)
        T = spsolve(A.tocsc(), b)
        if not np.all(np.isfinite(T)):
            raise RuntimeError("non-finite temperature field")
        Ti = self.basis.interpolate(T)

        p_in = float(sum(c["power_w"] for c in self.comps.values()))
        sink_q = []
        for r in sinks:
            @Functional
            def fs(w, r=r):
                x, y = w.x
                return h_s * np.where(env._inside(x, y, r), 1.0, 0.0) * (w["T"] - T_c)
            sink_q.append(float(asm(fs, self.basis, T=Ti)))

        @Functional
        def fa(w):
            return 2 * h_air * (w["T"] - T_air)
        air_q = float(asm(fa, self.basis, T=Ti))

        px, py = self.nodes_mm
        rows, cons = [], []
        for n, c in self.comps.items():
            r = self._rect(n, d)
            m = (px >= r[0] - 1e-9) & (px <= r[2] + 1e-9) & (py >= r[1] - 1e-9) & (py <= r[3] + 1e-9)
            tb_max = float(T[m].max()) if m.any() else float("nan")
            tb_mean = float(T[m].mean()) if m.any() else float("nan")
            tj = tb_max + float(c["theta_jb"]) * float(c["power_w"])
            x, y, rot = d["components"][n]
            rows.append([n, x, y, int(rot), float(c["power_w"]), tb_mean, tb_max, tj,
                         float(c["t_limit_c"])])
            cons.append(constraint("Tj_%s" % n, "<=", tj, float(c["t_limit_c"]), "C"))
        imax = int(np.argmax(T))
        cons.append(constraint("T_board_max", "<=", float(T[imax]), float(sp["t_board_limit_c"]), "C"))
        # region maxima grid
        rid = self._region_index(px * 1e-3, py * 1e-3)
        rmax = [float(T[rid == i].max()) for i in range(len(self.regions))]
        mass, ms, mf = self.added_mass_g(d)
        cost, cs, cf = self.added_cost(d)
        if sp.get("mass_budget_g") is not None:
            cons.append(constraint("added_mass", "<=", mass, float(sp["mass_budget_g"]), "g"))
        native = {"n_nodes": int(self.mesh.p.shape[1]), "n_elements": int(self.mesh.t.shape[1]),
                  "p_in_w": p_in, "sink_q_w": dict(zip(self.sinks, sink_q)), "air_q_w": air_q,
                  "components": rows, "region_max_c": rmax,
                  "board_max_c": float(T[imax]), "board_max_at_mm": [float(px[imax]), float(py[imax])],
                  "board_min_c": float(T.min()), "mass_g": [mass, ms, mf], "cost_usd": [cost, cs, cf]}
        bal = (sum(sink_q) + air_q - p_in) / max(p_in, 1e-12)
        return Result(float(cost), cons, all(c.satisfied for c in cons),
                      {"native": native, "energy_balance_rel_err": bal}, None, 0.0)

    # ---------------------------------------------------------------- render
    def render(self, res: Result) -> str:
        n = res.diagnostics.get("native") or {}
        out = ["SCIKIT-FEM STEADY CONDUCTION (P1 triangles)"]
        if not n:
            out.append("NO RESULT: %s" % (res.failure or "solver failure"))
            return "\n".join(out)
        out.append("Mesh %d nodes, %d elements" % (n["n_nodes"], n["n_elements"]))
        out.append("Heat in %s W; to cold plate %s; to air (both faces) %s W"
                   % (_f(n["p_in_w"]), ", ".join("%s %s W" % (k, _f(v)) for k, v in n["sink_q_w"].items()),
                      _f(n["air_q_w"])))
        out.append("COMPONENTS: name x y [mm] rot | P W | board T mean / max under footprint C | "
                   "Tj C | limit C")
        for (nm, x, y, rot, P, tm, tx, tj, lim) in n["components"]:
            out.append("%-4s %6.1f %6.1f %s | %s | %s / %s | %s | %s" % (
                nm, x, y, "90" if rot else "0", _f(P), _f(tm), _f(tx), _f(tj), _f(lim)))
        out.append("REGION MAXIMUM TEMPERATURE (C), row %d at top:" % self.nr)
        out.append("      " + "".join("%-8s" % string.ascii_uppercase[c] for c in range(self.nc)))
        for r in range(self.nr - 1, -1, -1):
            out.append("%-5s " % (r + 1) + "".join("%-8s" % _f(n["region_max_c"][r * self.nc + c])
                                                   for c in range(self.nc)))
        out.append("Board max %s C at (%s, %s) mm; board min %s C" % (
            _f(n["board_max_c"]), _f(n["board_max_at_mm"][0]), _f(n["board_max_at_mm"][1]),
            _f(n["board_min_c"])))
        m, ms, mf = n["mass_g"]
        c_, cs, cf = n["cost_usd"]
        out.append("Added cost %s USD (spreader sheets %s, copper fill %s); added mass %s g (sheets %s g, "
                   "fill %s g)" % (_f(c_), _f(cs), _f(cf), _f(m), _f(ms), _f(mf)))
        for c in res.constraints:
            out.append("%-14s %s %s : %s %s (margin %+.4f)" % (
                c.name, c.op, _f(c.limit), _f(c.value), "ok" if c.satisfied else "VIOLATED", c.margin))
        out.append("FEASIBLE: %s" % ("yes" if res.feasible else "no"))
        return "\n".join(out)

    def describe(self, d: dict) -> str:
        out = ["DESIGN"]
        out.append("components: " + "; ".join(
            "%s (%.6g, %.6g)%s" % (n, v[0], v[1], " rot90" if v[2] else "")
            for n, v in d["components"].items()))
        out.append("cold-plate pads: " + "; ".join("%s (%.6g, %.6g)" % (n, v[0], v[1])
                                                   for n, v in d["sinks"].items()))
        sh = ["%s %s %g mm" % (r, d["spreader"][r][0], d["spreader"][r][1])
              for r in self.regions if d["spreader"][r] is not None]
        out.append("spreader sheets: " + ("; ".join(sh) if sh else "none"))
        k0 = float(self.sp["k_board"])
        kk = ["%s %g" % (r, d["k"][r]) for r in self.regions if abs(float(d["k"][r]) - k0) > 1e-12]
        out.append("board k (W/mK) other than %g: %s" % (k0, "; ".join(kk) if kk else "none"))
        return "\n".join(out)

    # ------------------------------------------------------- comparator helpers
    def legal_edits(self, d: dict, rng=None) -> List[Edit]:
        out = []
        for n in self.movable():
            x, y, _ = d["components"][n]
            for dx, dy in ((-5, 0), (5, 0), (0, -5), (0, 5)):
                out.append(Edit("PLACE", (n, float(x + dx), float(y + dy))))
            out.append(Edit("ROTATE", (n,)))
        for s, (x, y) in d["sinks"].items():
            for dx, dy in ((-5, 0), (5, 0), (0, -5), (0, 5)):
                out.append(Edit("MOVE_SINK", (s, float(x + dx), float(y + dy))))
        k0, km = float(self.sp["k_board"]), self.k_max()
        for r in self.regions:
            cur = d["spreader"][r]
            for mat, t in (("Cu", 0.5), ("Al", 1.0), ("PGS", 0.05)):
                if cur != [mat, t]:
                    out.append(Edit("ADD_SPREADER", (r, mat, t)))
            if cur is not None:
                out.append(Edit("REMOVE_SPREADER", (r,)))
                # the installed sheet's material at half and at double its thickness
                m, t = cur[0], float(cur[1])
                for t2 in (max(SHEETS[m][2], round(t / 2, 4)), min(SHEETS[m][3], round(2 * t, 4))):
                    if t2 != t:
                        out.append(Edit("ADD_SPREADER", (r, m, t2)))
            k = float(d["k"][r])
            for kv in (round(min(km, k + 0.25 * (km - k0)), 2), round(max(k0, k - 0.25 * (km - k0)), 2)):
                if kv != d["k"][r]:
                    out.append(Edit("SET_REGION_K", (r, kv)))
        seen, res = set(), []
        for e in out:
            if e.text() in seen or self.apply(d, e)[0] is None:
                continue
            seen.add(e.text())
            res.append(e)
        return res

    def vector_space(self, d: dict) -> VectorSpace:
        names, lo, hi, kinds, log = [], [], [], [], []
        for n in self.movable():
            names += ["%s_x" % n, "%s_y" % n, "%s_rot" % n]
            lo += [0.0, 0.0, 0.0]; hi += [self.Lx, self.Ly, 1.0]
            kinds += ["cont", "cont", "bool"]; log += [False] * 3
        z = self.sp["sink_zone_mm"]
        for s in self.sinks:
            names += ["%s_x" % s, "%s_y" % s]; lo += [z[0], z[1]]; hi += [z[2], z[3]]
            kinds += ["cont", "cont"]; log += [False, False]
        k0, km = float(self.sp["k_board"]), self.k_max()
        for r in self.regions:
            names += ["%s_sheet" % r, "%s_t" % r, "%s_k" % r]
            lo += [0.0, 0.017, k0]; hi += [len(SHEET_CHOICES) - 1e-6, 3.0, km]
            kinds += ["cat", "cont", "cont"]; log += [False, True, False]
        return VectorSpace(names, lo, hi, kinds, log)

    def to_vector(self, d: dict) -> List[float]:
        x = []
        for n in self.movable():
            cx, cy, rot = d["components"][n]
            x += [float(cx), float(cy), float(rot)]
        for s in self.sinks:
            x += [float(v) for v in d["sinks"][s]]
        for r in self.regions:
            sh = d["spreader"][r]
            x += [SHEET_CHOICES.index(sh[0] if sh else "none") + 0.5, float(sh[1]) if sh else 0.1,
                  float(d["k"][r])]
        return x

    def from_vector(self, x: Sequence[float], template: dict) -> dict:
        d = copy.deepcopy(template)
        i = 0
        for n in self.movable():
            d["components"][n] = [float(x[i]), float(x[i + 1]), int(x[i + 2] >= 0.5)]
            i += 3
        for s in self.sinks:
            d["sinks"][s] = [float(x[i]), float(x[i + 1])]
            i += 2
        k0, km = float(self.sp["k_board"]), self.k_max()
        for r in self.regions:
            mat = SHEET_CHOICES[min(len(SHEET_CHOICES) - 1, max(0, int(math.floor(x[i]))))]
            if mat == "none":
                d["spreader"][r] = None
            else:
                t = float(min(SHEETS[mat][3], max(SHEETS[mat][2], x[i + 1])))
                d["spreader"][r] = [mat, t]
            d["k"][r] = float(min(km, max(k0, x[i + 2])))
            i += 3
        return d

    # ----------------------------------------------------------------- brief
    def brief(self) -> str:
        sp = self.sp
        cw, rh = self.Lx / self.nc, self.Ly / self.nr
        k0 = float(sp["k_board"])
        out = ["DESIGN BRIEF: thermal layout of a %g x %g mm board (x right, y up, origin at the "
               "lower-left corner), steady state." % (self.Lx, self.Ly),
               "BOARD: thickness %g mm, in-plane conductivity %g W/mK; both faces lose heat to air at "
               "%g W/m2K, air %g C. Edges adiabatic." % (sp["t_board_mm"], k0, sp["h_air"], sp["T_air_c"]),
               "COLD PLATE: pads under the board conduct to coolant at %g C with %g W/m2K over the pad "
               "area. Pads must lie inside the cold-plate rail x %g..%g, y %g..%g mm and must not "
               "overlap. The rail is the clamp zone: no component may sit on it." % (sp["T_cool_c"], sp["h_sink"], *sp["sink_zone_mm"][0:1],
                             sp["sink_zone_mm"][2], sp["sink_zone_mm"][1], sp["sink_zone_mm"][3])]
        for s in sp["sinks"]:
            out.append("  %s pad %g x %g mm" % (s["name"], s["w_mm"], s["h_mm"]))
        out.append("COMPONENTS (footprint w x h mm at rotation 0; heat spread uniformly over the "
                   "footprint; Tj = max board temperature under the footprint + theta_jb x P):")
        for c in sp["components"]:
            out.append("  %s %s: %g x %g mm, %g W, theta_jb %g K/W, Tj limit %g C%s" % (
                c["name"], c["kind"], c["w_mm"], c["h_mm"], c["power_w"], c["theta_jb"],
                c["t_limit_c"], ", FIXED in place" if c.get("fixed") else ""))
        out.append("Placement rules: footprints stay %g mm inside the board edge and %g mm apart, "
                   "and clear of keep-outs: %s." % (
                       sp["clearance_mm"], sp["clearance_mm"],
                       "; ".join("%s x %g..%g, y %g..%g mm" % (k["name"], k["rect_mm"][0], k["rect_mm"][2],
                                                              k["rect_mm"][1], k["rect_mm"][3])
                                 for k in sp["keepouts"]) or "none"))
        out.append("REGIONS: columns A..%s split x into %g mm strips, rows 1..%d split y into %g mm "
                   "strips (A1 lower-left)." % (string.ascii_uppercase[self.nc - 1], cw, self.nr, rh))
        out.append("SPREADER SHEETS (one per region, bonded over the whole region; sheet conductance "
                   "adds to the board's): " + "; ".join(
                       "%s %s k %g W/mK, %g kg/m3, %g..%g mm, price %g USD/cm2 + %g USD/cm2 per mm"
                       % (n, v[4], v[0], v[1], v[2], v[3], v[5], v[6]) for n, v in SHEETS.items()) + ".")
        out.append("COPPER FILL: a region's board conductivity can be raised from %g to %g W/mK; "
                   "fill fraction = (k - %g)/(%g - %g) of the board volume is copper (%g kg/m3) in "
                   "place of laminate (%g kg/m3); price %g USD/cm2 x fill fraction." % (
                       k0, self.k_max(), k0, K_CU, k0, RHO_CU, RHO_BOARD, FILL_PRICE))
        out.append("REQUIREMENTS: every component Tj <= its limit; board maximum temperature <= %g C; "
                   "added mass (sheets + copper fill above the laminate) <= %g g." % (
                       sp["t_board_limit_c"], sp.get("mass_budget_g", float("inf"))))
        out.append("OBJECTIVE: minimise the added cost (sheets + copper fill), in USD.")
        out.append("Solver: 2-D finite elements (P1 triangles, h = %g mm)." % sp["mesh_h_mm"])
        return "\n".join(out)

    # ------------------------------------------------------------ witnesses
    def worst(self, d: dict) -> Tuple[bool, float, float]:
        """(feasible incl. mass budget, worst THERMAL margin K, cost USD); one solve."""
        r = self.solve(d)
        if r.failure:
            return False, -1e9, 1e9
        wm = min(c.limit - c.value for c in r.constraints if c.name != "added_mass")
        return r.feasible, wm, float(r.objective)

    def thermal_ok(self, d: dict) -> bool:
        return self.worst(d)[1] >= 0.0

    def uniform(self, d: dict, mat: str, t: float) -> dict:
        e = copy.deepcopy(d)
        for r in self.regions:
            e["spreader"][r] = [mat, round(t, 3)] if t > 0 else None
        return e

    def uniform_cu(self, d: dict, t: float) -> dict:
        return self.uniform(d, "Cu", t)

    def min_uniform(self, d: dict, mat: str = "Cu") -> Optional[dict]:
        """Thinnest uniform sheet of `mat` that meets the thermal limits
        (bisection; the mass budget is not checked here)."""
        lo, hi = SHEETS[mat][2], SHEETS[mat][3]
        if not self.thermal_ok(self.uniform(d, mat, hi)):
            return None
        if self.thermal_ok(self.uniform(d, mat, lo)):
            return self.uniform(d, mat, lo)
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            if self.thermal_ok(self.uniform(d, mat, mid)):
                hi = mid
            else:
                lo = mid
        return self.uniform(d, mat, min(SHEETS[mat][3], math.ceil(hi * 1000) / 1000))

    def min_uniform_cu(self, d: dict, t_hi: float = 2.0) -> Optional[dict]:
        return self.min_uniform(d, "Cu")

    def cheapest_uniform(self, d: dict) -> Optional[dict]:
        """Ordinary witness: of the three thinnest uniform sheets that meet the
        thermal limits, the cheapest one inside the mass budget."""
        best = None
        for mat in SHEETS:
            e = self.min_uniform(d, mat)
            if e is None:
                continue
            ok, _wm, cost = self.worst(e)
            if ok and (best is None or cost < best[0]):
                best = (cost, e)
        return None if best is None else best[1]

    def improve(self, d: dict, rng: np.random.Generator, passes: int = 6) -> dict:
        """Better witness: pads and parts moved to lower the worst margin
        (pattern search over legal positions), then the uniform sheet re-sized
        and thinned / removed / swapped region by region while feasible.
        6 passes (3x the v1-v3 2)."""
        cur, wm = self.optimize_layout(d, rng, passes)
        return self._thin(cur, d, passes)

    def rail_side(self) -> Optional[str]:
        z, eps = self.sp["sink_zone_mm"], 1e-9
        full_x = abs(z[0]) < eps and abs(z[2] - self.Lx) < eps
        full_y = abs(z[1]) < eps and abs(z[3] - self.Ly) < eps
        if full_x and abs(z[1]) < eps and z[3] < self.Ly:
            return "bottom"
        if full_x and abs(z[3] - self.Ly) < eps and z[1] > 0:
            return "top"
        if full_y and abs(z[2] - self.Lx) < eps and z[0] > 0:
            return "right"
        if full_y and abs(z[0]) < eps and z[2] < self.Lx:
            return "left"
        return None

    def rail_flush(self, n: str, d: dict) -> List[Tuple[float, float, int]]:
        """Positions with part n's footprint flush against the cold-plate rail, both
        rotations, along the rail at the pad centres and at 7 evenly spaced stations."""
        side = self.rail_side()
        if side is None:
            return []
        z, c = self.sp["sink_zone_mm"], self.comps[n]
        along_len = self.Lx if side in ("bottom", "top") else self.Ly
        stations = [float(v) for v in np.linspace(0.1 * along_len, 0.9 * along_len, 7)]
        for s in self.sinks:
            px, py = d["sinks"][s]
            stations.append(float(px if side in ("bottom", "top") else py))
        out = []
        for rot in (0, 1):
            w, h = (c["h_mm"], c["w_mm"]) if rot else (c["w_mm"], c["h_mm"])
            for a in stations:
                if side == "bottom":
                    out.append((round(a, 2), round(z[3] + h / 2, 2), rot))
                elif side == "top":
                    out.append((round(a, 2), round(z[1] - h / 2, 2), rot))
                elif side == "right":
                    out.append((round(z[0] - w / 2, 2), round(a, 2), rot))
                else:
                    out.append((round(z[2] + w / 2, 2), round(a, 2), rot))
        return out

    def optimize_layout(self, d: dict, rng: np.random.Generator, passes: int = 2):
        """Pattern search over pad and part positions on the worst margin: for each part,
        all 84 grid points (7 x 6 x 2 rotations) and the rail-flush positions."""
        cur = copy.deepcopy(d)
        ok, wm, mass = self.worst(cur)
        z = self.sp["sink_zone_mm"]
        for _ in range(passes):
            for s in self.sinks:
                best = (wm, cur["sinks"][s])
                for x in np.linspace(z[0], z[2], 6):
                    for y in np.linspace(z[1], z[3], 4):
                        e = copy.deepcopy(cur)
                        e["sinks"][s] = [round(float(x), 1), round(float(y), 1)]
                        sx = self.sinks[s]
                        e["sinks"][s][0] = round(min(max(e["sinks"][s][0], z[0] + sx["w_mm"] / 2), z[2] - sx["w_mm"] / 2), 1)
                        e["sinks"][s][1] = round(min(max(e["sinks"][s][1], z[1] + sx["h_mm"] / 2), z[3] - sx["h_mm"] / 2), 1)
                        if self.check_design(e):
                            continue
                        o, w, _ = self.worst(e)
                        if w > best[0] + 1e-6:
                            best = (w, list(e["sinks"][s]))
                cur["sinks"][s] = best[1]
                wm = best[0]
            order = sorted([n for n, c in self.comps.items() if not c.get("fixed")],
                           key=lambda n: -self.comps[n]["power_w"])
            for n in order:
                best = (wm, list(cur["components"][n]))
                cands = [(round(float(x), 1), round(float(y), 1), rot)
                         for x in np.linspace(0.1 * self.Lx, 0.9 * self.Lx, 7)
                         for y in np.linspace(0.1 * self.Ly, 0.9 * self.Ly, 6) for rot in (0, 1)]
                cands += self.rail_flush(n, cur)
                for x, y, rot in cands:
                    e = copy.deepcopy(cur)
                    e["components"][n] = [x, y, rot]
                    if self.check_design(e):
                        continue
                    o, w, _ = self.worst(e)
                    if w > best[0] + 1e-6:
                        best = (w, list(e["components"][n]))
                cur["components"][n] = best[1]
                wm = best[0]
        return cur, wm

    def _thin(self, cur: dict, d: dict, passes: int = 2) -> dict:
        # re-size: cheapest uniform sheet for the new layout
        sized = self.cheapest_uniform(cur)
        if sized is not None:
            cur = sized
        ok, wm, cost = self.worst(cur)
        if not ok:
            return d
        # region by region: remove, thin, or swap the sheet while feasible and cheaper
        for _ in range(passes):
            gained = False
            for r in self.regions:
                if cur["spreader"][r] is None:
                    continue
                m, t = cur["spreader"][r]
                trials = [None, [m, round(t * 0.5, 3)], [m, round(t * 0.75, 3)],
                          ["Al", min(3.0, round(2 * t, 3))], ["Cu", t], ["PGS", 0.05]]
                for tr in trials:
                    if tr is not None and (tr[1] < SHEETS[tr[0]][2] or tr == [m, t]):
                        continue
                    e = copy.deepcopy(cur)
                    e["spreader"][r] = tr
                    o, w, c2 = self.worst(e)
                    if o and c2 < cost - 1e-9:
                        cur, cost, gained = e, c2, True
                        break
            if not gained:
                break
        return cur


# ---------------------------------------------------------------------------
# generator
# ---------------------------------------------------------------------------

OBJECTIVE = {"name": "added_cost", "units": "USD", "direction": "min"}
_KINDS = [("CPU", 8, 18, 4, 20, 0.3, 1.0, (95, 100, 105)), ("FPGA", 10, 20, 3, 12, 0.4, 1.2, (100, 105)),
          ("PMIC", 5, 9, 1, 4, 1.0, 3.0, (105, 125)), ("DRAM", 6, 12, 0.5, 2.5, 2.0, 4.0, (85, 95)),
          ("LDO", 3, 6, 0.3, 1.5, 3.0, 8.0, (125,)), ("PA", 4, 8, 2, 8, 0.8, 2.0, (100, 110)),
          ("MOSFET", 5, 8, 1, 5, 0.5, 1.5, (125, 150))]


def _random_layout(env: ThermalEnv, rng, d: dict, tries: int = 400) -> bool:
    for n, c in env.comps.items():
        if c.get("fixed"):
            continue
        for _ in range(tries):
            x = float(rng.uniform(0.08 * env.Lx, 0.92 * env.Lx))
            y = float(rng.uniform(0.08 * env.Ly, 0.92 * env.Ly))
            d["components"][n] = [round(x, 1), round(y, 1), int(rng.integers(2))]
            if env._check_partial(d, n) is None:
                break
        else:
            return False
    return env.check_design(d) is None


def _check_partial(self, d, upto):
    gap = float(self.sp["clearance_mm"])
    names = list(self.comps)
    placed = names[: names.index(upto) + 1]
    others = [n for n in placed[:-1]] + [n for n in names if self.comps[n].get("fixed")
                                         and n not in placed]
    rects = {n: self._rect(n, d) for n in placed + others}
    r = rects[upto]
    if r[0] < gap or r[1] < gap or r[2] > self.Lx - gap or r[3] > self.Ly - gap:
        return "edge"
    for ko in self.sp["keepouts"]:
        if self._overlap(r, ko["rect_mm"]):
            return "keepout"
    if self._overlap(r, self.sp["sink_zone_mm"]):
        return "rail"
    for n in others:
        if n != upto and self._overlap(rects[n], r, gap):
            return "overlap"
    return None


ThermalEnv._check_partial = _check_partial


def make_problem(index: int, split: str = "train", base_seed: int = 20261202,
                 witnesses: bool = True) -> dict:
    seed = seed_for(FAMILY, index, base_seed)
    rng = np.random.default_rng(seed)
    for attempt in range(20):
        rec = _try_problem(index, rng, split, seed, attempt, witnesses)
        if rec is not None:
            return rec
    raise RuntimeError("T4 generator: no acceptable problem for index %d" % index)


def _try_problem(index, rng, split, seed, attempt, witnesses):
    Lx = float(round(rng.uniform(80, 160)))
    Ly = float(round(rng.uniform(60, min(120, Lx))))
    nc, nr = 5, 4
    h = round(max(1.0, math.sqrt(Lx * Ly / 9000.0)), 2)
    n_comp = int(rng.integers(4, 8))
    kinds = [_KINDS[0]] + [_KINDS[int(i)] for i in rng.integers(1, len(_KINDS), size=n_comp - 1)]
    comps = []
    for i, (kind, smin, smax, pmin, pmax, thmin, thmax, lims) in enumerate(kinds):
        w = float(round(rng.uniform(smin, smax), 1))
        hh = float(round(w * rng.uniform(0.6, 1.0), 1))
        comps.append({"name": "U%d" % (i + 1), "kind": kind, "w_mm": w, "h_mm": hh,
                      "power_w": float(rng.uniform(pmin, pmax)),
                      "theta_jb": float(round(rng.uniform(thmin, thmax), 2)),
                      "t_limit_c": float(lims[int(rng.integers(len(lims)))])})
    if rng.random() < 0.5:
        # a fixed edge part (connector-side regulator)
        c = comps[-1]
        c["fixed"] = True
    edge = int(rng.integers(4))       # cold-plate zone along one edge
    depth = float(rng.uniform(0.2, 0.35))
    if edge == 0:
        zone = [0.0, 0.0, Lx, round(depth * Ly, 1)]
    elif edge == 1:
        zone = [round(Lx * (1 - depth), 1), 0.0, Lx, Ly]
    elif edge == 2:
        zone = [0.0, round(Ly * (1 - depth), 1), Lx, Ly]
    else:
        zone = [0.0, 0.0, round(depth * Lx, 1), Ly]
    n_s = int(rng.integers(1, 3))
    zw, zh = zone[2] - zone[0], zone[3] - zone[1]
    sinks = []
    for i in range(n_s):
        sw = float(round(min(zw, rng.uniform(15, 30)), 1))
        sh = float(round(min(zh, rng.uniform(10, 20)), 1))
        sinks.append({"name": "S%d" % (i + 1), "w_mm": sw, "h_mm": sh})
    keepouts = []
    for i in range(int(rng.integers(0, 3))):
        cx, cy = float(rng.uniform(0.1, 0.9) * Lx), float(rng.uniform(0.1, 0.9) * Ly)
        keepouts.append({"name": "H%d" % (i + 1), "rect_mm": [round(cx - 4, 1), round(cy - 4, 1),
                                                              round(cx + 4, 1), round(cy + 4, 1)]})
    spec = {"Lx_mm": Lx, "Ly_mm": Ly, "grid_cols": nc, "grid_rows": nr, "mesh_h_mm": h,
            "t_board_mm": 1.6, "k_board": float(round(rng.uniform(8.0, 30.0), 1)),
            "h_air": float(round(rng.uniform(5.0, 15.0), 1)),
            "T_air_c": float(round(rng.uniform(25.0, 45.0))),
            "h_sink": float(round(rng.uniform(1500.0, 5000.0), -1)),
            "T_cool_c": float(round(rng.uniform(25.0, 40.0))),
            "t_board_limit_c": 130.0, "clearance_mm": 1.0,
            "components": comps, "sinks": sinks, "sink_zone_mm": zone, "keepouts": keepouts}
    env = ThermalEnv()
    pid = "T4_board_%04d" % index
    env.load(static_problem(pid, FAMILY, spec, {"name": "scikit-fem"}, OBJECTIVE, []))
    k0 = spec["k_board"]
    d = {"components": {c["name"]: [0.0, 0.0, 0] for c in comps},
         "sinks": {}, "spreader": {r: None for r in env.regions}, "k": {r: k0 for r in env.regions}}
    # fixed part near the edge opposite the cold plate; pads spread along the zone
    for i, s in enumerate(sinks):
        fx = (i + 1) / (n_s + 1)
        d["sinks"][s["name"]] = [round(zone[0] + fx * zw if zw > zh else zone[0] + zw / 2, 1),
                                 round(zone[1] + zh / 2 if zw > zh else zone[1] + fx * zh, 1)]
        sx = d["sinks"][s["name"]]
        sx[0] = round(min(max(sx[0], zone[0] + s["w_mm"] / 2), zone[2] - s["w_mm"] / 2), 1)
        sx[1] = round(min(max(sx[1], zone[1] + s["h_mm"] / 2), zone[3] - s["h_mm"] / 2), 1)
    if env.check_design(d) and "pads overlap" in (env.check_design(d) or ""):
        return None
    fixed = [c for c in comps if c.get("fixed")]
    for c in fixed:
        far = {0: (0.5 * Lx, 0.85 * Ly), 1: (0.12 * Lx, 0.5 * Ly), 2: (0.5 * Lx, 0.15 * Ly),
               3: (0.88 * Lx, 0.5 * Ly)}[edge]
        d["components"][c["name"]] = [round(far[0], 1), round(far[1], 1), 0]
    if not _random_layout(env, rng, d):
        return None
    # calibrate the power scale: no-hardware start violates the worst limit by
    # v K; check a full 2 mm copper sheet makes it feasible.
    v = float(rng.uniform(8.0, 30.0))
    p_unit = [c["power_w"] for c in comps]

    def tj_at(design, s):
        for c, p in zip(comps, p_unit):
            c["power_w"] = p * s          # env.comps holds these same dicts
        r = env.solve(design)
        return np.array([c.limit - c.value for c in r.constraints])

    def s_for(design, viol):
        m0, m1 = tj_at(design, 0.0), tj_at(design, 1.0)      # margins are affine in s
        slope = m1 - m0
        vals = [(m0[i] + viol) / -slope[i] for i in range(len(m0)) if slope[i] < 0]
        return min(vals) if vals else None

    # Calibrate on a layout-optimised board without hardware: even the best
    # placement the search finds must miss the worst limit by v K, so the
    # objective (added mass) cannot be driven to zero by placement alone.
    s = s_for(d, v)
    if s is None:
        return None
    tj_at(d, s)
    d_opt, _ = env.optimize_layout(d, np.random.default_rng(seed + 2 + attempt), passes=2)
    full = env.uniform_cu(d, 2.0)
    s = s_for(d_opt, v)
    if s is None or tj_at(full, s).min() <= 0:
        return None                     # a full 2 mm Cu sheet cannot carry it: redraw (no v halving)
    for c, p in zip(comps, p_unit):
        c["power_w"] = float(round(p * s, 2))
    # the strengthened no-hardware layout search at the final powers must still miss a limit
    d_chk, wm_chk = env.optimize_layout(d, np.random.default_rng(seed + 3 + attempt), passes=2)
    if wm_chk >= 0.0:
        return None                     # placement alone meets the limits: redraw
    cons = [{"name": "Tj_%s" % c["name"], "op": "<=", "limit": c["t_limit_c"], "units": "C"} for c in comps]
    cons.append({"name": "T_board_max", "op": "<=", "limit": spec["t_board_limit_c"], "units": "C"})
    env.load(static_problem(pid, FAMILY, spec, {"name": "scikit-fem"}, OBJECTIVE, cons))
    # mass budget: 1.1-2 x the lightest uniform sheet (any material) that meets
    # the thermal limits on the start layout
    masses = [env.added_mass_g(e)[0] for e in (env.min_uniform(d, m) for m in SHEETS) if e is not None]
    if not masses:
        return None
    spec["mass_budget_g"] = float("%.3g" % (min(masses) * float(rng.uniform(1.3, 2.5))))
    cons.append({"name": "added_mass", "op": "<=", "limit": spec["mass_budget_g"], "units": "g"})
    env.load(static_problem(pid, FAMILY, spec, {"name": "scikit-fem"}, OBJECTIVE, cons))
    ordinary = env.cheapest_uniform(d)
    if ordinary is None:
        return None
    rng.random()                                   # keeps later draws unchanged
    start = "headroom" if index % 2 else "repair"  # mix allocated by index parity
    design0 = d
    if start == "headroom":
        # an over-built uniform sheet: any material, thicker than its least
        # feasible thickness, within the mass budget, dearer than the ordinary
        c_ord = env.added_cost(ordinary)[0]
        cands = []
        for mat in SHEETS:
            e0 = env.min_uniform(d, mat)
            if e0 is None:
                continue
            t0 = e0["spreader"][env.regions[0]][1]
            for fct in (float(rng.uniform(1.4, 2.0)), 1.25, 1.1):
                t = min(SHEETS[mat][3], round(t0 * fct, 3))
                e = env.uniform(d, mat, t)
                if (t > t0 and env.added_cost(e)[0] > c_ord
                        and env.added_mass_g(e)[0] <= spec["mass_budget_g"] and env.worst(e)[0]):
                    cands.append(e)
                    break
        if cands:
            design0 = cands[int(rng.integers(len(cands)))]
        else:
            start = "repair"
    if start == "repair" and env.worst(design0)[0]:
        return None
    wit = {}
    if witnesses:
        better = env.improve(ordinary, np.random.default_rng(seed + 1))
        c_b, c_o = env.added_cost(better)[0], env.added_cost(ordinary)[0]
        if c_b <= 1e-6:
            return None                    # placement alone solved it: redraw
        if not (env.worst(better)[0] and c_b < c_o):
            return None                    # better must be strictly better (q is a ratio)
        wit = {"ordinary": witness_entry(env, ordinary, "start layout and pads, one uniform sheet over "
                                         "the whole board: the cheapest of Cu / Al / PGS at its least "
                                         "thickness meeting the thermal limits (bisection) within the "
                                         "mass budget"),
               "better": witness_entry(env, better, "pads and parts moved by pattern search on the "
                                       "worst thermal margin (all 84 grid points and the rail-flush "
                                       "positions per part, 6 passes), cheapest uniform sheet re-sized, "
                                       "then region by region removed / thinned / swapped while "
                                       "feasible and cheaper")}
    return make_record(
        env, problem_id=pid, family=FAMILY, split=split,
        group_id="T4/zone%d/n%d" % (edge, n_comp),
        source={"name": "dopt T4 parametric board generator", "url": "repo dopt/families/t4_thermal",
                "licence": "project", "row_id": pid},
        generator={"name": "t4_thermal.make_problem", "version": "v1", "seed": seed,
                   "index": index, "attempt": attempt, "start": start},
        spec=spec, brief_text=env.brief(), design0=design0, objective=OBJECTIVE, constraints=cons,
        validity_envelope={"overlap/keep-out/zone": "refused by apply"}, budget_B=BUDGET_B,
        witnesses=wit, extra={"start": start})
