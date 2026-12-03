"""T3: 3-D pin-jointed truss frames on the existing frame3d2 solver, heavy
(coupled) load class only (frame3d2.py docstring, "load class ... heavy").

The physics, the problem generator and the start designs are frame3d2's own
(legacy/, an unmodified copy). This module only wraps them in the DesignEnv
interface: native verbs (the owner's 2026-10-23 frame3d2 verb surface),
a native analysis printout without the legacy observation's what-if hints,
and the two private witnesses.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ...env import ArgSpec, Edit, Result, VectorSpace, VerbSpec
from ..common import (FamilyEnv, constraint, make_record, measured, num, seed_for, static_problem,
                      witness_entry)
from .legacy.domains import frame3d2 as F
from .legacy.domains.frame3d import A_COEF, I_COEF, R_MAX, R_MIN, WALL_RATIO

FAMILY = "T3"
MAT = tuple(F.MAT_NAMES)                      # Al6061T6, S355, Ti6Al4V
MAT_SHORT = ("Al", "St", "Ti")
FOS_MIN = 1.5
BUDGET_B = 40
SOLVER_VERSION = "frame3d2@3dfec08"
_CORNER = F._OBS_CORNER
_f = num


class FrameEnv(FamilyEnv):
    family = FAMILY

    # ------------------------------------------------------------------ load
    def load(self, problem: dict) -> None:
        super().load(problem)
        self.spec = copy.deepcopy(problem["spec"])
        self.dom = F.Frame3D2Domain()
        self.st0 = self.dom.load(self.spec)
        self.geo = self.st0["_geo"]
        self.M = int(self.geo["members"].shape[0])
        self.joints = [int(n) for n in self.geo["joints"]]
        self.jindex = {self.M + j: j for j in range(len(self.joints))}
        self.lim = self.dom._limits(self.st0)
        self.topo = self.dom._topo(self.st0)
        self.solver = {"name": "frame3d2", "version": SOLVER_VERSION,
                       "settings": {"analysis": "linear static direct stiffness, pin-jointed",
                                    "load": "nominal (deterministic variant)"}}

    # ---------------------------------------------------------------- design
    def design_from_state(self, st) -> dict:
        return {
            "r": [round(float(v), 5) for v in st["r"]],
            "installed": [int(a > 0.5) for a in st["act"]],
            "mat": [MAT[int(q)] for q in st["mat"]],
            "offset": [[round(float(v), 4) for v in st["off"][nd]] for nd in self.joints],
        }

    def state_from_design(self, d: dict):
        st = self.dom.clone(self.st0)
        st["r"] = np.asarray(d["r"], dtype=float).copy()
        st["act"] = np.asarray(d["installed"], dtype=float).copy()
        st["mat"] = np.asarray([MAT.index(m) for m in d["mat"]], dtype=np.int64)
        off = np.zeros((self.geo["n_node"], 3))
        for j, nd in enumerate(self.joints):
            off[nd] = d["offset"][j]
        st["off"] = off
        st["_sh"] = {}
        return st

    def design0(self) -> dict:
        return self.design_from_state(self.st0)

    # --------------------------------------------------------------- grammar
    def grammar(self) -> List[VerbSpec]:
        m_arg = ArgSpec("member", "int", lo=0, hi=self.M - 1,
                        doc="member number (the number after m in the printouts)")
        j_lo, j_hi = self.M, self.M + len(self.joints) - 1
        b = float(self.geo["off_bound"])
        return [
            VerbSpec("SET_RADIUS", (m_arg, ArgSpec("radius", "float", "m", R_MIN, R_MAX)),
                     "set a member's outer tube radius (wall 0.2 r)"),
            VerbSpec("SET_MATERIAL", (m_arg, ArgSpec("material", "enum", choices=MAT)),
                     "set a member's material; its radius is kept"),
            VerbSpec("INSTALL_MEMBER", (m_arg,),
                     "install an optional or removed member with its current radius and material"),
            VerbSpec("REMOVE_MEMBER", (m_arg,),
                     "remove an installed member (no stiffness, no mass)"),
            VerbSpec("MOVE_JOINT", (ArgSpec("joint", "int", lo=j_lo, hi=j_hi,
                                            doc="joint number (the number after J in the printouts)"),
                                    ArgSpec("axis", "enum", choices=("x", "y", "z")),
                                    ArgSpec("offset", "float", "m", -b, b,
                                            doc="new total offset from the joint's initial position")),
                     "move a free joint along one axis; the members at it follow"),
        ]

    def apply_edit(self, d: dict, e: Edit) -> Tuple[Optional[dict], Optional[str]]:
        v, a = e.verb, e.args
        if v == "SET_RADIUS":
            d["r"][a[0]] = float(a[1])
        elif v == "SET_MATERIAL":
            d["mat"][a[0]] = a[1]
        elif v == "INSTALL_MEMBER":
            d["installed"][a[0]] = 1          # already installed: a no-op (same key)
        elif v == "REMOVE_MEMBER":
            d["installed"][a[0]] = 0          # not installed: a no-op (same key)
        elif v == "MOVE_JOINT":
            j = self.jindex[a[0]]
            ax = "xyz".index(a[1])
            if self.geo["locked"][self.joints[j], ax]:
                return None, ("J%d %s is locked: a loaded joint keeps its position along the "
                              "structure's axis" % (a[0], a[1]))
            d["offset"][j][ax] = float(a[2])
        else:
            return None, "unknown verb %s" % v
        return d, None

    def check_design(self, d: dict) -> Optional[str]:
        if not any(d["installed"]):
            return "no member installed"
        return None

    # ----------------------------------------------------------------- solve
    def _solve(self, d: dict) -> Result:
        geo = self.geo
        st = self.state_from_design(d)
        metrics = self.dom.evaluate(st)
        sol = self.dom._sol(st)
        act = st["act"] > 0.5
        native: Dict[str, Any] = {"n_installed": int(act.sum()), "n_free_nodes": len(self.joints),
                                  "n_free_dof": int(geo["n_free"]), "mass_kg": float(metrics["mass"])}
        mass = float(metrics["mass"])
        if sol["mech"]:
            native["mechanism"] = True
            native["unrestrained_nodes"] = F._mech_nodes(geo, sol)
            return self.failure_result("mechanism: stiffness matrix singular", mass, native)
        _, u, N = F._response(geo, sol, 1.0, 0.0)
        fy, fb, comp = F._member_fos(sol, N)
        rows = []
        for k_, m in enumerate(sol["act_idx"]):
            a, b, kind, place, where = self.topo[int(m)]
            rows.append([int(m), a, b, kind, place, where, MAT_SHORT[int(st["mat"][m])],
                         float(st["r"][m]), float(sol["L"][k_]), float(N[k_] / 1e3),
                         float(N[k_] / sol["A"][k_] / 1e6), float(fy[k_]),
                         float(fb[k_]) if comp[k_] else None])
        dn = np.sqrt((u * u).sum(axis=1))
        nodes = [[nd, self.M + j, *[float(v * 1e3) for v in u[nd]], float(dn[nd] * 1e3)]
                 for j, nd in enumerate(self.joints)]
        dnode = int(np.argmax(dn))
        native.update({"mechanism": False, "members": rows, "nodes": nodes,
                       "max_defl_node": dnode, "max_defl_mm": float(dn[dnode] * 1e3)})
        defl = float(metrics["max_deflection_m"])
        cons = [constraint("FOS_buckling_min", ">=", float(metrics["fos_buckling"]), FOS_MIN),
                constraint("FOS_yielding_min", ">=", float(metrics["fos_yielding"]), FOS_MIN),
                constraint("max_deflection", "<=", defl * 1e3, self.lim["defl"] * 1e3, "mm")]
        if defl > 0.1 * float(geo["span"]):
            return Result(mass, cons, False, {"native": native},
                          "deflection beyond the validity envelope (0.1 x span)", 0.0)
        return Result(mass, cons, all(c.satisfied for c in cons), {"native": native}, None, 0.0)

    # ---------------------------------------------------------------- render
    def render(self, res: Result) -> str:
        n = res.diagnostics.get("native") or {}
        out = ["FRAME3D2 LINEAR STATIC ANALYSIS (pin-jointed space truss, 3 DOF per node)"]
        if not n:
            out.append("NO RESULT: %s" % (res.failure or "solver failure"))
            return "\n".join(out)
        out.append("Installed members %d, free nodes %d, free DOF %d"
                   % (n["n_installed"], n["n_free_nodes"], n["n_free_dof"]))
        if n.get("mechanism"):
            out.append("STIFFNESS MATRIX SINGULAR: the installed members form a mechanism.")
            if n.get("unrestrained_nodes"):
                out.append("Nodes moved by the zero-stiffness mode(s): %s"
                           % ", ".join("n%d" % v for v in n["unrestrained_nodes"]))
            out.append("Mass %s kg. No member forces or displacements." % _f(n["mass_kg"], 6))
            out.append("FEASIBLE: no (invalid design)")
            return "\n".join(out)
        out.append("MEMBER RESULTS (N > 0 tension; FOS_buckling for members in compression)")
        out.append("id    nodes   kind   place  mat  r[m]     L[m]    N[kN]     stress[MPa]  FOS_yield  FOS_buckl")
        for (m, a, b, kind, place, where, mt, r, L, Nk, sg, fy, fb) in n["members"]:
            out.append("m%-4d %-7s %-6s %-6s %-4s %-8s %-7s %-9s %-12s %-10s %s" % (
                m, "%d-%d" % (a, b), kind, place, mt, "%.6g" % r, "%.4f" % L, _f(Nk, 4),
                _f(sg, 4), _f(fy, 4), _f(fb, 4) if fb is not None else "-"))
        out.append("NODAL DISPLACEMENTS (free nodes, mm)")
        out.append("node  joint  ux        uy        uz        |u|")
        for nd, jid, ux, uy, uz, um in n["nodes"]:
            out.append("n%-4d J%-5d %-9s %-9s %-9s %s" % (nd, jid, _f(ux), _f(uy), _f(uz), _f(um)))
        out.append("SUMMARY")
        out.append("mass %s kg; largest deflection %s mm at node n%d"
                   % (_f(n["mass_kg"], 6), _f(n["max_defl_mm"]), n["max_defl_node"]))
        for c in res.constraints:
            out.append("%-18s %s %s : %s %s (margin %+.4f)" % (
                c.name, c.op, _f(c.limit), _f(c.value), "ok" if c.satisfied else "VIOLATED", c.margin))
        if res.failure:
            out.append("INVALID: %s" % res.failure)
        out.append("FEASIBLE: %s" % ("yes" if res.feasible else "no"))
        return "\n".join(out)

    def describe(self, d: dict) -> str:
        out = ["DESIGN (installed members: id nodes material r[m])"]
        inst = [m for m in range(self.M) if d["installed"][m]]
        out.append("; ".join("m%d %d-%d %s %.6g" % (m, self.topo[m][0], self.topo[m][1],
                                                     MAT_SHORT[MAT.index(d["mat"][m])], d["r"][m])
                             for m in inst))
        off = [m for m in range(self.M) if not d["installed"][m]]
        out.append("not installed (material r[m]): " + ("; ".join(
            "m%d %s %.6g" % (m, MAT_SHORT[MAT.index(d["mat"][m])], d["r"][m]) for m in off) or "none"))
        moved = [(j, o) for j, o in enumerate(d["offset"]) if any(abs(v) > 0 for v in o)]
        out.append("joint offsets dx, dy, dz (m): " + ("; ".join(
            "J%d (%s)" % (self.M + j, ", ".join("%.6g" % v for v in o)) for j, o in moved) or "none"))
        return "\n".join(out)

    # ------------------------------------------------------- comparator helpers
    def legal_edits(self, d: dict, rng=None) -> List[Edit]:
        out = []
        for m in range(self.M):
            if d["installed"][m]:
                for f in (0.8, 0.9, 1.1, 1.25):
                    r = float("%.4g" % (d["r"][m] * f))
                    if R_MIN <= r <= R_MAX and r != d["r"][m]:
                        out.append(Edit("SET_RADIUS", (m, r)))
                for q in MAT:
                    if q != d["mat"][m]:
                        out.append(Edit("SET_MATERIAL", (m, q)))
                out.append(Edit("REMOVE_MEMBER", (m,)))
            else:
                out.append(Edit("INSTALL_MEMBER", (m,)))
        step, b = float(self.geo["off_step"]), float(self.geo["off_bound"])
        for j, nd in enumerate(self.joints):
            for ax in range(3):
                if self.geo["locked"][nd, ax]:
                    continue
                for sgn in (-1.0, 1.0):
                    v = round(d["offset"][j][ax] + sgn * step, 4)
                    if -b <= v <= b:
                        out.append(Edit("MOVE_JOINT", (self.M + j, "xyz"[ax], v)))
        return out

    def _free_axes(self) -> List[Tuple[int, int]]:
        return [(j, ax) for j, nd in enumerate(self.joints) for ax in range(3)
                if not self.geo["locked"][nd, ax]]

    def vector_space(self, d: dict) -> VectorSpace:
        names, lo, hi, kinds, log = [], [], [], [], []
        for m in range(self.M):
            names.append("r%d" % m); lo.append(R_MIN); hi.append(R_MAX); kinds.append("cont"); log.append(True)
        for m in range(self.M):
            names.append("mat%d" % m); lo.append(0.0); hi.append(len(MAT) - 1e-6); kinds.append("cat"); log.append(False)
        for m in range(self.M):
            names.append("installed%d" % m); lo.append(0.0); hi.append(1.0); kinds.append("bool"); log.append(False)
        b = float(self.geo["off_bound"])
        for j, ax in self._free_axes():
            names.append("J%d_d%s" % (self.M + j, "xyz"[ax])); lo.append(-b); hi.append(b)
            kinds.append("cont"); log.append(False)
        return VectorSpace(names, lo, hi, kinds, log)

    def to_vector(self, d: dict) -> List[float]:
        x = list(d["r"]) + [MAT.index(q) + 0.5 for q in d["mat"]] + [float(a) for a in d["installed"]]
        x += [d["offset"][j][ax] for j, ax in self._free_axes()]
        return x

    def from_vector(self, x: Sequence[float], template: dict) -> dict:
        d = copy.deepcopy(template)
        M = self.M
        d["r"] = [float(min(R_MAX, max(R_MIN, v))) for v in x[:M]]
        d["mat"] = [MAT[min(len(MAT) - 1, max(0, int(math.floor(v))))] for v in x[M:2 * M]]
        d["installed"] = [int(v >= 0.5) for v in x[2 * M:3 * M]]
        b = float(self.geo["off_bound"])
        for (j, ax), v in zip(self._free_axes(), x[3 * M:]):
            d["offset"][j][ax] = float(min(b, max(-b, v)))
        return d

    # ---------------------------------------------------------------- brief
    def brief(self) -> str:
        sp, geo = self.spec, self.geo
        fam = geo["family"]
        nodes = geo["nodes0"]
        fixed = set(geo["fixed"])
        k = geo["k"]
        corner = _CORNER.get(fam, _CORNER["tower"])
        what = {"tower": "lattice tower, square sections stacked along +z",
                "cantilever": "cantilever truss, square sections (y-z plane) along +x, root pinned",
                "bridge": "bridge girder, triangular sections along +x (two deck nodes, one apex), both ends pinned"}[fam]
        out = ["DESIGN BRIEF: 3-D pin-jointed space truss (%s), %d bays, %d nodes." % (what, geo["n_bay"], geo["n_node"]),
               "Node numbering: node = %d*s + c (section s, corner c: %s)." % (
                   k, ", ".join("c%d %s" % (c, corner[c]) for c in range(k))),
               "NODES (initial coordinates x, y, z in m):"]
        for nd in range(geo["n_node"]):
            out.append("n%d (%s)%s" % (nd, ", ".join("%.4f" % v for v in nodes[nd]),
                                        " support, pinned" if nd in fixed else ""))
        P = geo["P"]
        out.append("LOADS (nodal forces Fx, Fy, Fz in kN; they move with their node):")
        for nd in range(geo["n_node"]):
            if np.any(P[nd] != 0):
                out.append("n%d (%s)" % (nd, ", ".join(_f(v / 1e3) for v in P[nd])))
        out.append("MEMBERS (ground structure; ids fixed): id nodes kind place | base or optional")
        nb = int(geo["n_base"])
        for m in range(self.M):
            a, b, kind, place, where = self.topo[m]
            out.append("m%d %d-%d %s %s%s | %s" % (
                m, a, b, kind, place, (" " + where) if where else "",
                "base" if m < nb else "optional"))
        b = float(geo["off_bound"])
        locked = []
        for j, nd in enumerate(self.joints):
            for a in range(3):
                if geo["locked"][nd, a]:
                    locked.append("J%d %s" % (self.M + j, "xyz"[a]))
        out.append("FREE JOINTS: J%d..J%d = nodes %s in order; each may move up to +-%.4f m per axis "
                   "from its initial position.%s" % (
                       self.M, self.M + len(self.joints) - 1,
                       ", ".join("n%d" % nd for nd in self.joints), b,
                       (" Locked (load position along the structure's axis): %s." % ", ".join(locked))
                       if locked else ""))
        out.append("MATERIALS: " + "; ".join(
            "%s E %g GPa, yield %g MPa, density %g kg/m3" % (MAT[q], F.E_TAB[q] / 1e9,
                                                              F.SY_TAB[q] / 1e6, F.RHO_TAB[q])
            for q in range(3)))
        out.append("SECTION: circular tube, wall t = %g r: A = %.4f r^2, I = %.4f r^4; outer radius "
                   "r from %g to %g m (largest tube made)." % (WALL_RATIO, A_COEF, I_COEF, R_MIN, R_MAX))
        out.append("REQUIREMENTS: every installed member FOS_yielding = yield / (|N|/A) >= 1.5; in "
                   "compression also FOS_buckling = pi^2 E I / (L^2 |N|) >= 1.5 (pin-ended Euler); "
                   "largest nodal deflection <= %.6g mm." % (self.lim["defl"] * 1e3))
        out.append("INVALID: a mechanism (singular stiffness) or a deflection above %.4g m."
                   % (0.1 * geo["span"]))
        out.append("OBJECTIVE: minimise total mass of the installed members (density x A x L).")
        out.append("Analysis: linear elastic, small displacements, axial members only, nominal loads.")
        return "\n".join(out)

    # ------------------------------------------------------------ witnesses
    def _ok(self, st):
        st["_sh"] = {}
        m = self.dom.evaluate(st)
        ok = (m["mechanism"] < 0.5 and m["fos_buckling"] >= FOS_MIN and m["fos_yielding"] >= FOS_MIN
              and m["max_deflection_m"] <= self.lim["defl"] and
              m["max_deflection_m"] <= 0.1 * self.geo["span"])
        return ok, float(m["mass"])

    def reference_design(self) -> dict:
        """Ordinary witness: frame3d2's own reference construction (the lighter
        feasible of aluminium FSD and FSD with per-member material selection,
        base topology, uniformly scaled to the deflection limit); repaired by
        the rule below if neither is feasible."""
        geo, dom = self.geo, self.dom
        nb = geo["n_base"]
        limit = self.lim["defl"]
        best = None
        for select in (False, True):
            r, mats = dom._fsd(geo, np.zeros(nb, dtype=np.int64), select=select)
            d = dom._defl(geo, dom._base_solve(geo, r, mats))
            s = math.sqrt(d / limit) * 1.0005 if d > limit > 0 else 1.0
            r2 = np.clip(r * s, R_MIN, R_MAX)
            st = dom.clone(self.st0)
            st["r"] = st["r"].copy()
            st["r"][:nb] = [F._round_r(v) for v in r2]
            st["act"] = np.zeros(self.M)
            st["act"][:nb] = 1.0
            st["mat"] = np.zeros(self.M, dtype=np.int64)
            st["mat"][:nb] = mats
            st["off"] = np.zeros_like(self.st0["off"])
            ok, mass = self._ok(st)
            key = (0 if ok else 1, mass)
            if best is None or key < best[0]:
                best = (key, st)
        st = best[1]
        if best[0][0] != 0:
            st = self._repair(st)
        return self.design_from_state(st)

    def _repair(self, st, iters: int = 300):
        for _ in range(iters):
            ok, _ = self._ok(st)
            if ok:
                return st
            nom = self.dom._nominal(st)
            if nom["mech"]:
                st["act"][: self.geo["n_base"]] = 1.0
                continue
            gov = np.where(nom["tiny"] | (st["act"] < 0.5), np.inf,
                           np.nan_to_num(nom["gov"], nan=np.inf))
            fail = np.flatnonzero(gov < FOS_MIN)
            for m in fail:
                if st["r"][m] < R_MAX - 1e-9:
                    st["r"][m] = F._round_r(min(R_MAX, st["r"][m] * 1.1))
                else:
                    buck = bool(nom["comp"][m]) and nom["fos_b"][m] <= nom["fos_y"][m]
                    q = int(st["mat"][m])
                    st["mat"][m] = 1 if (buck and q != 1) else (2 if q != 2 else 1)
            if fail.size == 0:
                a = st["act"] > 0.5
                st["r"][a] = [F._round_r(v * 1.05) for v in st["r"][a]]
        return st

    def improve(self, d: dict, passes: int = 9) -> dict:      # 3x the v1-v3 3 passes
        """Better witness: from a feasible design, member-by-member minimum
        feasible radius for each of the three materials (bisection, others
        fixed), member removal and joint steps, each kept only when the design
        stays feasible and gets lighter. Repeated until no gain."""
        st = self.state_from_design(d)
        ok, mass = self._ok(st)
        if not ok:
            st = self._repair(st)
            ok, mass = self._ok(st)
            if not ok:
                return self.design_from_state(st)
        geo = self.geo
        step = float(geo["off_step"])
        bound = float(geo["off_bound"])
        for _ in range(passes):
            gained = False
            act = [int(m) for m in np.flatnonzero(st["act"] > 0.5)]
            for m in act:
                if st["act"][m] < 0.5:
                    continue
                r0, q0 = float(st["r"][m]), int(st["mat"][m])
                best = (mass, r0, q0)
                for q in range(3):
                    st["mat"][m] = q
                    st["r"][m] = R_MAX
                    if not self._ok(st)[0]:
                        continue
                    lo, hi = R_MIN, R_MAX
                    st["r"][m] = lo
                    if self._ok(st)[0]:
                        hi = lo
                    else:
                        for _b in range(14):
                            mid = 0.5 * (lo + hi)
                            st["r"][m] = mid
                            if self._ok(st)[0]:
                                hi = mid
                            else:
                                lo = mid
                    rr = F._round_r(hi + 1e-5 if hi > R_MIN else hi)
                    st["r"][m] = rr
                    okq, mq = self._ok(st)
                    if okq and mq < best[0] - 1e-9:
                        best = (mq, rr, q)
                st["r"][m], st["mat"][m] = best[1], best[2]
                if best[0] < mass - 1e-9:
                    gained = True
                mass = best[0]
            for m in [int(v) for v in np.flatnonzero(st["act"] > 0.5)]:
                st["act"][m] = 0.0
                okr, mr = self._ok(st)
                if okr and mr < mass - 1e-9:
                    mass, gained = mr, True
                else:
                    st["act"][m] = 1.0
            for j, nd in enumerate(self.joints):
                for a in range(3):
                    if geo["locked"][nd, a]:
                        continue
                    for sgn in (1.0, -1.0):
                        old = float(st["off"][nd, a])
                        new = round(max(-bound, min(bound, old + sgn * step)), 4)
                        if new == old:
                            continue
                        st["off"][nd, a] = new
                        okj, mj = self._ok(st)
                        if okj and mj < mass - 1e-9:
                            mass, gained = mj, True
                            break
                        st["off"][nd, a] = old
            self._ok(st)
            if not gained:
                break
        return self.design_from_state(st)


# ---------------------------------------------------------------------------
# generator
# ---------------------------------------------------------------------------

OBJECTIVE = {"name": "mass", "units": "kg", "direction": "min"}


def make_problem(index: int, split: str = "train", base_seed: int = 20261202,
                 witnesses: bool = True, _redraw: int = 0) -> dict:
    """frame3d2.make_problem with a seeded rng, redrawn until the heavy load
    class comes out (the coupled regime, frame3d2.py lines 91-135)."""
    dom = F.Frame3D2Domain()
    seed0 = seed_for(FAMILY, index, base_seed)
    attempt = 0
    while True:
        seed = seed0 + attempt
        spec = dom.make_problem(index, np.random.default_rng(seed))
        if spec["load_class"] == "heavy":
            break
        attempt += 1
    pid = "T3_%s_%04d" % (spec["family"], index)
    env = FrameEnv()
    cons = [{"name": "FOS_buckling_min", "op": ">=", "limit": FOS_MIN, "units": ""},
            {"name": "FOS_yielding_min", "op": ">=", "limit": FOS_MIN, "units": ""},
            {"name": "max_deflection", "op": "<=",
             "limit": float(spec["goals"]["maximum_max_deflection_m"]) * 1e3, "units": "mm"}]
    solver = {"name": "frame3d2", "version": SOLVER_VERSION}
    env.load(static_problem(pid, FAMILY, spec, solver, OBJECTIVE, cons))
    d0 = env.design0()
    # start: frame3d2's damaged start (repair), or that start field-repaired by
    # the crude rule (failing members x1.1 / stronger material, then all
    # installed tubes x1.1): feasible and over-built (headroom)
    start = "repair" if np.random.default_rng(seed + 99).random() < 0.5 else "headroom"
    if start == "headroom":
        st = env._repair(env.state_from_design(d0))
        a = st["act"] > 0.5
        st["r"][a] = [F._round_r(v * 1.1) for v in st["r"][a]]
        if env._ok(st)[0]:
            d0 = env.design_from_state(st)
        else:
            start = "repair"
    wit = {}
    if witnesses:
        ordinary = env.reference_design()
        better = env.improve(ordinary)
        ro, rb = env.solve(ordinary), env.solve(better)
        if not (ro.feasible and rb.feasible and rb.objective < ro.objective):
            # better must be strictly better (q is a ratio): redraw with the next seed
            if _redraw >= 5:
                raise RuntimeError("T3 generator: no strictly better witness for index %d" % index)
            return make_problem(index, split, base_seed + 1000003, witnesses, _redraw + 1)
        wit = {"ordinary": witness_entry(env, ordinary, "frame3d2 reference: lighter feasible "
                                         "of Al FSD / material-selected FSD, scaled to the "
                                         "deflection limit (repaired if neither feasible)"),
               "better": witness_entry(env, better, "ordinary + member-wise min-radius x material "
                                       "bisection, removals and joint steps while feasible "
                                       "(up to 9 passes)")}
    span = float(env.geo["span"])
    return make_record(
        env, problem_id=pid, family=FAMILY, split=split,
        group_id="T3/%s/nbay%d" % (spec["family"], spec["n_bay"]),
        source={"name": "frame3d2 generator", "url": "repo dataxp/domains/frame3d2.py",
                "licence": "project", "row_id": spec["problem_id"]},
        generator={"name": "frame3d2.make_problem(heavy class)", "version": SOLVER_VERSION,
                   "seed": seed, "index": index, "redraws_for_heavy": attempt},
        spec=spec, brief_text=env.brief(), design0=d0, objective=OBJECTIVE,
        constraints=cons,
        validity_envelope={"mechanism": "invalid", "max_deflection_mm": 0.1 * span * 1e3},
        budget_B=BUDGET_B, witnesses=wit,
        extra={"scenario": spec["scenario"], "load_class": spec["load_class"], "start": start})
