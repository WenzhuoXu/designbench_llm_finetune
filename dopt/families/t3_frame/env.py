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
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ...env import ArgSpec, DesignEnv, Result, VerbSpec, constraint
from ..common import make_record, seed_for, static_problem, witness_entry
from .legacy.domains import frame3d2 as F
from .legacy.domains.frame3d import A_COEF, I_COEF, R_MAX, R_MIN, WALL_RATIO

FAMILY = "T3_frame"
MAT = tuple(F.MAT_NAMES)                      # Al6061T6, S355, Ti6Al4V
MAT_SHORT = ("Al", "St", "Ti")
_ALIAS = {"al": 0, "al6061t6": 0, "6061t6": 0, "aluminium": 0, "aluminum": 0,
          "st": 1, "s355": 1, "steel": 1,
          "ti": 2, "ti6al4v": 2, "titanium": 2}
FOS_MIN = 1.5
BUDGET_B = 40
SOLVER_VERSION = "frame3d2@3dfec08"
_CORNER = F._OBS_CORNER


def _mat_index(v: Any) -> int:
    s = str(v).strip().lower().replace("-", "").replace("_", "").replace(" ", "")
    if s not in _ALIAS:
        raise ValueError("unknown material %r (Al6061T6, S355, Ti6Al4V)" % v)
    return _ALIAS[s]


def _f(v: float, sig: int = 4) -> str:
    if v is None:
        return "-"
    v = float(v)
    if not math.isfinite(v):
        return "inf"
    if v == 0:
        return "0"
    return ("%." + str(sig) + "g") % v


class FrameEnv(DesignEnv):
    family = FAMILY
    solver_name = "frame3d2"

    # ------------------------------------------------------------------ load
    def _load(self, problem: dict) -> None:
        self.spec = copy.deepcopy(problem["spec"])
        self.dom = F.Frame3D2Domain()
        self.st0 = self.dom.load(self.spec)
        self.geo = self.st0["_geo"]
        self.M = int(self.geo["members"].shape[0])
        self.joints = [int(n) for n in self.geo["joints"]]
        self.jindex = {self.M + j: j for j in range(len(self.joints))}
        self.lim = self.dom._limits(self.st0)
        self.topo = self.dom._topo(self.st0)

    def solver_info(self) -> Dict[str, Any]:
        return {"name": "frame3d2", "version": SOLVER_VERSION,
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
        m_arg = ArgSpec("member", "name", doc="member id m0..m%d" % (self.M - 1))
        j_lo, j_hi = self.M, self.M + len(self.joints) - 1
        b = float(self.geo["off_bound"])
        return [
            VerbSpec("SET_RADIUS", [m_arg, ArgSpec("radius", "float", "m", R_MIN, R_MAX)],
                     "resize a member's tube (outer radius; wall 0.2 r)"),
            VerbSpec("SET_MATERIAL", [m_arg, ArgSpec("material", "enum",
                                                     choices=list(MAT))],
                     "set a member's material; its radius is kept"),
            VerbSpec("INSTALL_MEMBER", [m_arg],
                     "install an optional or removed member with its listed radius and material"),
            VerbSpec("REMOVE_MEMBER", [m_arg],
                     "remove an installed member (no stiffness, no mass)"),
            VerbSpec("MOVE_JOINT", [ArgSpec("joint", "name", doc="joint id J%d..J%d" % (j_lo, j_hi)),
                                    ArgSpec("axis", "enum", choices=["x", "y", "z"]),
                                    ArgSpec("offset", "float", "m", -b, b,
                                            "new total offset from the initial position")],
                     "move a free joint along one axis; members at it follow"),
        ]

    def _member(self, v: Any) -> int:
        s = str(v).strip().lower()
        if s.startswith("m"):
            s = s[1:]
        m = int(float(s))
        if not (0 <= m < self.M):
            raise ValueError("no member %r (m0..m%d)" % (v, self.M - 1))
        return m

    def _joint(self, v: Any) -> int:
        s = str(v).strip().lower()
        if s.startswith("j"):
            s = s[1:]
        jid = int(float(s))
        if jid not in self.jindex:
            raise ValueError("no free joint %r (J%d..J%d)" % (v, self.M, self.M + len(self.joints) - 1))
        return self.jindex[jid]

    def _apply_one(self, d: dict, verb: str, args: Sequence[Any]) -> Optional[str]:
        if verb == "SET_RADIUS":
            m = self._member(args[0])
            r = float(args[1])
            if not (R_MIN - 1e-12 <= r <= R_MAX + 1e-12):
                return "SET_RADIUS(m%d): radius %g m outside %g..%g m" % (m, r, R_MIN, R_MAX)
            d["r"][m] = round(min(R_MAX, max(R_MIN, r)), 5)
        elif verb == "SET_MATERIAL":
            m = self._member(args[0])
            d["mat"][m] = MAT[_mat_index(args[1])]
        elif verb == "INSTALL_MEMBER":
            m = self._member(args[0])
            if d["installed"][m]:
                return "INSTALL_MEMBER(m%d): already installed" % m
            d["installed"][m] = 1
        elif verb == "REMOVE_MEMBER":
            m = self._member(args[0])
            if not d["installed"][m]:
                return "REMOVE_MEMBER(m%d): not installed" % m
            d["installed"][m] = 0
        elif verb == "MOVE_JOINT":
            j = self._joint(args[0])
            ax = str(args[1]).strip().lower()
            if ax not in ("x", "y", "z"):
                return "MOVE_JOINT: axis must be x, y or z"
            a = "xyz".index(ax)
            nd = self.joints[j]
            if self.geo["locked"][nd, a]:
                return ("MOVE_JOINT(J%d, %s): locked (a loaded joint keeps its position "
                        "along the structure's axis)" % (self.M + j, ax))
            off = float(args[2])
            b = float(self.geo["off_bound"])
            if abs(off) > b + 1e-12:
                return "MOVE_JOINT(J%d, %s): offset %g m outside +-%g m" % (self.M + j, ax, off, b)
            d["offset"][j][a] = round(off, 4)
        else:
            return "unknown verb %s" % verb
        return None

    def _check(self, d: dict) -> Optional[str]:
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
        obj = {"name": "mass", "units": "kg", "direction": "min", "value": float(metrics["mass"])}
        span = float(geo["span"])
        if sol["mech"]:
            native["mechanism"] = True
            native["unrestrained_nodes"] = F._mech_nodes(geo, sol)
            cons = [constraint("FOS_buckling_min", ">=", FOS_MIN, None),
                    constraint("FOS_yielding_min", ">=", FOS_MIN, None),
                    constraint("max_deflection", "<=", self.lim["defl"] * 1e3, None, "mm")]
            return Result(family=FAMILY, objective=obj, constraints=cons, feasible=False,
                          valid=False, failure="mechanism: stiffness matrix singular",
                          native=native, diagnostics={"mechanism": 1})
        _, u, N = F._response(geo, sol, 1.0, 0.0)
        fy, fb, comp = F._member_fos(sol, N)
        act_idx = sol["act_idx"]
        rows = []
        for k_, m in enumerate(act_idx):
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
        fbm = float(metrics["fos_buckling"])
        fym = float(metrics["fos_yielding"])
        defl = float(metrics["max_deflection_m"])
        cons = [constraint("FOS_buckling_min", ">=", FOS_MIN, fbm),
                constraint("FOS_yielding_min", ">=", FOS_MIN, fym),
                constraint("max_deflection", "<=", self.lim["defl"] * 1e3, defl * 1e3, "mm")]
        valid = defl <= 0.1 * span
        feas = valid and all(c["ok"] for c in cons)
        return Result(family=FAMILY, objective=obj, constraints=cons, feasible=feas, valid=valid,
                      failure=None if valid else "deflection beyond the validity envelope (0.1 x span)",
                      native=native,
                      diagnostics={"fos_shortfall": float(metrics["fos_shortfall"]),
                                   "n_members_failing": int(sum(
                                       1 for r in rows if min(r[11], r[12] if r[12] is not None else 1e9) < FOS_MIN))})

    # ---------------------------------------------------------------- render
    def render(self, res: Result) -> str:
        n = res.native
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
                m, "%d-%d" % (a, b), kind, place, mt, "%.5f" % r, "%.4f" % L, _f(Nk, 4),
                _f(sg, 4), _f(fy, 4), _f(fb, 4) if fb is not None else "-"))
        out.append("NODAL DISPLACEMENTS (free nodes, mm)")
        out.append("node  joint  ux        uy        uz        |u|")
        for nd, jid, ux, uy, uz, um in n["nodes"]:
            out.append("n%-4d J%-5d %-9s %-9s %-9s %s" % (nd, jid, _f(ux), _f(uy), _f(uz), _f(um)))
        out.append("SUMMARY")
        out.append("mass %s kg; largest deflection %s mm at node n%d"
                   % (_f(n["mass_kg"], 6), _f(n["max_defl_mm"]), n["max_defl_node"]))
        for c in res.constraints:
            out.append("%-18s %s %s : %s %s (margin %s)" % (
                c["name"], c["op"], _f(c["limit"]), _f(c["value"]),
                "ok" if c["ok"] else "VIOLATED", _f(c["margin"])))
        out.append("FEASIBLE: %s" % ("yes" if res.feasible else "no"))
        return "\n".join(out)

    def render_design(self, d: dict) -> str:
        out = ["DESIGN (installed members: id nodes mat r[m]; optional members not installed listed after)"]
        inst = [m for m in range(self.M) if d["installed"][m]]
        out.append("; ".join("m%d %d-%d %s %.5f" % (m, self.topo[m][0], self.topo[m][1],
                                                     MAT_SHORT[MAT.index(d["mat"][m])], d["r"][m])
                             for m in inst))
        off = [m for m in range(self.M) if not d["installed"][m]]
        if off:
            out.append("not installed: " + ", ".join("m%d" % m for m in off))
        moved = [(j, o) for j, o in enumerate(d["offset"]) if any(abs(v) > 0 for v in o)]
        out.append("joint offsets (m): " + ("; ".join(
            "J%d (%s)" % (self.M + j, ", ".join(_f(v) for v in o)) for j, o in moved) or "none"))
        return "\n".join(out)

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
        out.append("MEMBERS (ground structure; ids fixed): id nodes kind place | state, material, r m")
        for m in range(self.M):
            a, b, kind, place, where = self.topo[m]
            inst = self.st0["act"][m] > 0.5
            out.append("m%d %d-%d %s %s%s | %s, %s, %.5f" % (
                m, a, b, kind, place, (" " + where) if where else "",
                "installed" if inst else "optional (not installed)",
                MAT[int(self.st0["mat"][m])], float(self.st0["r"][m])))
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
                   "largest nodal deflection <= %.4g mm." % (self.lim["defl"] * 1e3))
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

    def improve(self, d: dict, passes: int = 3) -> dict:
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
                 witnesses: bool = True) -> dict:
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
        wit = {"ordinary": witness_entry(env, ordinary, "frame3d2 reference: lighter feasible "
                                         "of Al FSD / material-selected FSD, scaled to the "
                                         "deflection limit (repaired if neither feasible)"),
               "better": witness_entry(env, better, "ordinary + member-wise min-radius x material "
                                       "bisection, removals and joint steps while feasible")}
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
