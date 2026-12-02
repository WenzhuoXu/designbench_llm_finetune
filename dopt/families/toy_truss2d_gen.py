"""Problem generator for the toy truss family (spec_v1 §2 problem records).

Per problem (seeded, independent of the checkout location):
  geometry   Pratt bridge, 4-6 panels, pitch 2-3 m, depth 1.6-2.8 m, deck loads
             30-150 kN per interior bottom node (+-30% scatter);
  limit      deflection limit = 0.55-0.85 x the deflection of the aluminium
             fully-stressed design (FSD) of the base truss;
  ordinary   witness: aluminium FSD of the base truss, uniformly scaled until
             the deflection limit holds (the textbook sizing route);
  better     witness: the lightest feasible optimality-criteria sizing
             (strength floors + the displacement limit by virtual work, with
             and without per-member material choice) on {base, base +
             optional diagonals} x {initial depth, top chord raised by 25% of
             the depth}. Problems where better is not at least 7% lighter
             than ordinary are redrawn. (Strength-sized FSD with uniform
             scaling never cleared 7%: the deflection limit governs.)
  start #0   'repair' (60%): the ordinary design with 2-4 of its most
             utilised members under-built (radius x 0.45-0.8), infeasible;
             'headroom' (40%): the ordinary design over-built (all radii x
             1.2-1.45), feasible.
  prior_evals  k = 3, fixed rule: #0 plus 1-2 edits drawn uniformly from
             legal_edits(#0) with the problem seed (designs identical to #0
             redrawn). Every method sees the same three.
Witnesses are written under witnesses_private and are never shown to an actor.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from typing import List, Optional

import numpy as np

from ..env import canonical_json
from .toy_truss2d import (A_COEF, FOS_T, I_COEF, MAT_NAMES, MATS, R_MAX, R_MIN, SOLVER, ToyTruss2DEnv,
                          analyse)

GEN = {"name": "toy_truss2d_gen", "version": "1"}
SEED_BASE = 20261202


def build_design(n: int, pitch: float, h: float, loads: List[float]) -> dict:
    names = [f"B{i}" for i in range(n + 1)] + [f"T{i}" for i in range(1, n)]
    nodes = [[i * pitch, 0.0] for i in range(n + 1)] + [[i * pitch, h] for i in range(1, n)]
    B = lambda i: i
    T = lambda i: n + i          # T1 -> n+1
    mem, grp, opt = [], [], []

    def add(a, b, g, o=False):
        mem.append([a, b]); grp.append(g); opt.append(int(o))

    for i in range(n):
        add(B(i), B(i + 1), "bottom")
    for i in range(1, n - 1):
        add(T(i), T(i + 1), "top")
    add(B(0), T(1), "diagonal")
    add(B(n), T(n - 1), "diagonal")
    for i in range(1, n):
        add(B(i), T(i), "vertical")
    half = n / 2.0
    for i in range(1, n - 1):            # interior panel between stations i and i+1
        if i + 0.5 < half:
            add(B(i + 1), T(i), "diagonal")       # Pratt: slopes toward midspan
        else:
            add(B(i), T(i + 1), "diagonal")
    for i in range(1, n - 1):            # optional crossing diagonals
        if i + 0.5 < half:
            add(B(i), T(i + 1), "diagonal", True)
        else:
            add(B(i + 1), T(i), "diagonal", True)
    M = len(mem)
    return {
        "node_names": names, "nodes": nodes, "members": mem, "groups": grp, "optional": opt,
        "supports": [[0, 1, 1], [n, 0, 1]],
        "loads": [[B(i), 0.0, -float(loads[i - 1])] for i in range(1, n)],
        "joints": [T(i) for i in range(1, n)],
        "dy_bounds": [round(-0.25 * h, 4), round(0.5 * h, 4)], "joint_step": round(0.05 * h, 4),
        "active": [0 if o else 1 for o in opt], "mat": ["Al6061T6"] * M, "r": [0.02] * M,
        "dy": [0.0] * (n - 1),
    }


def _r_req(N: float, L: float, mat: str) -> float:
    E, sy, _ = MATS[mat]
    r = math.sqrt(FOS_T * abs(N) / sy / A_COEF)
    if N < 0:
        r = max(r, (FOS_T * abs(N) * L ** 2 / (math.pi ** 2 * E) / I_COEF) ** 0.25)
    r = max(r, L / 164.0, R_MIN)          # slenderness L / r_g <= 250 (generator rule)
    return r


def fsd(d: dict, select: bool, iters: int = 40) -> Optional[dict]:
    d = copy.deepcopy(d)
    for _ in range(iters):
        an = analyse(d)
        if an["mechanism"]:
            return None
        change = 0.0
        for k in range(len(d["members"])):
            if not d["active"][k]:
                continue
            L, N = float(an["L"][k]), float(an["N"][k])
            mats = MAT_NAMES if select else (d["mat"][k],)
            best = min(mats, key=lambda m: MATS[m][2] * A_COEF * _r_req(N, L, m) ** 2)
            r = min(R_MAX, math.ceil(_r_req(N, L, best) * 1e5) / 1e5)
            change = max(change, abs(r - d["r"][k]) / d["r"][k])
            d["r"][k], d["mat"][k] = r, best
        if change < 1e-4:
            break
    return d


def oc_sizing(d: dict, limit_mm: float, select: bool, iters: int = 12) -> Optional[dict]:
    """Optimality-criteria sizing for minimum mass under the strength checks
    and one displacement limit (virtual work): at the governing node k with
    the displacement direction e, delta = sum g_i / (E_i A_i), g_i = N_i n_i L_i
    (n = member forces under a unit load along e at k). Stationarity of
    sum rho_i L_i A_i + lambda (delta - limit) gives A_i = sqrt(lambda g_i /
    (E_i rho_i L_i)) for g_i > 0, floored at the strength area; lambda by
    bisection so delta = 0.995 x limit; per-member material minimises its
    mass when `select`. Re-analysed until the forces and node settle."""
    d = fsd(d, select=select)
    if d is None:
        return None
    target = 0.995 * limit_mm / 1000.0
    for _ in range(iters):
        an = analyse(d)
        if an["mechanism"]:
            return None
        k = int(np.argmax(an["disp"]))
        u = an["u"][2 * k:2 * k + 2]
        e = u / max(np.linalg.norm(u), 1e-300)
        dv = dict(d, loads=[[k, float(e[0]), float(e[1])]])
        nv = analyse(dv)["N"]
        act = [m for m in range(len(d["members"])) if d["active"][m]]
        L, N = an["L"], an["N"]
        g = {m: float(N[m] * nv[m] * L[m]) for m in act}
        mats_all = MAT_NAMES if select else None

        def design_for(lam):
            out = {}
            for m in act:
                best = None
                for mat in (mats_all or (d["mat"][m],)):
                    E, _sy, rho = MATS[mat]
                    a_s = A_COEF * _r_req(float(N[m]), float(L[m]), mat) ** 2
                    a_k = math.sqrt(lam * g[m] / (E * rho * L[m])) if g[m] > 0 else 0.0
                    a = min(max(a_s, a_k), A_COEF * R_MAX ** 2)
                    mass = rho * a * L[m]
                    if best is None or mass < best[0]:
                        best = (mass, a, mat)
                out[m] = best
            return out

        def delta(sz):
            return sum(g[m] / (MATS[sz[m][2]][0] * sz[m][1]) for m in act)

        lo, hi = 1e-30, 1e30
        for _ in range(200):
            mid = math.sqrt(lo * hi)
            if delta(design_for(mid)) > target:
                lo = mid
            else:
                hi = mid
        sz = design_for(hi)
        nd = copy.deepcopy(d)
        for m in act:
            nd["r"][m] = min(R_MAX, math.ceil(math.sqrt(sz[m][1] / A_COEF) * 1e5) / 1e5)
            nd["mat"][m] = sz[m][2]
        change = max(abs(nd["r"][m] - d["r"][m]) / d["r"][m] for m in act)
        d = nd
        if change < 1e-3:
            break
    return d


def scale_to_limit(env: ToyTruss2DEnv, d: dict) -> Optional[dict]:
    d = copy.deepcopy(d)
    for _ in range(8):
        res = env.solve(d)
        if res.failure:
            return None
        dm = next(c for c in res.constraints if c.name == "deflection_max")
        if res.feasible:
            return d
        if dm.value <= dm.limit:
            return None          # FOS fails at full size: no uniform scaling fixes it
        s = math.sqrt(dm.value / dm.limit) * 1.002
        d["r"] = [min(R_MAX, math.ceil(r * s * 1e5) / 1e5) for r in d["r"]]
    return d if env.solve(d).feasible else None


def _status(env, d) -> str:
    res = env.solve(d)
    if res.failure:
        return res.failure
    return ", ".join(f"{c.name} {c.value:.3g} (margin {c.margin:+.3f})" for c in res.constraints)


def _reading(env, d) -> dict:
    res = env.solve(d)
    return {"result": res.to_json(), "text": env.render(res)}


def _brief(d: dict, n: int, pitch: float, h: float, limit: float) -> str:
    loads = ", ".join(f"{d['node_names'][nid]} {abs(fy) / 1e3:.1f} kN" for nid, _, fy in d["loads"])
    base = [k for k, o in enumerate(d["optional"]) if not o]
    opt = [k for k, o in enumerate(d["optional"]) if o]
    mats = "; ".join(f"{m}: E {MATS[m][0] / 1e9:.1f} GPa, yield {MATS[m][1] / 1e6:.0f} MPa, "
                     f"density {MATS[m][2]:.0f} kg/m3" for m in MAT_NAMES)
    J = len(d["joints"])
    return "\n".join([
        "PLANAR TRUSS BRIDGE: member sizing, material, topology and shape",
        f"Span {n * pitch:.2f} m in {n} panels of {pitch:.2f} m; initial depth {h:.2f} m. "
        f"Pin support at B0, roller at B{n}. Bottom chord B0-B{n} carries the deck; "
        f"top chord T1-T{n - 1}.",
        f"Deck loads, vertical downward: {loads}.",
        "Members are thin-walled circular tubes, wall thickness 0.15 x outer radius, "
        f"outer radius {R_MIN * 1000:.0f}-{R_MAX * 1000:.0f} mm.",
        f"Materials: {mats}.",
        "Analysis: linear elastic, pin-jointed, small displacements; each compression member "
        "checked for pin-ended Euler buckling (K = 1); self-weight not included.",
        f"Requirements: FOS_yield_min >= {FOS_T}, FOS_buckling_min >= {FOS_T}, "
        f"deflection_max <= {limit:.2f} mm (largest nodal displacement). Objective: minimum total mass.",
        f"Ground structure: members {base[0]}-{base[-1]} form the base truss; members "
        f"{opt[0]}-{opt[-1]} are optional crossing diagonals, not installed at the start. "
        f"Top-chord nodes T1-T{n - 1} are joints J0-J{J - 1}; each may move vertically within "
        f"[{d['dy_bounds'][0]:+.3f}, {d['dy_bounds'][1]:+.3f}] m of its initial height; loads stay "
        f"on the bottom chord.",
    ])


def make_problem(index: int, split: str = "dev", budget_B: int = 40, think_budget: int = 8000,
                 seed_base: int = SEED_BASE) -> dict:
    rng = np.random.default_rng([seed_base, index])
    env = ToyTruss2DEnv()
    why = []
    for attempt in range(40):
        n = int(rng.choice([4, 5, 6]))
        pitch = float(round(rng.uniform(2.0, 3.0), 3))
        h = float(round(rng.uniform(1.6, 2.8), 3))
        P = rng.uniform(30e3, 150e3)
        loads = [round(float(P * (1 + 0.3 * rng.uniform(-1, 1))), 1) for _ in range(n - 1)]
        d = build_design(n, pitch, h, loads)
        al = fsd(d, select=False)
        if al is None:
            why.append("aluminium FSD is a mechanism")
            continue
        an = analyse(al)
        limit = float(round(float(np.max(an["disp"])) * 1000 * rng.uniform(0.55, 0.85), 3))
        prob = {"problem_id": "", "family": "toy_truss2d", "budget_B": budget_B,
                "think_budget_tokens": think_budget, "design0": d,
                "constraints": [{"name": "FOS_yield_min", "op": ">=", "limit": FOS_T, "units": ""},
                                {"name": "FOS_buckling_min", "op": ">=", "limit": FOS_T, "units": ""},
                                {"name": "deflection_max", "op": "<=", "limit": limit, "units": "mm"}],
                "objective": {"name": "mass", "units": "kg", "direction": "min"}}
        env.load(prob)
        ordinary = scale_to_limit(env, al)
        if ordinary is None:
            why.append(f"ordinary: scaling did not reach feasibility (FSD {_status(env, al)})")
            continue
        m_ord = env.solve(ordinary).objective
        cands = []
        for with_opt in (False, True):
            for raise_top in (False, True):
                dd = copy.deepcopy(d)
                if with_opt:
                    dd["active"] = [1] * len(dd["active"])
                if raise_top:
                    dd["dy"] = [round(min(dd["dy_bounds"][1], 0.25 * h), 4)] * len(dd["dy"])
                for select in (False, True):
                    s = oc_sizing(dd, limit, select)
                    s = scale_to_limit(env, s) if s is not None else None
                    if s is not None:
                        cands.append((env.solve(s).objective, s,
                                      f"optimality-criteria sizing (strength + deflection), material select="
                                      f"{select}, optional diagonals={with_opt}, top raised={raise_top}"))
        if not cands:
            why.append("no feasible better candidate")
            continue
        m_bet, better, how = min(cands, key=lambda c: c[0])
        if m_bet > 0.93 * m_ord:
            why.append(f"better {m_bet:.1f} kg not 7% below ordinary {m_ord:.1f} kg")
            continue
        scenario = "repair" if rng.uniform() < 0.6 else "headroom"
        start = copy.deepcopy(ordinary)
        if scenario == "repair":
            res = env.solve(ordinary)
            util = [max(1 / max(a, 1e-9), 1 / max(b, 1e-9)) for a, b in
                    zip(res.diagnostics["fos_y"], res.diagnostics["fos_b"])]
            order = [k for k in np.argsort(util)[::-1] if start["active"][k]]
            nd = int(rng.integers(2, 5))
            for k in order[:nd]:
                start["r"][k] = max(R_MIN, round(start["r"][k] * float(rng.uniform(0.45, 0.8)), 5))
            if env.solve(start).feasible:
                why.append("repair start still feasible")
                continue
        else:
            f = float(rng.uniform(1.2, 1.45))
            start["r"] = [min(R_MAX, round(r * f, 5)) for r in start["r"]]
            if not env.solve(start).feasible:
                why.append("headroom start infeasible")
                continue
        pid = f"toy_truss2d_{index:04d}"
        prob.update({
            "problem_id": pid, "split": split, "group_id": f"toy_truss2d/n{n}/{index:04d}",
            "source": {"name": "generator", "url": None, "licence": "project-internal", "row_id": index},
            "generator": {**GEN, "seed": [seed_base, index], "attempt": attempt, "scenario": scenario},
            "solver": SOLVER, "scenario_seed": None,
            "brief_text": _brief(d, n, pitch, h, limit), "grammar_id": "toy_truss2d/v1",
            "design0": start, "reading0": _reading(env, start),
            "validity_envelope": {"mechanism": "refused by the solver as a failure"},
            "witnesses_private": {
                "ordinary": {"objective": m_ord, "how": "aluminium FSD of the base truss, scaled to the limit",
                             "design": ordinary},
                "better": {"objective": m_bet, "how": how, "design": better}},
        })
        prob["prior_evals"] = _priors(env, prob, rng)
        return prob
    raise RuntimeError(f"no acceptable problem for index {index}: " + "; ".join(why[:12]))


def _priors(env, prob, rng, k: int = 3) -> list:
    env.load(prob)
    d0 = prob["design0"]
    k0 = env.key(d0)
    out, keys = [], {k0}
    while len(out) < k:
        d = copy.deepcopy(d0)
        for _ in range(int(rng.integers(1, 3))):
            edits = env.legal_edits(d)
            e = edits[int(rng.integers(len(edits)))]
            nd, why = env.apply(d, e)
            if nd is not None:
                d = nd
        kk = env.key(d)
        if kk in keys:
            continue
        keys.add(kk)
        out.append({"design": d, "reading": _reading(env, d),
                    "how": "#0 plus 1-2 uniformly drawn legal edits (problem seed)"})
    return out


def make_problems(n: int, start: int = 0, **kw) -> List[dict]:
    return [make_problem(i, **kw) for i in range(start, start + n)]
