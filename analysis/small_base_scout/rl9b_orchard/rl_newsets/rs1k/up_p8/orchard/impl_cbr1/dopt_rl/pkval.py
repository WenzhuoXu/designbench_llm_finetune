"""pkb1: the two-term lineage-restricted return (G+, D) of one improve-origin session and the draw class of an end state,
for T4, T3 and T1pub.

Scope: method and data only.

Specification: analysis/training_path_20261215/STAGE6_GEMINI.md sections 2.1 item 3 (#post / #feas), 2.2 A (basin
operators), 2.2 B (G+ and D), with the amendments of PATH.md block "Stage 6 (pkb1), settled 12-17 00:30". Runs in
dopt_rl/harness_worker.py (op "end" with value=True), on the trainer node's CPU cores, after the session's searches.

Basin value F(d) of a raw-feasible tree design d, utility U (S_40's per-family utility):
  T4     class = t4d1_score.cls_of (sheet materials, rotations, positions); F = min(fin_t4d1 finish of the class's first
         raw-feasible design, raw cost of every feasible design of the class) (t4val.session_value unchanged);
         U(F) = -ln(max(0, F) + o_board); plan A9: a rise of B* or a fall of I whose cost difference is below the logged
         residual of the class's finish counts 0.
  T3     class = (installed, materials, offsets) (t3val.class_key); F = min(fin_t3f radii-only format-written mass of the
         class's first raw-feasible design, raw mass of every feasible design of the class); U(F) = -F / s_P with s_P the
         entry's objective scale (dopt_rl.reward.objective_scale of design #0's mass).
  T1pub  F(d) = max(raw FOM, L_20(d)) for an evaluated design, raw FOM otherwise; U(F) = F / s_P (uncapped), s_P = the
         stage's frozen s table (lsearch.s_table, pool_imp1c's median first-feasible FOM), fallback FOM(d0).
         Evaluated designs (t1_evaluated): the start incumbent; the first raw-feasible design of every M-tuple class
         (parameters with _M_) of the tree; every session design that beats the running raw incumbent. L_20 is
         impl_imp1d's lsearch.value with its exact cache key (crn = "<pid>|<d0 key>", d0 = lsearch.first_feasible).
         Start-tree designs that were raw incumbents before the start incumbent are not evaluated (their raw value
         enters B*): the start tree's B* is its incumbent's basin and its M-classes' basins.
G+  = sum over the session's raw-feasible designs n in tree order of 1[n in L] w(n.call) max(0, B*_after - B*_before),
      B* = max U(F) over raw-feasible tree designs so far (start tree included); L = the node the first reply created
      and its descendants among the session's designs; no node from the first reply -> G+ = 0, D = 0.
D   = -1[inc_end in L] w(inc_end.call) max(0, I_0 - I_end), I_0 = U(F(start incumbent)) at the start,
      I_end = U(F(end incumbent)) at the end (no extra finish: both are evaluated designs / classes).
"""
from __future__ import annotations

import json
import math
from typing import Dict, List, Optional

from dopt_rl import t4val


def call_weight(c: int) -> float:
    return 0.3 + 0.7 * (41 - int(c)) / 40.0


def feasible(node) -> bool:
    return bool(node.result.feasible) and node.result.objective is not None and not node.result.failure


def _maxdir(ep) -> bool:
    d = str(((ep.problem.get("objective") or {}).get("direction")) or ep.direction or "min").lower()
    return d.startswith("max")


def m_class(design: dict) -> str:
    p = (design or {}).get("params") or {}
    return json.dumps(sorted((k, p[k]) for k in p if "_M_" in k))


# ── T1pub: which designs are evaluated, and their searches ─────────────────────────────────────────────────────────

def t1_evaluated(ep, n0: int, inc0) -> List[int]:
    """Node ids whose L_20 enters the T1pub basin values (module docstring), in tree order."""
    mx = _maxdir(ep)
    better = (lambda a, b: a > b) if mx else (lambda a, b: a < b)
    out, seen_m = [], set()
    for n in ep.nodes[:n0]:
        if feasible(n):
            m = m_class(n.design)
            if m not in seen_m:
                seen_m.add(m)
                out.append(n.id)
    if inc0 is not None and inc0.id not in out:
        out.append(inc0.id)
    best = None if inc0 is None else float(inc0.result.objective)
    for n in ep.nodes[n0:]:
        if not feasible(n):
            continue
        raw = float(n.result.objective)
        m = m_class(n.design)
        new_m = m not in seen_m
        seen_m.add(m)
        if new_m or best is None or better(raw, best):
            out.append(n.id)
        if best is None or better(raw, best):
            best = raw
    return out


def t1_requests(ep, n0: int, inc0) -> list:
    """The L_20 searches the session's evaluated designs need that no cache holds (lsearch.requests_for's format)."""
    from dopt_rl import lsearch
    import os
    d0 = lsearch.first_feasible(ep)
    if d0 is None:
        return []
    pid = ep.problem["problem_id"]
    crn = f"{pid}|{d0.key}"
    cache = os.environ.get("DOPT_LS_CACHE")
    out, seen = [], set()
    for i in t1_evaluated(ep, n0, inc0):
        n = ep.nodes[i]
        if n.key in seen:
            continue
        seen.add(n.key)
        path = lsearch.lookup(ep.env, ep.problem, n.key, crn, cache)
        if path is None:
            continue
        out.append({"out": path, "problem": ep.problem, "family": ep.problem["family"], "design": n.design,
                    "design_key": n.key, "start": n.result.to_json(), "crn_key": crn, "cache": cache,
                    "max_calls": lsearch.MAX_CALLS})
    return out


# ── per-family basin registries ────────────────────────────────────────────────────────────────────────────────

class _Classes:
    """T4 / T3: class registry; value of a class = min(finish of its first raw-feasible design, raw of its members)."""

    def __init__(self, ep, fam: str, scale: Optional[float]):
        self.ep, self.fam, self.rec = ep, fam, ep.problem
        if fam == "T4":
            off = t4val.board_offset(ep.env)
            self.U = lambda f: -math.log(max(0.0, float(f)) + off)
            self.key = t4val.class_key
            self.fin = t4val.finished
            self.offset = off
        else:
            from dopt_rl import t3val
            s = float(scale) if scale is not None and math.isfinite(float(scale)) else 0.0
            if not s > 0.0:                                  # the entry's s_P (pool: reward.objective_scale)
                raise RuntimeError("T3 improve session without a positive s_P")
            self.U = lambda f: -float(f) / s
            self.key = t3val.class_key
            self.fin = t3val.finished
            self.offset = None
        self.first: Dict[str, int] = {}
        self.finr: Dict[str, dict] = {}
        self.val: Dict[str, float] = {}
        self.miss = 0

    def enter(self, n) -> float:
        k = self.key(n.design)
        raw = float(n.result.objective)
        if k not in self.first:
            self.first[k] = n.id
            self.finr[k] = self.fin(self.rec, n)
            fh = self.finr[k].get("objective")
            self.miss += int(fh is None)
            self.val[k] = raw if fh is None else min(float(fh), raw)
        else:
            self.val[k] = min(self.val[k], raw)
        return self.val[k]

    def F(self, n) -> float:
        return self.val[self.key(n.design)]

    def resid(self, n) -> Optional[float]:
        r = self.finr.get(self.key(n.design), {}).get("residual")
        return None if r is None else float(r)

    def n_classes(self) -> int:
        return len(self.first)


class _T1:
    """T1pub: F(d) = max(raw, L_20(d)) on evaluated designs, raw otherwise (FOM, maximised)."""

    def __init__(self, ep, n0: int, inc0):
        from dopt_rl import lsearch
        self.ep = ep
        self.ls = lsearch
        pid = ep.problem["problem_id"]
        d0 = lsearch.first_feasible(ep)
        s = lsearch.s_table().get(pid)
        if s is None or not s > 0.0:
            s = float(d0.result.objective) if d0 is not None else 0.0
        if not s > 0.0:
            raise RuntimeError(f"T1pub {pid}: no positive s_P")
        self.s = float(s)
        self.mx = _maxdir(ep)
        self.U = (lambda f: float(f) / self.s) if self.mx else (lambda f: -float(f) / self.s)
        self.crn = f"{pid}|{d0.key}"
        self.evalset = set(t1_evaluated(ep, n0, inc0))
        self.Fv: Dict[int, float] = {}
        self.runs = 0
        self.miss = 0

    def enter(self, n) -> float:
        raw = float(n.result.objective)
        f = raw
        if n.id in self.evalset:
            o = self.ls.value(self.ep.env, self.ep.problem, n.design, n.result, self.crn, design_key=n.key)
            self.runs += int(not o.get("cached"))
            b = o.get("best_obj")
            if b is None:
                self.miss += 1
            else:
                f = max(raw, float(b)) if self.mx else min(raw, float(b))
        self.Fv[n.id] = f
        return f

    def F(self, n) -> float:
        return self.Fv[n.id]

    def resid(self, n) -> Optional[float]:
        return None

    def n_classes(self) -> int:
        return len({m_class(self.ep.nodes[i].design) for i in self.Fv})


def session_value(ep, fam: str, n0: int, root: Optional[int], inc0_id: Optional[int],
                  scale: Optional[float] = None) -> dict:
    """G+, D and their parts for an improve-origin session whose start tree is ep.nodes[:n0] (module docstring)."""
    inc0 = ep.nodes[inc0_id] if inc0_id is not None else None
    if inc0 is None or not feasible(inc0):
        return {"error": "no raw-feasible start incumbent"}
    reg = _T1(ep, n0, inc0) if fam == "T1pub" else _Classes(ep, fam, scale)
    U = reg.U
    for n in ep.nodes[:n0]:
        if feasible(n):
            reg.enter(n)
    Bu = max(U(reg.F(n)) for n in ep.nodes[:n0] if feasible(n))
    I0u, I0f = U(reg.F(inc0)), reg.F(inc0)
    lineage = set()
    parts: List[dict] = []
    G, resid_cut, resid_missing = 0.0, 0, 0
    for n in ep.nodes[n0:]:
        if root is not None and (n.id == root or n.parent in lineage):
            lineage.add(n.id)
        if not feasible(n):
            continue
        new_u = U(reg.enter(n))
        g = 0.0
        if new_u > Bu:
            if fam == "T4":
                prev_f = math.exp(-Bu) - reg.offset
                cut_r = reg.resid(n)
                resid_missing += int(cut_r is None)
                cut = cut_r is not None and (prev_f - reg.F(n)) < cut_r
            else:
                cut = False
            if cut:
                resid_cut += 1
            elif n.id in lineage:
                g = call_weight(n.call) * (new_u - Bu)
            Bu = new_u
        parts.append({"node": n.id, "call": int(n.call), "u": new_u, "g": g, "lineage": n.id in lineage})
        G += g
    inc_end = ep.incumbent()
    D, I_end_u, drop_cut = 0.0, None, 0
    if inc_end is not None and inc_end.id in lineage and feasible(inc_end):
        I_end_u = U(reg.F(inc_end))
        if I0u - I_end_u > 0.0:
            cut = False
            if fam == "T4":
                r = reg.resid(inc_end)
                cut = r is not None and (reg.F(inc_end) - I0f) < r
            if cut:
                drop_cut = 1
            else:
                D = -call_weight(inc_end.call) * (I0u - I_end_u)
    st = {"classes_end": int(reg.n_classes()), "fin_missing": int(reg.miss)}
    if fam == "T1pub":
        st["ls_runs"] = int(reg.runs)
    return {"Gp": float(G), "D": float(D), "I0": float(I0u), "I_end": I_end_u, "B_end": float(Bu),
            "lineage_nodes": int(len(lineage)), "resid_cut": int(resid_cut), "resid_missing": int(resid_missing),
            "drop_cut": int(drop_cut), "parts": parts, **st}


# ── fcr1 (path stage 9, 12-20; STAGE9_GEMINI.md 3.3 B and C 1): leak-free T3 class-basin return ─────────────────────
FCR1_TOL = 2.0e-4          # STAGE9_GEMINI.md 3.3 B: minimum improvement / degradation of B (fin_t3f's end criticality .0002)


def t3_op(rec: dict, node) -> Optional[float]:
    """m_op of one raw-feasible design's class: the stored radii-only fin_t3f mass of that design (t3val.finished: the
    format-written feasible mass), None when the finisher refused or wrote no feasible design (not converged)."""
    from dopt_rl import t3val
    o = t3val.finished(rec, node)
    f = o.get("objective")
    return None if f is None or o.get("error") else float(f)


def fcr1_t3_value(ep, n0: int, root: Optional[int], inc0_id: Optional[int], scale: Optional[float]) -> dict:
    """G+, D of one flat T3 improve-origin window (STAGE9_GEMINI.md 3.3 C 1, coordinator 12-20 09:20).
    C(d) = t3val.class_key (installed set, materials, offsets); d_0 = the start incumbent, C_0 = C(d_0);
    m_op(C) = the best (lowest) converged fin_t3f mass seen for class C: d_0's finish for C_0; for a new class C the lowest
    converged finish over the window's raw-feasible lineage designs of C up to the current one (t3_op per design, cached;
    a design whose finish did not converge adds nothing, and a class with no converged finish is left out, never valued
    by raw);
    B_0 = -min(raw(d_0), m_op(C_0)) / s_P;  B(C) = -m_op(C) / s_P for C != C_0, and B(C_0) = B_0.
    Gate: the first reply's node root exists and C(root) != C_0; otherwise G+ = 0 (and D = 0 when the reply made no node).
    G+ = sum over the lineage's raw-feasible designs n in tree order with C(n) != C_0 and a converged class, where
         B(C(n)) > B* + FCR1_TOL: w(n.call) (B(C(n)) - B*), then B* = B(C(n)); B* starts at B_0.
    D  = -w(inc_end.call) (B_0 - B(C(inc_end))) when the window's final raw-feasible incumbent is in the lineage, its class
         is converged and B(C(inc_end)) < B_0 - FCR1_TOL; else 0.
    A start whose C_0 finish did not converge returns {"error"} (harness_worker.op_open refuses such a start before any
    decision, so the sampler retires it)."""
    from dopt_rl import t3val
    inc0 = ep.nodes[inc0_id] if inc0_id is not None else None
    if inc0 is None or not feasible(inc0):
        return {"error": "no raw-feasible start incumbent"}
    s = float(scale) if scale is not None and math.isfinite(float(scale)) else 0.0
    if not s > 0.0:
        return {"error": "T3 improve session without a positive s_P"}
    rec = ep.problem
    C0 = t3val.class_key(inc0.design)
    m0 = t3_op(rec, inc0)
    if m0 is None:
        return {"error": "fcr1: fin_t3f did not converge on C_0"}
    B0 = -min(float(inc0.result.objective), m0) / s
    out = {"I0": B0, "B0": B0, "m0": m0, "raw0": float(inc0.result.objective), "fin_missing": 0}
    if root is None:
        out.update(Gp=0.0, D=0.0, gate=False, why="no node from the first reply", lineage_nodes=0, B_end=B0, parts=[])
        return out
    lineage, B_of = set(), {C0: B0}
    miss = 0
    parts: List[dict] = []
    for n in ep.nodes[n0:]:
        if n.id == root or n.parent in lineage:
            lineage.add(n.id)
    gate = t3val.class_key(ep.nodes[root].design) != C0
    Bs, G = B0, 0.0
    for n in ep.nodes[n0:]:
        if n.id not in lineage or not feasible(n):
            continue
        C = t3val.class_key(n.design)
        if C != C0:                                     # the best converged finish seen for the class so far
            m = t3_op(rec, n)
            miss += int(m is None)
            if m is not None and (B_of.get(C) is None or -m / s > B_of[C]):
                B_of[C] = -m / s
            B_of.setdefault(C, None)
        b = B_of[C]
        g = 0.0
        if gate and C != C0 and b is not None and b > Bs + FCR1_TOL:
            g = call_weight(n.call) * (b - Bs)
            Bs = b
        G += g
        parts.append({"node": n.id, "call": int(n.call), "cls_new": C != C0, "B": b, "g": g})
    D, I_end = 0.0, None
    inc_end = ep.incumbent()
    if inc_end is not None and inc_end.id in lineage and feasible(inc_end):
        I_end = B_of.get(t3val.class_key(inc_end.design))
        if I_end is not None and I_end < B0 - FCR1_TOL:
            D = -call_weight(inc_end.call) * (B0 - I_end)
    out.update(Gp=float(G if gate else 0.0), D=float(D), gate=bool(gate), I_end=I_end, B_end=float(Bs),
               lineage_nodes=len(lineage), classes_end=len(B_of), fin_missing=int(miss), parts=parts)
    return out


# ── cbr1 (path stage 10, 12-21; STAGE10_GEMINI.md 3.3 B and C 1 with the coordinator gate of 12-21) ─────────────────
CBR1_TOL = 2.0e-4          # STAGE10_GEMINI.md 3.3 B: fin_t3f's stopping criticality .0002


def t3_cont(rec: dict, node) -> Optional[float]:
    """m_cont of one raw-feasible design: fin_t3f's unrounded continuous end-point mass before to_format (the finish
    cache's "end", written only when that end point solved feasible), valid iff it is finite, the finish raised no error
    and (entries written by impl_cbr1's fin_worker) the end point's solve reported no failure; None otherwise."""
    from dopt_rl import t3val
    o = t3val.finished(rec, node)
    m = o.get("end")
    if o.get("error") or m is None or o.get("end_failure"):
        return None
    try:
        m = float(m)
    except (TypeError, ValueError):
        return None
    return m if math.isfinite(m) else None


def t3_sig(design: dict, design0: dict) -> tuple:
    """cbr1: 3-bit structural signature of a T3 design relative to design #0: (installed set differs, the material of a
    member installed in both differs, joint offsets differ)."""
    a = [int(v) for v in (design or {}).get("installed") or []]
    b = [int(v) for v in (design0 or {}).get("installed") or []]
    ma, mb = list((design or {}).get("mat") or []), list((design0 or {}).get("mat") or [])
    mat = any(x and y and i < len(ma) and i < len(mb) and ma[i] != mb[i] for i, (x, y) in enumerate(zip(a, b)))
    return (int(a != b), int(mat), int((design or {}).get("offset") != (design0 or {}).get("offset")))


def cbr1_t3_value(ep, n0: int, root: Optional[int], inc0_id: Optional[int], scale: Optional[float]) -> dict:
    """G+, D of one flat T3 improve-origin window on the equal continuous footing (STAGE10_GEMINI.md 3.3 B, C 1).
    C(d) = t3val.class_key; d_0 = the start incumbent, C_0 = C(d_0); m_cont per design = t3_cont.
    B_0 = B(C_0) = -min(raw(d_0), m_cont(d_0)) / s_P. A new class C != C_0 is valued window-wide over the lineage's
    raw-feasible designs of C with a valid m_cont: B(C) = -min(raw_min(C), m_cont(C)) / s_P (min over those designs; a
    design without a valid m_cont is left out of the valuation, never valued by raw). c_first(C) = the call of the first
    such design. Gate: root exists and C(root) != C_0 (otherwise G+ = 0, D = 0).
    G+ = walking the new classes in the order of c_first, credit w(c_first) (B(C) - B*) when B(C) > B* + CBR1_TOL, then
         B* = B(C); B* starts at B_0.
    D  = -w(inc_end.call) (B_0 - B(C_end)) when the window's final raw-feasible incumbent is in the lineage, C_end != C_0,
         C_end is valued and B(C_end) < B_0 - CBR1_TOL; else 0.
    A start whose d_0 has no valid m_cont returns {"error"} (harness_worker.op_open refuses such a start)."""
    from dopt_rl import t3val
    inc0 = ep.nodes[inc0_id] if inc0_id is not None else None
    if inc0 is None or not feasible(inc0):
        return {"error": "no raw-feasible start incumbent"}
    s = float(scale) if scale is not None and math.isfinite(float(scale)) else 0.0
    if not s > 0.0:
        return {"error": "T3 improve session without a positive s_P"}
    rec = ep.problem
    C0 = t3val.class_key(inc0.design)
    m0 = t3_cont(rec, inc0)
    if m0 is None:
        return {"error": "cbr1: no valid continuous fin_t3f finish of d_0"}
    raw0 = float(inc0.result.objective)
    B0 = -min(raw0, m0) / s
    out = {"I0": B0, "B0": B0, "m0": m0, "raw0": raw0, "fin_missing": 0}
    if root is None:
        out.update(Gp=0.0, D=0.0, gate=False, why="no node from the first reply", lineage_nodes=0, B_end=B0, parts=[])
        return out
    lineage = set()
    for n in ep.nodes[n0:]:
        if n.id == root or n.parent in lineage:
            lineage.add(n.id)
    gate = t3val.class_key(ep.nodes[root].design) != C0
    lo: Dict[str, float] = {}                         # class -> min(raw, m_cont) over its valid lineage designs
    first: Dict[str, int] = {}                        # class -> c_first
    miss = 0
    for n in ep.nodes[n0:]:
        if n.id not in lineage or not feasible(n):
            continue
        C = t3val.class_key(n.design)
        if C == C0:
            continue
        m = t3_cont(rec, n)
        if m is None:
            miss += 1
            continue
        v = min(float(n.result.objective), m)
        lo[C] = min(lo.get(C, v), v)
        first.setdefault(C, int(n.call))
    B_of = {C: -v / s for C, v in lo.items()}
    Bs, G = B0, 0.0
    parts: List[dict] = []
    for C in sorted(first, key=lambda k: first[k]):
        g = 0.0
        if gate and B_of[C] > Bs + CBR1_TOL:
            g = call_weight(first[C]) * (B_of[C] - Bs)
            Bs = B_of[C]
        G += g
        parts.append({"cls": C, "call": first[C], "B": B_of[C], "g": g})
    D, I_end = 0.0, None
    inc_end = ep.incumbent()
    if gate and inc_end is not None and inc_end.id in lineage and feasible(inc_end):
        Ce = t3val.class_key(inc_end.design)
        if Ce != C0:
            I_end = B_of.get(Ce)
            if I_end is not None and I_end < B0 - CBR1_TOL:
                D = -call_weight(inc_end.call) * (B0 - I_end)
    out.update(Gp=float(G if gate else 0.0), D=float(D), gate=bool(gate), I_end=I_end, B_end=float(Bs),
               lineage_nodes=len(lineage), classes_end=len(B_of), fin_missing=int(miss), parts=parts)
    return out


# ── draw class of an end state (learner store) ─────────────────────────────────────────────────────────────────

def end_class(ep, fam: str) -> Optional[str]:
    """T4: t4val.end_class (sheets / bare / post). T3 / T1pub: 'feas' when the current design is raw-feasible; 'post'
    when it is raw-infeasible, did not diverge, and moved across the family's structural coordinates relative to its
    parent (T3: installed / materials / offsets; T1pub: M tuple, or more than one parameter); None otherwise."""
    if fam == "T4":
        return t4val.end_class(ep)
    if ep.incumbent() is None:
        return None
    cur = ep.nodes[ep.current]
    if feasible(cur):
        return "feas"
    if cur.result.failure or cur.parent is None:
        return None
    par = ep.nodes[cur.parent]
    if fam == "T3":
        from dopt_rl import t3val
        return "post" if t3val.class_key(cur.design) != t3val.class_key(par.design) else None
    if fam == "T2pub":                                       # exr1: more than one of the 7 CST weights moved
        # the 7 free weights u0..u3, l1..l3 (env.py v_from_design; lower 0 is tied to -upper 0)
        a = [float(x) for x in list((cur.design or {}).get("upper") or []) + list((cur.design or {}).get("lower") or [])[1:]]
        b = [float(x) for x in list((par.design or {}).get("upper") or []) + list((par.design or {}).get("lower") or [])[1:]]
        if len(a) != 7 or len(b) != 7:
            return None
        return "post" if sum(1 for x, y in zip(a, b) if x != y) > 1 else None
    if fam == "T1pub":
        if m_class(cur.design) != m_class(par.design):
            return "post"
        a, b = (cur.design or {}).get("params") or {}, (par.design or {}).get("params") or {}
        changed = sum(1 for k in set(a) | set(b) if a.get(k) != b.get(k))
        return "post" if changed > 1 else None
    return None
