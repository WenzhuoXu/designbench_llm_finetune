"""sgo1 (path stage 13, 12-22; STAGE13_GEMINI_v2.md 3.2-3.3 with the coordinator gate): the return R and displacement D of
one window (a tree held by an Episode whose start tree is ep.nodes[:n0], start incumbent inc0_id), valued by the oracle that
valued the stored 27B trees: beam_collect.oracle (cbd1 Stream 1, imported read-only from its code directory).

Scope: method and data only. Readings: sgo1_prep/SGO1_BUILD.md item 1.
  crossing (inc0_id None): R = oracle value = w(c_feas) q_join (0 when the window does not cross), D = 0
  T4 basin:    R = sv - v when sv - v exceeds the residual of the best class finish (beam_collect._gain), else 0;
               sv = the start state's own oracle value (stored with the pool entry), v = the window tree's value;
               D = -(F_end - F_0) when F_end - F_0 exceeds the residual of the end class's finish, else 0, with
               F_0 = the start incumbent's class value over the start tree, F_end = the end incumbent's class value over
               the window tree (class value = min of the fin_t4d1 finish of the class's first raw-feasible design and the
               raw costs of the class's feasible designs, beam_collect._t4_value's rule)
  T1pub basin: g = value - O_start (value = O of the end incumbent when the raw incumbent changed, else O_start);
               R = max(0, g), D = min(0, g)
Runs in the harness worker (bundle python) and in sgo1_prep/build_sgo_pools.py.

gpk1g (12-23, coordinator: "use pkb1's own utilities"): window_value adds G_U, D_U = G, D of the window in pkb1's basin
utilities (pkval.py), the trained return of gpk1g; R, D stay the raw oracle values (records, caches unchanged):
  T4 basin:    U(F) = -ln(max(0, F) + o_board), o_board = t4val.board_offset(ep.env); G_U = U(v) - U(sv) when R > 0, else 0;
               D_U = U(F_end) - U(F_0) when D < 0, else 0 (no class weights: window_value applies none)
  T1pub basin: U(F) = F / s, s = configs/s_table_gpk1g.json "s" (s_table_imp1.json plus the circuits it left out, by its own
               rule); a circuit under "fallback_d0" takes s = FOM(d_0) of the window's own tree (lsearch.first_feasible,
               pkval._T1's fallback); G_U = R / s, D_U = D / s
  crossing:    G_U = R, D_U = D (repair cells unchanged)
An improve (basin) window without its scale or offset gets {"error", "u_error"}: the trainer leaves its whole group out
and logs the line.
"""
from __future__ import annotations

import os
import sys
from typing import Optional

_BC = os.environ.get("DOPT_SGO_BC_DIR", "/project/community/wxu2/dopt_b1_9b/cbd1_s1/code")   # beam_collect.py, read only
if _BC not in sys.path:
    sys.path.append(_BC)
import beam_collect as BC  # noqa: E402


def _t4_classes(ep, nodes) -> dict:
    """Class value and finish residual of every class among `nodes` (beam_collect._t4_value's loop)."""
    from dopt_rl import t4val
    val, res = {}, {}
    for n in nodes:
        if not BC._feas(n):
            continue
        k = t4val.class_key(n.design)
        raw = float(n.result.objective)
        if k not in val:
            fin = t4val.finished(ep.problem, n)
            fh = fin.get("objective")
            val[k] = raw if fh is None else min(float(fh), raw)
            res[k] = fin.get("residual")
        else:
            val[k] = min(val[k], raw)
    return {"val": val, "res": res}


def _t4_disp(ep, n0: int, inc0_id: Optional[int]) -> dict:
    from dopt_rl import t4val
    inc_e = ep.incumbent()
    if inc0_id is None or inc_e is None:
        return {"D": 0.0}
    inc0 = ep.nodes[int(inc0_id)]
    k0, ke = t4val.class_key(inc0.design), t4val.class_key(inc_e.design)
    if k0 == ke:
        return {"D": 0.0, "same_class": True}
    st = _t4_classes(ep, ep.nodes[:n0])
    full = _t4_classes(ep, ep.nodes)
    F0, Fe = st["val"].get(k0), full["val"].get(ke)
    if F0 is None or Fe is None:
        return {"D": 0.0, "error": "class value missing"}
    diff = float(Fe) - float(F0)
    r = full["res"].get(ke)
    D = -diff if diff > (float(r) if r is not None else 0.0) else 0.0
    return {"D": float(D), "F0": float(F0), "F_end": float(Fe), "same_class": False}


class _StartView:
    """The start tree of an episode (ep.nodes[:n0]) as beam_collect._t4_value reads it (problem, nodes)."""

    def __init__(self, ep, n0: int):
        self.problem = ep.problem
        self.nodes = list(ep.nodes[:n0])


def _start_t4(ep, n0: int) -> Optional[float]:
    v = BC._t4_value(_StartView(ep, n0)).get("value")
    return None if v is None else float(v)


def _window_value_raw(ep, n0: int, inc0_id: Optional[int], sv: Optional[float]) -> dict:
    """R, D and the oracle record of the window held by ep (module docstring)."""
    o = BC.oracle(ep, int(n0), inc0_id)
    fam = o["family"]
    out = {"family": fam, "mode": o["mode"], "value": o.get("value"), "calls": o.get("calls")}
    if o["mode"] == "crossing":
        out.update(R=float(o.get("value") or 0.0), D=0.0, crossed=bool(o.get("crossed")), c_feas=o.get("c_feas"))
        return out
    if fam == "T1pub":
        g = float(o["value"]) - float(o["O_start"])
        out.update(R=max(0.0, g), D=min(0.0, g), O_start=float(o["O_start"]), raw_gain=bool(o.get("raw_gain")))
        return out
    if fam == "T4":
        v = o.get("value")
        if sv is None and v is not None:
            # gpk1: a start without a stored start value (pool_pkb1 states) gets beam_collect.start_value's own value,
            # the oracle of its start tree (beam_collect._t4_value over ep.nodes[:n0]); its classes are a subset of the
            # window tree's, so the finishes are the ones the window's value already ran (same fin_t4d1 cache)
            sv = _start_t4(ep, int(n0))
            out["sv_from"] = "start_tree"
        if v is None or sv is None:
            out.update(R=0.0, D=0.0, error=f"T4 value {v} start value {sv}")
            return out
        r = o.get("residual")
        gain = float(sv) - float(v)
        out.update(R=gain if gain > (float(r) if r is not None else 0.0) else 0.0, sv=float(sv), residual=r)
        out.update(_t4_disp(ep, n0, inc0_id))
        return out
    raise RuntimeError(f"sgo1: family {fam} has no window value")


# ── gpk1g: pkb1's basin utilities (module docstring) ──────────────────────────────────────────────────────────────────
_STABLE = None


def s_table() -> dict:
    """configs/s_table_gpk1g.json (DOPT_GPK_U_STABLE overrides the path): {"s": {pid: s}, "fallback_d0": [pid, ...]}."""
    global _STABLE
    if _STABLE is None:
        import json
        p = os.environ.get("DOPT_GPK_U_STABLE") or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "s_table_gpk1g.json")
        with open(p, encoding="utf-8") as f:
            t = json.load(f)
        _STABLE = {"s": {str(k): float(v) for k, v in (t.get("s") or {}).items()},
                   "fallback_d0": set(str(x) for x in (t.get("fallback_d0") or [])), "path": p}
    return _STABLE


def _pos(x) -> bool:
    import math
    try:
        return x is not None and math.isfinite(float(x)) and float(x) > 0.0
    except (TypeError, ValueError):
        return False


def u_fields(ep, out: dict) -> dict:
    """Add G_U, D_U (and u_kind, u_scale) to a window_value record in place; a basin window without its scale or offset
    gets error and u_error. A record that already carries an error is left as it is."""
    import math
    if "error" in out:
        return out
    if out.get("mode") != "basin":
        out.update(G_U=float(out.get("R") or 0.0), D_U=float(out.get("D") or 0.0), u_kind="crossing")
        return out
    fam = out.get("family")
    pid = str(ep.problem.get("problem_id"))
    R, D = float(out.get("R") or 0.0), float(out.get("D") or 0.0)
    if fam == "T4":
        from dopt_rl import t4val
        try:
            o = float(t4val.board_offset(ep.env))
        except Exception as e:                              # noqa: BLE001
            o = None
            why = f"board_offset failed: {e!r}"[-300:]
        else:
            why = f"board_offset {o}"
        if not _pos(o):
            out.update(error=f"u: T4 {pid}: no offset ({why})", u_error=f"T4 {pid}: no offset ({why})")
            return out
        U = lambda f: -math.log(max(0.0, float(f)) + o)
        G_U = D_U = 0.0
        if R > 0.0:
            if out.get("sv") is None or out.get("value") is None:
                out.update(error=f"u: T4 {pid}: R > 0 without sv / value", u_error=f"T4 {pid}: R > 0 without sv / value")
                return out
            G_U = U(out["value"]) - U(out["sv"])
        if D < 0.0:
            if out.get("F0") is None or out.get("F_end") is None:
                out.update(error=f"u: T4 {pid}: D < 0 without F0 / F_end", u_error=f"T4 {pid}: D < 0 without F0 / F_end")
                return out
            D_U = U(out["F_end"]) - U(out["F0"])
        out.update(G_U=float(max(0.0, G_U)), D_U=float(min(0.0, D_U)), u_kind="T4 -ln(F + o_board)", u_scale=o)
        return out
    if fam == "T1pub":
        t = s_table()
        s, src = t["s"].get(pid), "s_table_gpk1g"
        if s is None and pid in t["fallback_d0"]:
            from dopt_rl import lsearch
            d0 = lsearch.first_feasible(ep)
            s, src = (float(d0.result.objective) if d0 is not None else None), "FOM(d_0)"
        if not _pos(s):
            out.update(error=f"u: T1pub {pid}: no scale ({src} {s})", u_error=f"T1pub {pid}: no scale ({src} {s})")
            return out
        out.update(G_U=R / float(s), D_U=D / float(s), u_kind=f"T1pub F / s ({src})", u_scale=float(s))
        return out
    out.update(error=f"u: family {fam} has no utility", u_error=f"family {fam} has no utility")
    return out


def window_value(ep, n0: int, inc0_id: Optional[int], sv: Optional[float]) -> dict:
    """R, D and the oracle record of the window held by ep (module docstring), plus G_U, D_U (gpk1g)."""
    return u_fields(ep, _window_value_raw(ep, n0, inc0_id, sv))
