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


def window_value(ep, n0: int, inc0_id: Optional[int], sv: Optional[float]) -> dict:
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
