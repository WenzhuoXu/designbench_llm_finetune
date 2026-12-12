"""T3 finisher behind the unit contract (dopt_vm/finisher_unit.py): fin_t3f.finish(problem, design, mode="all") of
analysis/stdeval_eval_20261210/fin_t3/ (FINISHER_T3_20261212.md, adopted for T3 12-12). dopt_vm/fin_t3_src/fin_t3f.py and
fin_t3.py are byte-identical copies (md5 552f88fe83be55b99dc70801d802185a and 2168cf189ee66cfdc2a66881386fa5e7); they import
each other as top-level modules, so their directory is put on sys.path here and nowhere else.

Feasible start required (an infeasible start is refused by fin_t3f, never repaired: complete False); no call, time or step
cap; stops at half a format digit. Returned per the contract:
  design      the finished design (fin_t3.Model.design of end_x on the start design: radii of installed members and free
              joint offsets; installed set and materials unchanged), unrounded as env.solve judged it feasible
  value       env.solve objective of that design (mass)
  resolution  0.5 x sum_i |d mass / d x_i| over a one-last-digit box at the finished point (radius 1e-5 m, offset 1e-4 m,
              clipped to the box), i.e. 0.5 x end_criticality[0] / end_criticality[1] (fin_t3.criticality's "free" term),
              computed directly so that it exists also where the criticality share is 0; None when the gradient cannot be
              evaluated or the term is not positive
  value_format, design_format   the fin_t3f write-out in the design format (radius 1e-5 m, offset 1e-4 m), None when the
              write-out found no feasible design; carried for the reference-surface decision (amendment 8 / 13), not used by
              the payment unless the config names it
"""

from __future__ import annotations

import os
import sys

import numpy as np

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fin_t3_src")
VERSION = "fin_t3f 552f88fe (mode all) + fin_t3 2168cf18; t3t4fc unit 1"
_KEEP = ("mode", "config", "n_installed", "n", "n_radii", "n_offsets", "m", "stop", "outer", "lp", "qp", "qp_fail", "soc",
         "proj", "b_reset", "rej", "evals", "failed_evals", "finish_wall_s", "sub_s", "step_first_u", "step_max_u",
         "delta0", "delta_min", "delta_end", "end_criticality", "moved", "at_lo", "at_hi", "wall_s", "cpu_s")


def _mods():
    if _SRC not in sys.path:
        sys.path.insert(0, _SRC)
    import fin_t3          # noqa: E402
    import fin_t3f         # noqa: E402
    return fin_t3, fin_t3f


def resolution_at(M, x) -> float | None:
    """0.5 x the first-order mass change one last-digit move per coordinate allows with no constraint, at x."""
    v = M.eval(np.asarray(x, float), True)
    if v is None or "df" not in v:
        return None
    dlo = np.maximum(-M.quant, M.lo - x)
    dhi = np.minimum(M.quant, M.hi - x)
    free = float(np.maximum(-v["df"] * dlo, -v["df"] * dhi).sum())
    return 0.5 * free if free > 0.0 else None


def finish(problem: dict, design: dict) -> dict:
    fin_t3, fin_t3f = _mods()
    out = fin_t3f.finish(problem, design, "all")
    info = {k: out.get(k) for k in _KEEP if k in out}
    info["start"] = out.get("start")
    stop = str(out.get("stop") or "")
    end = out.get("end") or {}
    if stop.startswith("refused") or not end.get("feasible") or end.get("objective") is None or not out.get("end_x"):
        return {"complete": False, "design": None, "value": None, "resolution": None, "stop": stop or "no end design",
                **info}
    from dopt.families import load_env
    env = load_env(problem)
    M = fin_t3.Model(env, design, "all")
    xe = np.asarray(out["end_x"], float)
    dfin = M.design(xe, design)
    res = resolution_at(M, xe)
    ef = out.get("end_format") or {}
    xf = out.get("end_x_format")
    fmt_ok = xf is not None and ef.get("feasible") and ef.get("objective") is not None and ef.get("failure") is None
    return {"complete": True, "design": dfin, "value": float(end["objective"]), "resolution": res, "stop": stop,
            "value_format": float(ef["objective"]) if fmt_ok else None,
            "design_format": M.design(np.asarray(xf, float), design) if fmt_ok else None, **info}
