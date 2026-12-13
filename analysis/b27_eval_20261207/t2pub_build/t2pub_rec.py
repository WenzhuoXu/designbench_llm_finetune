"""Adapter: the T2pub family's reading of record (dopt.families.t2pub_airfoil) in the interface t2_search.py uses
(problems(), solve(prob, v)). One call = env.solve, i.e. XFOIL at 284 and 160 panels, feasible only at both, CD of
record = the larger CD."""
import math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "repo"))
import numpy as np
from dopt.families.t2pub_airfoil import env as M


class Inst:
    sense, mode, npan_search = "min", "cl", "284+160"

    def __init__(self, k):
        self.k, self.name, self.re = k, "T2pub_%02d" % k, M.condition_re(k)
        self.D, self.lo, self.hi, self.v0 = 7, M.LO.copy(), M.HI.copy(), np.array(M.V0, float)
        self.names = list(M.NAMES)
        self.env = M.PubAirfoilEnv()
        self.env.load(M.static_problem(self.name, M.FAMILY, {"Re": self.re}, {"name": "XFOIL"}, M.OBJECTIVE,
                                       M.CONSTRAINTS))


_P = None


def problems():
    global _P
    if _P is None:
        _P = {"T2pub_%02d" % k: Inst(k) for k in range(M.N_INSTANCES)}
    return _P


def solve(prob, v, npan=None, dump=None, timeout=None):
    v = np.clip(np.asarray(v, float), prob.lo, prob.hi)
    d = M.design_from_v(v)
    res = prob.env.solve(d)
    n = res.diagnostics.get("native") or {}
    viol = 0.0
    for c in res.constraints:
        m = c.margin
        viol += 10.0 if (m is None or not math.isfinite(m)) else min(10.0, max(0.0, -m))
    conv = res.objective is not None
    if not conv:
        viol += 10.0
    ps = n.get("passes") or {}
    return {"feasible": bool(res.feasible), "converged": conv, "objective": res.objective, "violation": viol,
            "constraints": [[c.name, c.value, c.margin] for c in res.constraints], "cpu_s": float(n.get("cpu_s", 0.0)),
            "passes": max(ps.values()) if ps else 0, "wall_s": res.solver_seconds, "npan": "284+160"}
