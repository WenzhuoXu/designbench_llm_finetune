"""Bounded finisher of stage 66 cap5fv (coordinator 12-11 phase 1 item 2; PLAN_cap5fv_20261211.md, Gemini round 2 section 3.3,
attack amendment A3), used unchanged by stage 68 cap5fv2 (impl_cap5fv2; only this docstring differs from impl_cap5fv's).
Bundle python (harness + scipy), CPU only, PYTHONPATH = harness : impl_cap5fv2.

The algorithm is LOCAL_FINISH as the finished-value score runs it (trace stdeval_probe/sf_finish4.py, md5 e0399fb0, function
work): SLSQP and sequential linear programming alternating from the hand-off design, forward finite differences in the unit
cube of the family's vector view (log coordinates in log space, box widened to hold the start), continuous coordinates only
(every coordinate of kind != "cont" is held at the hand-off design's value), T3 constraints per member (yield and buckling FOS)
and per node (deflection) from the solver's native output, other families the harness constraint margins; the optimiser's
constraint is margin - 1e-4 >= 0, harness feasibility as the solver reports it; the re-solve of the start design is call 1;
a round (SLSQP then SLP from the best point) that improves the best feasible objective by less than 1e-4 relative ends the
finish. The objective is scaled by the problem's private ordinary witness (|objective|), as in sf_finish4.

Budget (A3; r3 section 5 item 2): the CALL COUNT ends a finish (T4 1,000 calls = 60 s at .06 s per call; failed calls count);
the time value is a hang
limit only (600 s wall from the start of the finish). A finish that reaches the hang limit is not a result: it is returned
with complete = False and the caller treats the design as unvalued (never as "no feasible design"). A completed finish that
finds no feasible design returns f_fin = None, complete = True, a valued result. Its value is the hand-off function's
(dopt_vm/handoff.py u_step), three branches: a feasible finish -> U(f_fin), used as is; no feasible finish -> U of the raw
cost of the raw incumbent (best raw-feasible design in the tree; not finished, no solver call); no feasible finish and no
raw-feasible design in the tree -> U_FAIL = -0.5.

Units (dopt_vm/prover.py serve_dir; dopt_vm/prover_hook.py): one unit per distinct (problem, design key, call budget),
key fin#<family>#<sha>, sha = design_sha(problem_id, design_key, max_calls); the unit's payload is
<sdir>/work/<sha>.json {"sha", "family", "problem_id", "design_key", "design", "max_calls", "hang_s", "src_log"} (the problem
is read from src_log's header). Which designs a session hands over, and what each reply is paid from the results, is the
hand-off function's business (dopt_vm/handoff.py, phase 2); this module only finishes designs.

  python -m dopt_vm.finisher --payload <work/<sha>.json>            one finish, result JSON on stdout (CPU, for a check by hand)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from typing import Dict, Optional

import numpy as np

# LOCAL_FINISH constants (sf_finish4.py)
H = {"T1": 0.005, "T2": 0.004, "T3": 0.001, "T4": 0.02}           # finite-difference step, unit-cube units
MAXIT = {"T1": 100, "T2": 200, "T3": 300, "T4": 200}
MAXIT_SLP = {"T1": 100, "T2": 150, "T3": 800, "T4": 150}
BACKOFF = 1e-4                                                    # optimiser's constraint: margin - BACKOFF >= 0
RHO = 100.0
F_FAIL = 1e2
# stage 66 budget (A3, r3): [max_calls, hang_s]; the config's dopt.finisher_cfg overrides. The T3 constraint code below is
# sf_finish4's and is not used by stage 66 (no T3 finisher cell).
BUDGET = {"T4": [1000, 600.0]}               # r3 section 5 item 1: T4 is the only finisher family of stage 66
VERSION = "cap5fv-finisher-1 (LOCAL_FINISH = sf_finish4.py work; call-count budget, hang limit)"


class _Stop(Exception):
    def __init__(self, why: str):
        super().__init__(why)
        self.why = why


def design_sha(problem_id: str, design_key: str, max_calls: int) -> str:
    """16-hex sha256 of problem | design key | call budget (the budget is part of the key: A3)."""
    return hashlib.sha256(f"{problem_id}|{design_key}|{int(max_calls)}".encode()).hexdigest()[:16]


def unit_key(family: str, sha: str) -> str:
    return f"fin#{family}#{sha}"


def _witness_ref(problem: dict) -> float:
    w = problem["witnesses_private"]
    wo = float(w["ordinary"]["objective"] if isinstance(w["ordinary"], dict) else w["ordinary"])
    return abs(wo) if wo else 1.0


def finish_bounded(env, design: dict, problem: dict, family: str, max_calls: int, hang_s: float = 600.0) -> Dict:
    """LOCAL_FINISH from `design` (env already loaded with `problem`). Returns
    {"f_fin": best feasible objective | None, "complete": bool, "stop", "calls", "failed_calls", "solver_s", "wall_s",
     "cpu_s", "start": {...}, "best_u", "best_design", "dim_cont", "trace", "rounds"}."""
    from scipy.optimize import linprog, minimize
    fam = str(family)[:2]
    t_start, c_start = time.time(), time.process_time()
    out: Dict = {"family": fam, "max_calls": int(max_calls), "hang_s": float(hang_s), "version": VERSION}
    try:
        mn = problem["objective"]["direction"] == "min"
        sgn = 1.0 if mn else -1.0
        ref = _witness_ref(problem)
        vs = env.vector_space(design)
        lo, hi = np.array(vs.lo, float), np.array(vs.hi, float)
        log = np.array(vs.log, bool)
        cont = np.array([k == "cont" for k in vs.kinds], bool)
        x0 = np.array(env.to_vector(design), float)
        lo, hi = np.minimum(lo, x0), np.maximum(hi, x0)               # box widened to hold the start, nothing clipped
        llo, lhi = lo.copy(), hi.copy()
        llo[log], lhi[log] = np.log(lo[log]), np.log(hi[log])
        t0 = x0.copy()
        t0[log] = np.log(np.maximum(x0[log], 1e-300))
        span = np.where(lhi - llo > 0, lhi - llo, 1.0)
        u_all = (t0 - llo) / span
        uc0 = np.clip(u_all[cont], 0.0, 1.0)
        n = int(cont.sum())
        cap = int(max_calls)
        out["dim_cont"] = n
        st = {"calls": 0, "best": None, "fails": 0, "solver_s": 0.0, "bm": None}
        trace, cache, gcache = [], {}, {}
        ci = np.where(cont)[0]

        def solve(d):
            if time.time() - t_start > hang_s:
                raise _Stop("hang")
            res = env.solve(d)
            st["calls"] += 1
            st["solver_s"] += float(getattr(res, "solver_seconds", None) or 0.0)
            return res

        def decode(uc):
            x = x0.copy()
            t = llo[ci] + uc * (lhi[ci] - llo[ci])
            lg = log[ci]
            t[lg] = np.exp(t[lg])
            x[ci] = t
            return x

        def note(res, u):
            if res.feasible and res.objective is not None and not res.failure:
                if st["best"] is None or (res.objective < st["best"][0] if mn else res.objective > st["best"][0]):
                    st["best"] = (float(res.objective), None if u is None else np.array(u, float))
                    trace.append([st["calls"], float(res.objective)])

        r0 = solve(design)                                            # the start itself (call 1)
        out["start"] = {"objective": r0.objective, "feasible": bool(r0.feasible), "failure": r0.failure}
        if r0.failure:
            raise RuntimeError("start is a solver failure: " + str(r0.failure))
        note(r0, None)
        if fam == "T3":
            FOS = float(problem["constraints"][0]["limit"])
            DLIM = float(problem["constraints"][2]["limit"])

        def cvec(res):
            if fam != "T3":
                g = np.array([c.margin if (c.margin is not None and math.isfinite(c.margin)) else -10.0
                              for c in res.constraints], float)
                return np.clip(g, -10.0, 1e6)
            nat = (res.diagnostics or {}).get("native") or {}
            v = []
            for row in nat["members"]:
                v.append((row[11] - FOS) / FOS)
                v.append(10.0 if row[12] is None else (row[12] - FOS) / FOS)
            for nd in nat["nodes"]:
                v.append((DLIM - nd[5]) / DLIM)
            return np.clip(np.array(v, float), -10.0, 10.0)

        c0 = cvec(r0)
        m_con = len(c0)
        G_FAIL = -np.ones(m_con)

        def ev(uc):
            uc = np.clip(np.asarray(uc, float), 0.0, 1.0)
            ck = np.round(uc, 12).tobytes()
            if ck in cache:
                return cache[ck]
            if st["calls"] >= cap:
                raise _Stop("budget")
            res = solve(env.from_vector(decode(uc).tolist(), design))
            if res.failure or res.objective is None or not math.isfinite(res.objective):
                st["fails"] += 1
                v = (None, None)
            else:
                g = cvec(res)
                if len(g) != m_con:
                    raise RuntimeError("constraint vector changed length")
                v = (sgn * res.objective / ref, g)
                mval = v[0] + RHO * float(np.maximum(0.0, BACKOFF - g).sum())
                if st["bm"] is None or mval < st["bm"][0]:
                    st["bm"] = (mval, uc.copy())
                note(res, uc)
            cache[ck] = v
            return v

        if r0.objective is not None and math.isfinite(r0.objective):
            cache[np.round(uc0, 12).tobytes()] = (sgn * r0.objective / ref, c0)   # the start is not solved twice
            st["bm"] = (sgn * r0.objective / ref + RHO * float(np.maximum(0.0, BACKOFF - c0).sum()), uc0.copy())
        else:
            cache[np.round(uc0, 12).tobytes()] = (None, None)

        def val(uc):
            f, g = ev(uc)
            return (F_FAIL, G_FAIL) if f is None else (f, g)

        def grads(uc):
            uc = np.clip(np.asarray(uc, float), 0.0, 1.0)
            gk = np.round(uc, 12).tobytes()
            if gk in gcache:
                return gcache[gk]
            f0, g0 = ev(uc)
            gf, gg = np.zeros(n), np.zeros((m_con, n))
            if f0 is not None:
                h = H[fam]
                for i in range(n):
                    for s in ((+1.0, -1.0) if uc[i] + h <= 1.0 else (-1.0, +1.0)):
                        if not (0.0 <= uc[i] + s * h <= 1.0):
                            continue
                        up = uc.copy()
                        up[i] += s * h
                        f1, g1 = ev(up)
                        if f1 is not None:
                            gf[i] = (f1 - f0) / (s * h)
                            gg[:, i] = (g1 - g0) / (s * h)
                            break
            gcache[gk] = (gf, gg)
            return gcache[gk]

        def merit(f, g):
            return f + RHO * float(np.maximum(0.0, BACKOFF - g).sum())

        def slp(u):
            delta, it = 0.05, 0
            f, g = ev(u)
            if f is None:
                return "start of SLP is a solver failure"
            while it < MAXIT_SLP[fam]:
                it += 1
                gf, gg = grads(u)
                c = np.concatenate([gf, RHO * np.ones(m_con)])
                A = np.hstack([-gg, -np.eye(m_con)])
                bnd = [(max(-delta, -u[i]), min(delta, 1.0 - u[i])) for i in range(n)] + [(0.0, None)] * m_con
                sol = linprog(c, A_ub=A, b_ub=g - BACKOFF, bounds=bnd, method="highs")
                if sol.status != 0:
                    return "LP status %d" % sol.status
                d = sol.x[:n]
                pred = -float(gf @ d) + RHO * (float(np.maximum(0.0, BACKOFF - g).sum()) - float(sol.x[n:].sum()))
                if pred <= 1e-9 or float(np.abs(d).max()) < 1e-7:
                    return "converged (no first-order decrease)"
                f1, g1 = ev(u + d)
                act = -1.0 if f1 is None else merit(f, g) - merit(f1, g1)
                if act > 0.1 * pred:
                    u, f, g = np.clip(u + d, 0.0, 1.0), f1, g1
                    if act > 0.75 * pred:
                        delta = min(2.0 * delta, 0.25)
                else:
                    delta *= 0.5
                    if delta < 0.2 * H[fam]:
                        return "trust region at the finite-difference floor"
            return "iteration limit"

        cons = [{"type": "ineq", "fun": lambda u: val(u)[1] - BACKOFF, "jac": lambda u: grads(u)[1]}]

        def restart_point():
            if st["best"] is not None:
                return st["best"][1].copy() if st["best"][1] is not None else uc0.copy()
            if st["bm"] is not None:
                return st["bm"][1].copy()
            return uc0.copy()

        u = uc0.copy()
        rounds, stop = [], None
        try:
            if n == 0:
                stop = "no continuous coordinate"
            while stop is None:
                before = st["best"][0] if st["best"] else None
                c_before = st["calls"]
                r = minimize(lambda z: val(z)[0], u, jac=lambda z: grads(z)[0], bounds=[(0.0, 1.0)] * n,
                             constraints=cons, method="SLSQP", options={"maxiter": MAXIT[fam], "ftol": 1e-7})
                mid, c_mid = (st["best"][0] if st["best"] else None), st["calls"]
                slp_status = slp(restart_point())
                u = restart_point()
                after = st["best"][0] if st["best"] else None
                rounds.append([mid, c_mid, after, st["calls"], str(r.message)[:48], slp_status])
                if before is not None and after is not None and abs(after - before) <= 1e-4 * max(abs(before), 1e-12):
                    stop = "converged"
                elif after is None and len(rounds) >= 3:
                    stop = "no feasible design after 3 rounds"
                elif st["calls"] == c_before:
                    stop = "no new solver call in a round"
        except _Stop as e:
            stop = e.why
        b = st["best"]
        best_design = None
        if b is not None:
            best_design = design if b[1] is None else env.from_vector(decode(b[1]).tolist(), design)
        out.update({"complete": stop != "hang", "stop": stop, "calls": st["calls"], "failed_calls": st["fails"],
                    "f_fin": b[0] if b else None, "best_u": None if (b is None or b[1] is None) else
                    [round(float(v), 9) for v in b[1]], "best_design": best_design, "rounds": rounds, "trace": trace,
                    "solver_s": round(st["solver_s"], 3)})
    except _Stop as e:                                               # hang during the start solve
        out.update({"complete": False, "stop": e.why, "f_fin": None})
    except Exception as e:  # noqa: BLE001  a finish that errs is not a result (unvalued)
        out.update({"complete": False, "stop": "error", "f_fin": None, "error": f"{type(e).__name__}: {str(e)[:300]}"})
    out["wall_s"] = round(time.time() - t_start, 2)
    out["cpu_s"] = round(time.process_time() - c_start, 2)
    return out


def write_payload(work_dir: str, payload: dict) -> str:
    """<work_dir>/<sha>.json written once (tmp + rename); an existing file is kept (same key = same content)."""
    p = os.path.join(work_dir, payload["sha"] + ".json")
    if not os.path.exists(p):
        tmp = f"{p}.tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        os.replace(tmp, p)
    return p


def make_payload(family: str, problem_id: str, design_key: str, design: dict, src_log: str,
                 budget: Optional[dict] = None) -> dict:
    mc, hs = (budget or BUDGET)[str(family)[:2]]
    return {"sha": design_sha(problem_id, design_key, int(mc)), "family": str(family)[:2], "problem_id": problem_id,
            "design_key": design_key, "design": design, "max_calls": int(mc), "hang_s": float(hs), "src_log": src_log}


_ENVS: Dict[str, object] = {}
_PROBLEMS: Dict[str, dict] = {}


def _problem(src_log: str) -> dict:
    if src_log not in _PROBLEMS:
        with open(src_log, encoding="utf-8") as f:
            _PROBLEMS[src_log] = json.loads(f.readline())["problem"]
        if len(_PROBLEMS) > 256:
            _PROBLEMS.pop(next(iter(_PROBLEMS)))
    return _PROBLEMS[src_log]


def run_unit(item: dict) -> dict:
    """One finisher unit (prover.py serve_dir dispatches it for mode "finisher"): item {"key", "work_path"}."""
    t0 = time.time()
    try:
        pl = json.load(open(item["work_path"], encoding="utf-8"))
        fam = pl["family"]
        problem = _problem(pl["src_log"])
        if problem.get("problem_id") != pl["problem_id"]:
            raise RuntimeError(f"problem id {problem.get('problem_id')} of {pl['src_log']} != payload {pl['problem_id']}")
        if fam not in _ENVS:
            from dopt.families import make_env
            _ENVS[fam] = make_env(fam)
        env = _ENVS[fam]
        env.load(problem)
        r = finish_bounded(env, pl["design"], problem, fam, int(pl["max_calls"]), float(pl["hang_s"]))
        r.pop("best_design", None) if os.environ.get("DOPT_FIN_NO_DESIGN") else None
        return {"key": item["key"], "mode": "finisher", "family": fam, "sha": pl["sha"], "problem_id": pl["problem_id"],
                "design_key": pl["design_key"], **r, "secs": round(time.time() - t0, 2)}
    except Exception as e:  # noqa: BLE001
        return {"key": item.get("key"), "err": f"{item.get('work_path')}: {e!r}"[:400], "secs": round(time.time() - t0, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--payload", required=True)
    a = ap.parse_args()
    sha = os.path.basename(a.payload)[:-len(".json")]
    fam = json.load(open(a.payload))["family"]
    print(json.dumps(run_unit({"key": unit_key(fam, sha), "work_path": a.payload})))


if __name__ == "__main__":
    main()
