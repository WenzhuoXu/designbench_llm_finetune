"""T3 finisher (FINISHER_T3_20261212.md): feasible monotone trust-region sequential quadratic programming.
Variables: ln radius of installed members and free joint offsets, scaled to the unit cube (discrete choices held).
Constraints: ln(utilisation) <= 0.  Curvature: damped BFGS of the Lagrangian (LP step until the first pair).
A trial that violates a constraint gets second-order corrections (the subproblem solved again with the constraint
values measured at the trial), then is put on the constraint surface by a uniform radius scale (exact for a
pin-jointed truss).  It is accepted only when feasible and when the model predicted its mass decrease (ratio rule).
Analytic gradients on the frame3d2 solve (fin_t3.Model).

usage: python fin_t3e.py PACK_DIR OUT_DIR MODE        MODE = all | radii | offsets   (env WORKERS, FIN_CURV=0, FIN_SOC=0)
One file OUT_DIR/MODE/<problem>/<key>.json per start (existing files are skipped)."""
import json, math, os, sys, time
import numpy as np
from fin_t3 import Model, criticality, config_key, tasks_of, Q_R, Q_OFF

ETA_LO, ETA_HI, SHRINK, GROW = 0.25, 0.75, 0.25, 2.0     # Nocedal & Wright 2006, Algorithm 4.1
DAMP_LO, DAMP_TH = 0.2, 0.8                               # Powell 1978 damped BFGS (N&W Procedure 18.2)
RND = math.sqrt(float(np.finfo(float).eps))               # float comparison margin
ONE_UP = float(np.nextafter(1.0, 2.0))
CONV = "converged (model step below the design format, trust region not binding)"


def uniform_need(v, na):
    """Uniform radius scale that puts the worst constraint on its limit: member forces are unchanged by a uniform
    scale, so yield utilisation and displacement go with s^-2 and buckling utilisation with s^-4."""
    o = 1.0 + v["graw"]
    return max(math.sqrt(max(float(o[:na].max()), 0.0)), max(float(o[na:2 * na].max()), 0.0) ** 0.25,
               math.sqrt(max(float(o[2 * na:].max()), 0.0)))


def slqp(M, v0, curv=True, soc=True):
    from scipy.optimize import linprog
    import quadprog
    n, nr, na = M.n, M.nr, M.na
    lo, hi, half = M.lo, M.hi, 0.5 * M.quant
    tlo, thi = lo.copy(), hi.copy()
    tlo[:nr], thi[:nr] = np.log(lo[:nr]), np.log(hi[:nr])
    R = thi - tlo
    eye = np.eye(n)
    st = {"outer": 0, "lp": 0, "qp": 0, "qp_fail": 0, "soc": 0, "sub_s": 0.0, "hist": [[0, v0["f"]]], "stop": None,
          "step_max_u": 0.0, "step_first_u": None, "delta_min": 1.0, "delta_end": 1.0, "pred_rel_last": None,
          "proj": 0, "b_reset": 0,
          "rej": {"eval_failed": 0, "restore_bound": 0, "restore_stall": 0, "ratio": 0}}

    def to_u(x):
        t = x.copy()
        t[:nr] = np.log(x[:nr])
        return (t - tlo) / R

    def to_x(u):
        t = tlo + u * R
        t[:nr] = np.exp(t[:nr])
        return np.minimum(np.maximum(t, lo), hi)

    def exact(xt, vt):
        x, v = xt, vt
        if v["feasible"]:
            if nr:
                s = max(uniform_need(v, na) * (1.0 + RND), float((lo[:nr] / x[:nr]).max()))
                if s < 1.0:
                    xs = x.copy()
                    xs[:nr] = x[:nr] * s
                    vs = M.eval(xs, True)
                    if vs is not None and vs["feasible"]:
                        return (xs, vs), None
            return (x, M.eval(x, True)), None
        if not nr:
            return None, "restore_stall"
        prev = None
        while not v["feasible"]:
            viol = float(v["graw"].max())
            if prev is not None and not viol < prev:
                return None, "restore_stall"
            prev = viol
            xs = x.copy()
            xs[:nr] = np.minimum(x[:nr] * max(uniform_need(v, na) * (1.0 + RND), ONE_UP), hi[:nr])
            if np.array_equal(xs, x):
                return None, "restore_bound"
            vs = M.eval(xs, False)
            if vs is None:
                return None, "eval_failed"
            x, v = xs, vs
        return (x, M.eval(x, True)), None

    KS = np.concatenate([np.full(na, 2.0), np.full(na, 4.0)])     # capacity goes with r^2 (yield) and r^4 (buckling)
    OWN = np.concatenate([np.arange(na), np.arange(na)])
    SR = np.arange(2 * na)

    def lin(v, x, clamp=True):
        """Member rows as (demand(x) - capacity(r)) / capacity(r at the base point): linear in the member force; the
        capacity's own-radius factor e^(k dt) is replaced by its tangent 1 + k dt, which lies below it, so the row
        is on the safe side in the member's own radius.  Displacement rows: utilisation - 1."""
        scale = R.copy()
        scale[:nr] = x[:nr] * R[:nr]
        c = v["df"] * scale
        h = v["graw"].copy()
        Jh = v["J"] * scale[None, :]
        if nr:
            Jh[SR, OWN] -= (-h[:2 * na]) * KS * R[OWN]
        if clamp:
            h = np.minimum(h, 0.0)
        return c, h, Jh, x

    def rows_at(v, base, xt):
        hv = v["graw"].copy()
        if nr:
            ratio = xt[:na] / base[:na]
            hv[:na] = (hv[:na] + 1.0) * ratio ** 2 - 1.0 + (1.0 - ratio ** 2)
            hv[na:2 * na] = (hv[na:2 * na] + 1.0) * ratio ** 4 - 1.0 + (1.0 - ratio ** 4)
        return hv

    def solve(Bm, c, Jm, rhs, dl, dh):
        t = time.perf_counter()
        try:
            if Bm is not None:
                try:
                    C = np.hstack([-Jm.T, eye, -eye])
                    sol = quadprog.solve_qp(Bm.copy(), -c, C, np.concatenate([-rhs, dl, -dh]), 0)
                    d = np.minimum(np.maximum(sol[0], dl), dh)
                    st["qp"] += 1
                    return d, np.maximum(sol[4][:rhs.size], 0.0), -float(c @ d + 0.5 * d @ Bm @ d), "qp"
                except ValueError:
                    st["qp_fail"] += 1
                    return None, None, None, "qp_fail"
            sol = linprog(c, A_ub=Jm if rhs.size else None, b_ub=rhs if rhs.size else None,
                          bounds=list(zip(dl, dh)), method="highs")
            st["lp"] += 1
            if sol.status != 0:
                return None, None, None, "LP status %d" % sol.status
            lam = np.maximum(-sol.ineqlin.marginals, 0.0) if rhs.size else np.zeros(0)
            return sol.x, lam, -float(c @ sol.x), "lp"
        finally:
            st["sub_s"] += time.perf_counter() - t

    x, v = M.x0.copy(), v0
    u = to_u(x)
    # the region starts at one unit of the design format's last digit (the largest such move over the coordinates,
    # in unit-cube terms) and grows only by the ratio rule
    delta = float((M.quant / np.where(np.arange(n) < nr, x * R, R)).max())
    B = None
    st["delta0"] = st["delta_min"] = delta
    c, h, Jh, uselog = lin(v, x)
    while st["stop"] is None:
        last = None
        while True:
            dl, dh = np.maximum(-delta, -u), np.minimum(delta, 1.0 - u)
            keep = (-h) <= np.abs(Jh) @ np.maximum(-dl, dh)          # rows that cannot bind inside the region are left out
            Jk, hk = Jh[keep], h[keep]
            d, lam, pred, how = solve(B, c, Jk, -hk, dl, dh)
            if how == "qp_fail":
                B = None
                continue
            if d is None:
                st["stop"] = how
                break
            xt = to_x(np.clip(u + d, 0.0, 1.0))
            if pred <= 0.0 or np.all(np.abs(xt - x) < half):
                if B is not None:            # a stop is declared only by the curvature-free model
                    B = None
                    st["b_reset"] += 1
                    continue
                binding = float(np.abs(d).max()) >= delta * (1.0 - RND)
                st["stop"] = CONV if (last is None or not binding) else \
                    "stopped: trust region below the design format after rejected trials (%s)" % last
                break
            st["pred_rel_last"] = pred / v["f"]
            best, cand, why, prev_need = None, None, None, None
            while nr:
                vt = M.eval(xt, False)
                if vt is None:
                    why = "eval_failed"
                    break
                sn = uniform_need(vt, na) if not vt["feasible"] else 1.0
                est = vt["f"] * (max(sn * (1.0 + RND), ONE_UP) ** 2 if not vt["feasible"] else 1.0)
                if best is None or est < best[0]:
                    best = (est, d, lam, xt, vt, pred)
                if vt["feasible"] or not soc or (v["f"] - est) / pred >= ETA_HI:
                    break
                if prev_need is not None and not sn < prev_need:
                    break
                prev_need = sn
                hv = rows_at(vt, uselog, xt)[keep]                          # second-order correction
                ok = np.isfinite(hv)
                d2, lam2, pred2, how2 = solve(B, c, Jk[ok], (Jk @ d - hv)[ok], dl, dh)
                if d2 is None or pred2 <= 0.0:
                    break
                st["soc"] += 1
                d, pred = d2, pred2
                lam = np.zeros(hk.size)
                lam[ok] = lam2
                xt = to_x(np.clip(u + d, 0.0, 1.0))
            if best is not None:
                d, lam, xt, vt, pred = best[1:]
                cand, why = exact(xt, vt)
            elif not nr:
                vt = M.eval(xt, False)
                if vt is None:
                    why = "eval_failed"
                else:
                    cand, why = exact(xt, vt)
            if cand is None and soc and why in ("restore_bound", "restore_stall"):
                # the uniform scale cannot be used (a member on its upper bound, or no radius among the variables):
                # the trial is projected on the constraints linearised at the trial itself (least move in the unit
                # cube, inside the region), aiming past the limit by the violation measured, until it is feasible
                xp, vp, prev_viol = xt, M.eval(xt, True), None
                while vp is not None:
                    viol = float(vp["graw"].max())
                    if prev_viol is not None and not viol < prev_viol:
                        break
                    prev_viol = viol
                    cp, hp, Jp, logp = lin(vp, xp, False)
                    up = to_u(xp)
                    el, eh = dl - (up - u), dh - (up - u)
                    over = max(float(hp.max()), 0.0)
                    kp = (-hp - over) <= np.abs(Jp) @ np.maximum(-el, eh)
                    t = time.perf_counter()
                    try:
                        sol = quadprog.solve_qp(eye.copy(), np.zeros(n), np.hstack([-Jp[kp].T, eye, -eye]),
                                                np.concatenate([hp[kp] + over, el, -eh]), 0)
                    except ValueError:
                        break
                    finally:
                        st["sub_s"] += time.perf_counter() - t
                    st["proj"] += 1
                    xp = to_x(np.clip(up + np.minimum(np.maximum(sol[0], el), eh), 0.0, 1.0))
                    vp = M.eval(xp, True)
                    if vp is None:
                        why = "eval_failed"
                    elif vp["feasible"]:
                        d = to_u(xp) - u
                        pred = -float(c @ d + (0.5 * d @ B @ d if B is not None else 0.0))
                        if pred > 0.0:
                            cand, why = (xp, vp), None
                        else:
                            why = "ratio"
                        break
            if cand is None:
                st["rej"][why] += 1
                last = why
                delta *= SHRINK
                st["delta_min"] = min(st["delta_min"], delta)
                continue
            xc, vc = cand
            rho = (v["f"] - vc["f"]) / pred
            if rho < ETA_LO:
                st["rej"]["ratio"] += 1
                last = "ratio"
                delta *= SHRINK
                st["delta_min"] = min(st["delta_min"], delta)
                continue
            if rho > ETA_HI and float(np.abs(d).max()) >= delta * (1.0 - RND):
                delta = min(GROW * delta, 1.0)
            un = to_u(xc)
            s = un - u
            su = float(np.abs(s).max())
            st["step_max_u"] = max(st["step_max_u"], su)
            if st["step_first_u"] is None:
                st["step_first_u"] = su
            cn, hn, Jhn, logn = lin(vc, xc)
            if curv:
                w = np.ones(Jhn.shape[0])                              # new rows on the old point's capacity scale
                if nr:
                    rr = xc[:na] / x[:na]
                    w[:na], w[na:2 * na] = rr ** 2, rr ** 4
                y = (cn + (Jhn[keep] * w[keep][:, None]).T @ lam) - (c + Jk.T @ lam)
                sy = float(s @ y)
                if B is None and sy > 0.0:
                    B = (float(y @ y) / sy) * np.eye(n)                # N&W eq. (6.20)
                if B is not None:
                    Bs = B @ s
                    sBs = float(s @ Bs)
                    if sBs > 0.0:
                        th = 1.0 if sy >= DAMP_LO * sBs else DAMP_TH * sBs / (sBs - sy)
                        r = th * y + (1.0 - th) * Bs
                        B = B - np.outer(Bs, Bs) / sBs + np.outer(r, r) / float(s @ r)
                        B = 0.5 * (B + B.T)
            x, v, u, c, h, Jh, uselog = xc, vc, un, cn, hn, Jhn, logn
            st["outer"] += 1
            st["hist"].append([int(M.calls), vc["f"]])
            break
    st["delta_end"] = delta
    return x, v, st


def to_format(M, x):
    """The finished point written in the family's design format: offsets and radii to the nearest digit; while the
    family judges the design infeasible, members whose own strength row is violated are resized by their stress
    ratio and rounded up; when that does not reduce the violation, all radii are scaled uniformly and rounded up."""
    nr, na = M.nr, M.na
    xf = x.copy()
    xf[nr:] = np.round(x[nr:] / Q_OFF) * Q_OFF
    xf[:nr] = np.round(x[:nr] / Q_R) * Q_R
    xf = np.minimum(np.maximum(xf, M.lo), M.hi)
    v = M.eval(xf, False)
    prev, uniform = None, False
    while v is not None and not v["feasible"] and nr:
        o = 1.0 + v["graw"]
        viol = float(v["graw"].max())
        if prev is not None and not viol < prev:
            uniform = True
        prev = viol
        if uniform:
            fac = np.full(na, max(uniform_need(v, na) * (1.0 + RND), ONE_UP))
        else:
            fac = np.maximum(np.sqrt(np.maximum(o[:na], 0.0)), np.maximum(o[na:2 * na], 0.0) ** 0.25)
            fac = np.where(fac > 1.0, fac * (1.0 + RND), 1.0)
            sd = math.sqrt(max(float(o[2 * na:].max()), 0.0))
            if sd > 1.0:
                fac = fac * (sd * (1.0 + RND))
        xn = xf.copy()
        xn[:nr] = np.minimum(np.ceil(xf[:nr] * fac / Q_R - RND) * Q_R, M.hi[:nr])
        if np.array_equal(xn, xf):
            if uniform:
                xn[:nr] = np.minimum(xf[:nr] + Q_R, M.hi[:nr])
                if np.array_equal(xn, xf):
                    return None
            else:
                uniform = True
                continue
        xf = xn
        v = M.eval(xf, False)
    return xf if (v is not None and v["feasible"]) else None


def finish(rec, design, mode):
    from dopt.families import load_env
    t0, c0 = time.perf_counter(), time.process_time()
    env = load_env(rec)
    r0 = env.solve(design)
    out = {"mode": mode, "config": config_key(design), "n_installed": int(sum(design["installed"])),
           "start": {"objective": r0.objective, "feasible": bool(r0.feasible), "failure": r0.failure}}
    if r0.failure or not r0.feasible:
        out["stop"] = "refused: start not feasible"
        return out
    M = Model(env, design, mode)
    out.update({"n": M.n, "n_radii": M.nr, "n_offsets": M.n - M.nr, "m": M.m})
    v0 = M.eval(M.x0, True)
    if v0 is None or not v0["feasible"] or abs(v0["f"] - r0.objective) > 1e-9 * abs(r0.objective):
        out["stop"] = "refused: model does not reproduce the start"
        return out
    out["start"]["criticality"] = criticality(M, v0, M.x0)
    xe, ve, st = slqp(M, v0, os.environ.get("FIN_CURV", "1") != "0", os.environ.get("FIN_SOC", "1") != "0")
    t1 = time.perf_counter()
    calls = int(M.calls)
    re_ = env.solve(M.design(xe, design))
    xf = to_format(M, xe)
    rf = env.solve(M.design(xf, design)) if xf is not None else None
    step = np.abs(xe - M.x0)
    h = st.pop("hist")
    out.update(st)
    out.update({"evals": calls, "failed_evals": int(M.fails), "finish_wall_s": t1 - t0,
                "end": {"objective": re_.objective, "feasible": bool(re_.feasible), "failure": re_.failure,
                        "model_objective": ve["f"]},
                "end_format": None if rf is None else {"objective": rf.objective, "feasible": bool(rf.feasible),
                                                       "failure": rf.failure},
                "end_criticality": criticality(M, ve, xe),
                "moved": {"radii_max_rel": float((step[:M.nr] / M.x0[:M.nr]).max()) if M.nr else 0.0,
                          "offsets_max_m": float(step[M.nr:].max()) if M.n > M.nr else 0.0,
                          "coords_over_one_digit": int((step > M.quant).sum())},
                "at_lo": int((xe[:M.nr] <= M.lo[:M.nr] * (1.0 + RND)).sum()),
                "at_hi": int((xe[:M.nr] >= M.hi[:M.nr] * (1.0 - RND)).sum()),
                "hist": h if len(h) <= 400 else h[::max(1, len(h) // 400)] + [h[-1]],
                "end_x": [float(t) for t in xe], "end_x_format": None if xf is None else [float(t) for t in xf],
                "wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0})
    return out


def work(arg):
    rec, key, design, path, mode, meta = arg
    if os.path.exists(path):
        return None
    try:
        out = finish(rec, design, mode)
    except Exception as e:
        import traceback
        out = {"error": "%s: %s" % (type(e).__name__, str(e)[:300]), "tb": traceback.format_exc(limit=6)[-1800:]}
    out.update({"problem_id": rec["problem_id"], "key": key})
    out.update(meta)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp%d" % os.getpid()
    json.dump(out, open(tmp, "w"))
    os.replace(tmp, path)
    return {k: out.get(k) for k in ("problem_id", "key", "stop", "outer", "evals", "lp", "qp", "qp_fail", "soc",
                                    "finish_wall_s", "sub_s", "step_first_u", "step_max_u", "rej", "error")} | {
        "start": (out.get("start") or {}).get("objective"), "end": (out.get("end") or {}).get("objective"),
        "fmt": (out.get("end_format") or {}).get("objective"),
        "end_feasible": (out.get("end") or {}).get("feasible"), "slsqp": (meta.get("slsqp") or {}).get("end"),
        "crit": out.get("end_criticality")}


if __name__ == "__main__":
    pack_dir, out_dir, mode = sys.argv[1:4]
    from multiprocessing import Pool
    tasks = [t for t in tasks_of(pack_dir, out_dir, mode) if not os.path.exists(t[3])]
    if os.environ.get("FIN_LIMIT"):
        tasks = tasks[::max(1, len(tasks) // int(os.environ["FIN_LIMIT"]))]
    if os.environ.get("FIN_ONLY"):
        tasks = [t for t in tasks if t[1] in os.environ["FIN_ONLY"].split(",")]
    print("tasks", len(tasks), "mode", mode, flush=True)
    t0, done = time.time(), 0
    with Pool(int(os.environ.get("WORKERS", "8")), maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(work, tasks, chunksize=1):
            done += 1
            if r is not None:
                print(done, len(tasks), json.dumps(r), flush=True)
    print("DONE", mode, "wall_min %.1f" % ((time.time() - t0) / 60), flush=True)
