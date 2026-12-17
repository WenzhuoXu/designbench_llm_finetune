"""T3 finisher (FINISHER_T3_20261212.md): conservative convex separable approximations with MMA models
(Svanberg 2002) as implemented in NLopt (LD_MMA), analytic gradients on the frame3d2 solve, discrete choices held.

usage: python fin_t3.py run PACK_DIR OUT_DIR MODE        MODE = all | radii | offsets      (env WORKERS)
       python fin_t3.py check PACK_DIR                   analytic gradients against central differences
One file OUT_DIR/MODE/<problem>/<key>.json per start (existing files are skipped)."""
import ctypes, glob, hashlib, json, math, os, sys, tempfile, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "fin_bundle", "harness"))
Q_R, Q_OFF = 1e-5, 1e-4      # one unit of the last digit of the family's design format (t3_frame/env.py:57-60), m
TINY = float(np.nextafter(0.0, 1.0))
BIG = 1e30


class Model:
    """Mass, constraints and their derivatives for one discrete configuration (installed set and materials held)."""

    def __init__(self, env, design, mode):
        from dopt.families.t3_frame.legacy.domains import frame3d2 as F
        from dopt.families.t3_frame.legacy.domains.frame3d import R_MIN, R_MAX
        self.F, self.env = F, env
        geo = self.geo = env.geo
        st = env.state_from_design(design)
        self.r0, self.act, self.mat, self.off0 = st["r"].copy(), st["act"].copy(), st["mat"].copy(), st["off"].copy()
        self.act_idx = np.flatnonzero(self.act > 0.5)
        na = self.na = int(self.act_idx.size)
        self.mem = np.asarray(geo["members"])[self.act_idx]
        self.fmap = np.asarray(geo["fmap"])
        self.free = np.asarray(geo["free"]).reshape(-1)
        self.nf = int(geo["n_free"])
        self.fos_y, self.fos_b, self.dlim = float(env.lim["fos_y"]), float(env.lim["fos_b"]), float(env.lim["defl"])
        self.span = float(geo["span"])
        self.fnodes = np.flatnonzero(self.free.reshape(-1, 3).any(axis=1))
        b = float(geo["off_bound"])
        self.nr = na if mode in ("all", "radii") else 0
        self.axes = [(env.joints[j], ax) for j, ax in env._free_axes()] if mode in ("all", "offsets") else []
        self.jax = [(j, ax) for j, ax in env._free_axes()] if mode in ("all", "offsets") else []
        nx = len(self.axes)
        self.n = self.nr + nx
        self.x0 = np.array([self.r0[m] for m in self.act_idx[:self.nr]] + [self.off0[nd, ax] for nd, ax in self.axes], float)
        lo = np.array([R_MIN] * self.nr + [-b] * nx, float)
        hi = np.array([R_MAX] * self.nr + [b] * nx, float)
        self.lo, self.hi = np.minimum(lo, self.x0), np.maximum(hi, self.x0)      # box holds the start, nothing clipped
        self.quant = np.array([Q_R] * self.nr + [Q_OFF] * nx, float)
        tq, ta, ts, tx = [], [], [], []
        for q, (nd, ax) in enumerate(self.axes):
            for a in range(na):
                if self.mem[a, 1] == nd:
                    s = 1.0
                elif self.mem[a, 0] == nd:
                    s = -1.0
                else:
                    continue
                tq.append(self.nr + q); ta.append(a); ts.append(s); tx.append(ax)
        self.tq, self.ta, self.tx = np.array(tq, int), np.array(ta, int), np.array(tx, int)
        self.ts = np.array(ts, float)
        self.m = 2 * na + int(self.fnodes.size)
        self.calls = self.fails = 0

    def arrays(self, x):
        r, off = self.r0.copy(), self.off0.copy()
        if self.nr:
            r[self.act_idx] = x[:self.nr]
        for q, (nd, ax) in enumerate(self.axes):
            off[nd, ax] = x[self.nr + q]
        return r, off

    def design(self, x, template):
        d = json.loads(json.dumps(template))
        if self.nr:
            for a, m in enumerate(self.act_idx):
                d["r"][int(m)] = float(x[a])
        for q, (j, ax) in enumerate(self.jax):
            d["offset"][j][ax] = float(x[self.nr + q])
        return d

    def eval(self, x, want_grad=True):
        F, geo = self.F, self.geo
        x = np.asarray(x, float)
        r, off = self.arrays(x)
        self.calls += 1
        sol = F._analyse(geo, r, self.act, self.mat, off)
        if sol["mech"]:
            self.fails += 1
            return None
        uf, u, N = F._response(geo, sol, 1.0, 0.0)
        fy, fb, comp = F._member_fos(sol, N)
        dn = np.sqrt((u * u).sum(axis=1))
        if not np.all(np.isfinite(N)) or not np.all(np.isfinite(dn)) or float(dn.max()) > 0.1 * self.span:
            self.fails += 1
            return None
        A, I, L, E, sy, k = sol["A"], sol["I"], sol["L"], sol["E"], sol["sy"], sol["k"]
        gy = self.fos_y * np.abs(N) / (sy * A) - 1.0
        Qb = self.fos_b / (math.pi ** 2 * E * I)
        gb = -Qb * N * L * L - 1.0
        dnf = dn[self.fnodes]
        gd = dnf / self.dlim - 1.0
        ok = np.concatenate([fy >= self.fos_y, (~comp) | (fb >= self.fos_b), dnf * 1e3 <= self.dlim * 1e3])
        graw = np.concatenate([gy, gb, gd])
        g = np.where(ok, np.minimum(graw, 0.0), np.maximum(graw, TINY))       # sign as the family judges it
        out = {"f": float(sol["mass"]), "g": g, "graw": graw, "feasible": bool(ok.all())}
        if not want_grad:
            return out
        from scipy.linalg import cho_solve
        n, na, nf, nr = self.n, self.na, self.nf, self.nr
        B, c = sol["B"], sol["c"]
        e = B @ uf
        W = np.zeros((na, n)); G = np.zeros((nf, n)); dL = np.zeros((na, n))
        ar = np.arange(nr)
        if nr:
            W[ar, ar] = 2.0 * N / x[:nr]
        if self.tq.size:
            a, q, s, ax = self.ta, self.tq, self.ts, self.tx
            T = np.arange(a.size)
            ca, La = c[a], L[a]
            cax = ca[T, ax]
            dl = s * cax
            eye = np.zeros((a.size, 3)); eye[T, ax] = 1.0
            dc = s[:, None] * (eye - ca * cax[:, None]) / La[:, None]
            dk = -k[a] * dl / La
            du = u[self.mem[a, 1]] - u[self.mem[a, 0]]
            W[a, q] = dk * e[a] + k[a] * (dc * du).sum(axis=1)
            dL[a, q] = dl
            qq = np.broadcast_to(q[:, None], (a.size, 3))
            for end, sg in ((1, 1.0), (0, -1.0)):
                dof = self.fmap[3 * self.mem[a, end][:, None] + np.arange(3)[None, :]]
                msk = dof >= 0
                np.add.at(G, (dof[msk], qq[msk]), (sg * N[a][:, None] * dc)[msk])
        dU = cho_solve((sol["Lc"], True), -(B.T @ W + G))
        dN = W + k[:, None] * (B @ dU)
        rhoA = F.RHO_TAB[sol["mt"]] * A
        df = (rhoA[:, None] * dL).sum(axis=0)
        if nr:
            df[:nr] += 2.0 * rhoA * L / x[:nr]
        Jy = (self.fos_y / (sy * A) * np.sign(N))[:, None] * dN
        Jb = -(Qb * L * L)[:, None] * dN - (2.0 * Qb * N * L)[:, None] * dL
        if nr:
            Jy[ar, ar] -= 2.0 * (gy + 1.0) / x[:nr]
            Jb[ar, ar] -= 4.0 * (gb + 1.0) / x[:nr]
        dUf = np.zeros((self.free.size, n))
        dUf[self.free] = dU
        dUf = dUf.reshape(-1, 3, n)[self.fnodes]
        Jd = (u[self.fnodes][:, :, None] * dUf).sum(axis=1) / (np.maximum(dnf, 1e-300) * self.dlim)[:, None]
        out.update({"df": df, "J": np.vstack([Jy, Jb, Jd]), "graw": graw})
        return out


def config_key(design):
    inst = [int(v) for v in design["installed"]]
    mats = [m if i else "-" for m, i in zip(design["mat"], inst)]
    return hashlib.sha1(json.dumps([inst, mats]).encode()).hexdigest()[:16]


def criticality(M, v, x):
    """First-order mass decrease the linearised constraints leave within one last-digit move per coordinate,
    as a share of the decrease the same box gives with no constraint (0 = first-order stationary)."""
    from scipy.optimize import linprog
    dlo, dhi = np.maximum(-M.quant, M.lo - x), np.minimum(M.quant, M.hi - x)
    free = float(np.maximum(-v["df"] * dlo, -v["df"] * dhi).sum())
    sol = linprog(v["df"], A_ub=v["J"], b_ub=-v["g"], bounds=list(zip(dlo, dhi)), method="highs")
    if sol.status != 0 or free <= 0.0:
        return None, None
    return float(-sol.fun), float(-sol.fun / free)


def finish(rec, design, mode):
    import nlopt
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
    cache = {"k": M.x0.tobytes(), "v": v0}
    best = {"f": v0["f"], "x": M.x0.copy()}
    hist = [[1, v0["f"]]]

    def ev(x):
        key = x.tobytes()
        if cache["k"] != key:
            cache["k"], cache["v"] = key, M.eval(x, True)
            v = cache["v"]
            if v is not None and v["feasible"] and v["f"] < best["f"]:
                best["f"], best["x"] = v["f"], np.array(x)
                hist.append([M.calls, v["f"]])
        return cache["v"]

    def fobj(x, grad):
        v = ev(x)
        if v is None:
            if grad.size:
                grad[:] = 0.0
            return BIG
        if grad.size:
            grad[:] = v["df"]
        return v["f"]

    def fcon(result, x, grad):
        v = ev(x)
        if v is None:
            result[:] = BIG
            if grad.size:
                grad[:] = 0.0
            return
        result[:] = v["g"]
        if grad.size:
            grad[:] = v["J"]

    opt = nlopt.opt(getattr(nlopt, os.environ.get("FIN_ALG", "LD_MMA")), M.n)
    opt.set_lower_bounds(M.lo)
    opt.set_upper_bounds(M.hi)
    opt.set_min_objective(fobj)
    opt.add_inequality_mconstraint(fcon, np.zeros(M.m))
    opt.set_xtol_abs(0.5 * M.quant)
    if os.environ.get("FIN_MAXTIME"):
        opt.set_maxtime(float(os.environ["FIN_MAXTIME"]))
    opt.set_param("verbosity", 1)
    if os.environ.get("FIN_DUAL"):
        opt.set_param("dual_algorithm", getattr(nlopt, os.environ["FIN_DUAL"]))
    libc = ctypes.CDLL(None)
    sys.stdout.flush()
    fd = os.dup(1)
    tf = tempfile.TemporaryFile()
    os.dup2(tf.fileno(), 1)
    err = None
    try:
        opt.optimize(M.x0.copy())
    except Exception as e:
        err = "%s: %s" % (type(e).__name__, str(e)[:120])
    finally:
        libc.fflush(None)
        os.dup2(fd, 1)
        os.close(fd)
    tf.seek(0)
    txt = tf.read().decode(errors="replace")
    tf.close()
    code = opt.last_optimize_result()
    xe = best["x"]
    de = M.design(xe, design)
    re_ = env.solve(de)
    ve = M.eval(xe, True)
    step = np.abs(xe - M.x0)
    stops = {1: "success", 2: "stopval", 3: "ftol", 4: "converged (step below the design format)", 5: "maxeval",
             6: "maxtime", -1: "failure", -2: "invalid args", -3: "out of memory", -4: "roundoff limited",
             -5: "forced stop"}
    out.update({"stop": stops.get(code, str(code)), "nlopt_code": int(code), "error": err,
                "outer": txt.count("MMA outer iteration"), "inner": txt.count("MMA inner iteration"),
                "evals": int(M.calls) - 1, "failed_evals": int(M.fails),
                "end": {"objective": re_.objective, "feasible": bool(re_.feasible), "failure": re_.failure,
                        "model_objective": best["f"]},
                "end_criticality": criticality(M, ve, xe) if ve is not None else None,
                "moved": {"radii_max_rel": float((step[:M.nr] / M.x0[:M.nr]).max()) if M.nr else 0.0,
                          "offsets_max_m": float(step[M.nr:].max()) if M.n > M.nr else 0.0,
                          "coords_over_one_digit": int((step > M.quant).sum())},
                "hist": hist if len(hist) <= 400 else hist[::max(1, len(hist) // 400)] + [hist[-1]],
                "end_x": [float(t) for t in xe], "wall_s": time.perf_counter() - t0,
                "cpu_s": time.process_time() - c0})
    if os.environ.get("FIN_KEEP_LOG"):
        out["log_head"] = txt[:3000]
    return out


def work(arg):
    rec, key, design, path, mode, meta = arg
    if os.path.exists(path):
        return None
    try:
        out = finish(rec, design, mode)
    except Exception as e:
        import traceback
        out = {"error": "%s: %s" % (type(e).__name__, str(e)[:300]), "tb": traceback.format_exc(limit=5)[-1500:]}
    out.update({"problem_id": rec["problem_id"], "key": key})
    out.update(meta)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp%d" % os.getpid()
    json.dump(out, open(tmp, "w"))
    os.replace(tmp, path)
    return {k: out.get(k) for k in ("problem_id", "key", "stop", "outer", "evals", "wall_s", "error")} | {
        "start": (out.get("start") or {}).get("objective"), "end": (out.get("end") or {}).get("objective"),
        "end_feasible": (out.get("end") or {}).get("feasible"), "slsqp": (meta.get("slsqp") or {}).get("end")}


def tasks_of(pack_dir, out_dir, mode):
    tasks = []
    for fn in sorted(glob.glob(os.path.join(pack_dir, "*.json"))):
        p = json.load(open(fn))
        rec = p["rec"]
        pid = rec["problem_id"]
        extra = [("old_better", rec["witnesses_superseded"]["better"]["design"]),
                 ("best_known", rec["witnesses_private"]["better"]["design"])]
        for key, d in extra:
            tasks.append((rec, key, d, os.path.join(out_dir, mode, pid, key + ".json"), mode, {"kind": key}))
        for s in p["starts"]:
            tasks.append((rec, s["key"], s["design"], os.path.join(out_dir, mode, pid, s["key"] + ".json"), mode,
                          {"kind": "handoff", "slsqp": s["slsqp"], "arms": s["arms"], "logged_start": s["start"]}))
    return tasks


def check(pack_dir):
    from dopt.families import load_env
    for fn in sorted(glob.glob(os.path.join(pack_dir, "*.json"))):
        p = json.load(open(fn))
        rec = p["rec"]
        env = load_env(rec)
        d = next(s["design"] for s in p["starts"] if s["start"]["feasible"])
        M = Model(env, d, "all")
        t = time.perf_counter()
        v = M.eval(M.x0, True)
        tg = time.perf_counter() - t
        t = time.perf_counter()
        for _ in range(20):
            M.eval(M.x0, False)
        ts = (time.perf_counter() - t) / 20
        t = time.perf_counter()
        for _ in range(20):
            env.solve(d)
        te = (time.perf_counter() - t) / 20
        rng = np.random.default_rng(0)
        h = 1e-6 * np.maximum(np.abs(M.x0), 1e-3)
        Jn = np.zeros((M.m, M.n)); dfn = np.zeros(M.n)
        for j in range(M.n):
            xp, xm = M.x0.copy(), M.x0.copy()
            xp[j] += h[j]; xm[j] -= h[j]
            vp, vm = M.eval(xp, True), M.eval(xm, True)
            dfn[j] = (vp["f"] - vm["f"]) / (2 * h[j])
            Jn[:, j] = (vp["graw"] - vm["graw"]) / (2 * h[j])
        sc = np.abs(Jn).max(axis=1, keepdims=True) + 1e-30
        res = env.solve(d)
        print(rec["problem_id"], "n", M.n, "m", M.m, "nf", M.nf, "mass model/env", v["f"], res.objective,
              "feasible model/env", v["feasible"], res.feasible,
              "df max rel err %.2e" % (np.abs(v["df"] - dfn).max() / np.abs(dfn).max()),
              "J max err / row max %.2e" % (np.abs(v["J"] - Jn) / sc).max(),
              "ms: env.solve %.3f, model value %.3f, value+gradient %.3f" % (1e3 * te, 1e3 * ts, 1e3 * tg), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(sys.argv[2])
        sys.exit(0)
    pack_dir, out_dir, mode = sys.argv[2:5]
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
