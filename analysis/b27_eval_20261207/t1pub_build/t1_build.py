"""T1pub records: design0, ordinary (v4 T1 rule), better (best stored design not resting on an EQ5 4.5 reading).

usage: python t1_build.py OUT_DIR SPLIT [NPROC]     SPLIT = heldout | train

better: candidates = the stored calls of the circuit on the solver of record (designer episode, obj/logs/<amp>.jsonl,
  phase 'episode'; SLSQP finish, obj/finish/<amp>_slsqp.jsonl) that are feasible and whose 351-401 us output
  peak-to-peak is below 1e-3 mV (the definition of the stored episode and finished bests). Highest first, the first
  candidate that re-solves feasible and rests on neither reading of EQ5 section 4.5 is the label:
  (a) gain plateau / hover near 0 dB around the crossing: at f_c/10, f_c/3 or 1.5 f_c the open-loop gain is nearer
      0 dB than the single-pole value there (20, 9.54, -3.52 dB), i.e. below 10 dB, below 4.77 dB or above -1.76 dB
      (obj/ac_cross.py's reading of a re-solve);
  (b) PM step: one finite-difference step of the finisher (H = 0.01 in its log-box coordinates, each continuous
      variable once, finish.py _fd) moves PM by more than 45 deg, the width of the Eq. 5 PM band: either a stored FD
      batch the candidate belongs to (as base or probe) has such a step, or the probes around the candidate do (read
      from the stored log where it was a batch base, otherwise solved).
ordinary (v4 T1 rule, dopt/families/t1_analog/env.py _make): the released sizing plus 40 sizings log-uniform within
  x/3..x3 of it (L within x/sqrt3..xsqrt3), clipped to the box, 4 significant figures, integers rounded; if none is
  feasible, 40 more within x/2..x2 with every capacitor x2..x10; the best feasible one (Eq. 5, FOML + FOMS)."""
import hashlib, json, math, os, sys, time
import multiprocessing as mp
from multiprocessing import Pool
W = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(W, "repo"))
os.environ.setdefault("AGF_TMP", "/tmp")
import numpy as np
from dopt.families.t1pub_analog import env as M

OBJ = os.path.join(M.AGFEAS, "obj")
SP = (20.0, 20 * math.log10(3.0), -20 * math.log10(1.5))   # single-pole gain at f_c/10, f_c/3, 1.5 f_c
H = 0.01                                                     # finish.py FD step in x
PM_BAND = 90.0 - 45.0


TASKLOG = None
STALL_S = 600          # 2.4 x the longest stored call (250 s wall, Qu2017_AZC finish)


def _call(a):
    fn, i, arg = a
    pid = os.getpid()
    with open(TASKLOG, "a") as fh:
        fh.write("start %s %d %d %s\n" % (fn.__name__, i, pid, str(arg[0])))
    r = fn(arg)
    with open(TASKLOG, "a") as fh:
        fh.write("end %s %d %d\n" % (fn.__name__, i, pid))
    return i, r


def rmap(fn, args, nproc):
    """Pool map that survives a lost task: results by index; tasks missing after STALL_S without any result are
    logged and re-run in a fresh pool (at most 3 attempts)."""
    res, todo = [None] * len(args), list(range(len(args)))
    for attempt in range(3):
        if not todo:
            break
        got = set()
        pool = Pool(nproc, maxtasksperchild=4)
        it = pool.imap_unordered(_call, [(fn, i, args[i]) for i in todo], chunksize=1)
        while len(got) < len(todo):
            try:
                i, r = it.next(timeout=STALL_S)
            except mp.TimeoutError:
                print("STALL %s attempt %d: %d of %d tasks without result: %s" % (
                    fn.__name__, attempt, len(todo) - len(got), len(todo),
                    [(k, str(args[k][0])) for k in todo if k not in got][:8]), flush=True)
                break
            res[i] = r
            got.add(i)
        pool.terminate()
        pool.join()
        todo = [k for k in todo if k not in got]
    if todo:
        raise RuntimeError("%s: %d tasks lost three times" % (fn.__name__, len(todo)))
    print("%s %s: %d tasks done" % (time.strftime("%H:%M:%S"), fn.__name__, len(args)), flush=True)
    return res


def pkey(P):
    return tuple(sorted((k, float("%.9g" % v)) for k, v in P.items()))


def stored(amp):
    out, cpu = [], {"episode": [], "finish": []}
    for line in open(os.path.join(OBJ, "logs", amp + ".jsonl")):
        r = json.loads(line)
        if r.get("phase") != "episode":
            continue
        cpu["episode"].append(float(r.get("cpu_s") or 0))
        if r.get("feasible") and (r["metrics"].get("ptp_351_401us_mV") or 0) < 1e-3 and r.get("objective"):
            out.append((float(r["objective"]), r["params"], "episode line %d" % r["line"]))
    fn = os.path.join(OBJ, "finish", amp + "_slsqp.jsonl")
    fin = [json.loads(l) for l in open(fn)] if os.path.exists(fn) else []
    for r in fin:
        cpu["finish"].append(float(r.get("cpu_s") or 0))
        if r.get("feasible") and (r["metrics"].get("ptp_351_401us_mV") or 0) < 1e-3 and r.get("objective"):
            out.append((float(r["objective"]), r["params"], "finish call %d (%s)" % (r["call"], r["phase"])))
    seen, cands = set(), []
    for c in sorted(out, key=lambda t: -t[0]):
        k = pkey(c[1])
        if k not in seen:
            seen.add(k)
            cands.append(c)
    return cands, fin, cpu


def pm_steps(fin):
    """params key -> largest |dPM| over the stored FD batches it belongs to (as base or probe); keys of batch bases."""
    step, bases = {}, set()
    calls = [r for r in fin if r.get("x") is not None]
    by_iter = {}
    for r in calls:
        if r["phase"] == "fd":
            by_iter.setdefault(r["iter"], []).append(r)
    for it, probes in by_iter.items():
        X = np.array([p["x"] for p in probes], float)
        xb = np.median(X, axis=0)
        base = None
        for r in calls:
            if r["phase"] != "fd" and r["call"] < probes[0]["call"] and np.allclose(r["x"], xb, atol=1e-12):
                base = r
        if base is None:
            continue
        pb = base["metrics"].get("pm_deg")
        d = [abs(p["metrics"]["pm_deg"] - pb) for p in probes
             if pb is not None and p["metrics"].get("pm_deg") is not None]
        mx = max(d) if d else 0.0
        for r in [base] + probes:       # the base and every probe of the batch carry its largest step
            k = pkey(r["params"])
            step[k] = max(step.get(k, 0.0), mx)
            if r is base:
                bases.add(k)
    return step, bases


def shape_of(args):
    amp, P = args
    M.sor()
    import ac_cross as AX          # captures the AC deck of the solve
    S = M.sor()
    A = S.E.load_amp(amp)
    AX.CAP.clear()
    r = S.solve(A, P, M.CIRCUITS[amp])
    ac = AX.CAP.get("ac")
    cr = AX.crossings(ac[:, 0], ac[:, 1], ac[:, 2]) if ac is not None else None
    sh = AX.shape(ac[:, 0], ac[:, 1], ac[:, 2], cr[0]["f_MHz"] * 1e6) if cr else None
    return {"objective": r["objective"], "feasible": r["feasible"], "shape": sh, "pm_deg": r["metrics"].get("pm_deg"),
            "ptp": r["metrics"].get("ptp_351_401us_mV"), "cpu_s": r.get("cpu_s")}


def fd_probes(amp, P):
    """finish.py _fd around P: continuous variables in log-box x, x_i + H (x_i - H at the upper edge)."""
    E = M.sor().E
    A = E.load_amp(amp)
    cont = sorted(k for k, kd in A["kinds"].items() if kd != "M")
    lo = np.array([E.BOX[A["kinds"][k]][0] for k in cont])
    hi = np.array([E.BOX[A["kinds"][k]][1] for k in cont])
    x = np.clip(np.log(np.array([P[k] for k in cont]) / lo) / np.log(hi / lo), 0, 1)
    out = []
    for i in range(len(x)):
        xi = x.copy()
        xi[i] = xi[i] + H if xi[i] + H <= 1 else xi[i] - H
        Q = dict(P)
        Q.update({k: float(v) for k, v in zip(cont, lo * np.exp(xi * np.log(hi / lo)))})
        out.append(Q)
    return out


def pm_of(args):
    amp, P = args
    S = M.sor()
    r = S.solve(S.E.load_amp(amp), P, M.CIRCUITS[amp])
    return r["metrics"].get("pm_deg")


def plateau(sh):
    if not sh:
        return "no 0 dB crossing"
    g = (sh["g_fc_over_10_dB"], sh["g_fc_over_3_dB"], sh["g_1p5fc_dB"])
    why = ["%s %.3g dB" % (n, v) for n, v, s in zip(("f_c/10", "f_c/3", "1.5 f_c"), g, SP) if abs(v) < abs(v - s)]
    return ", ".join(why) or None


def ordinary_pool(amp, env, d0):
    rng = np.random.default_rng(int(hashlib.sha256(("T1pub|ordinary|" + amp).encode()).hexdigest()[:8], 16))

    def clip(p, v):
        k = env.kind[p]
        lo, hi = M.BOX[k]
        v = min(max(v, lo), hi)
        return int(min(max(int(round(v)), lo), hi)) if k == "M" else float("%.4g" % v)

    def pert(sig, capx=False):
        P = {}
        for p, v in d0["params"].items():
            s = sig * (0.5 if env.kind[p] == "L" else 1.0)
            nv = v * math.exp(rng.uniform(-s, s))
            if capx and env.kind[p] == "C":
                nv *= rng.uniform(2.0, 10.0)
            P[p] = clip(p, nv)
        return {"params": P}
    r1 = [d0] + [pert(math.log(3.0)) for _ in range(40)]
    r2 = [pert(math.log(2.0), True) for _ in range(40)]
    return r1, r2


def new_env(amp):
    env = M.PubAnalogEnv()
    env.load(M.static_problem("x", M.FAMILY, {"amp": amp, "CL_pF": M.CIRCUITS[amp]}, {}, M.OBJECTIVE, M.CONSTRAINTS))
    return env


def solve_design(args):
    amp, d = args
    r = new_env(amp).solve(d)
    return {"objective": r.objective, "feasible": r.feasible,
            "ptp": (r.diagnostics.get("native") or {}).get("metrics", {}).get("ptp_351_401us_mV"),
            "n_met": sum(1 for k in r.constraints if k.satisfied),
            "violated": [k.name for k in r.constraints if not k.satisfied], "failure": r.failure}


def build_record(args):
    idx, wit = args
    t = time.time()
    rec = M.make_problem(idx, witnesses=wit)
    rec["record_wall_s"] = round(time.time() - t, 1)
    return rec


def main(out, split, nproc):
    tab = M.split_table()
    amps = [a for a in M.ORDER if tab[a] == split]
    global TASKLOG
    TASKLOG = os.path.join(W, "logs", "tasks_%s_%s.log" % (split, time.strftime("%H%M")))
    info = {}
    for amp in amps:
        cands, fin, cpu = stored(amp)
        steps, bases = pm_steps(fin)
        info[amp] = {"cands": cands, "steps": steps, "bases": bases, "cpu": cpu, "walk": [], "probed": {}}
    depth = {a: 0 for a in amps}
    chosen = {}
    # ---- better: walk the stored candidates, highest first
    while len(chosen) < len(amps):
        batch = []
        for a in amps:
            if a in chosen:
                continue
            cs = info[a]["cands"][depth[a]: depth[a] + 16]
            if not cs:
                chosen[a] = None
                continue
            batch += [(a, depth[a] + i, c) for i, c in enumerate(cs)]
        if not batch:
            break
        res = rmap(shape_of, [(a, c[1]) for a, i, c in batch], nproc)
        pending = {}
        for (a, i, c), r in zip(batch, res):
            kk = pkey(c[1])
            st0 = info[a]["steps"].get(kk)
            if st0 is not None and st0 <= PM_BAND and kk not in info[a]["bases"]:
                st0 = None              # own probes still to read; the batch step is folded in after probing
            pending.setdefault(a, []).append([i, c, r, plateau(r["shape"]), st0])
        for a in pending:
            pending[a].sort(key=lambda t: t[0])
        # decide in rank order; probe the first undecided (a)-passing candidate of each circuit per round
        while True:
            need = []
            for a, lst in pending.items():
                if a in chosen:
                    continue
                for e in lst:
                    i, c, r, pa, st = e
                    if not r["feasible"] or pa is not None:
                        continue
                    if st is None:
                        need.append((a, e))
                        break
                    if st <= PM_BAND:
                        chosen[a] = (c, r)
                        break
            if not need:
                break
            jobs = [(a, Q) for a, e in need for Q in fd_probes(a, e[1][1])]
            pms = rmap(pm_of, jobs, nproc)
            k = 0
            for a, e in need:
                n = len(fd_probes(a, e[1][1]))
                pb = e[2]["pm_deg"]
                d = [abs(p - pb) for p in pms[k:k + n] if p is not None and pb is not None]
                e[4] = max([max(d) if d else 0.0, info[a]["steps"].get(pkey(e[1][1]), 0.0)])
                info[a]["probed"][e[1][2]] = {"n": n, "max_dpm": e[4]}
                k += n
        for a, lst in pending.items():
            for i, c, r, pa, st in lst:
                info[a]["walk"].append({"rank": i, "objective_logged": c[0], "source": c[2], "resolved": r["objective"],
                                        "feasible": r["feasible"], "plateau": pa,
                                        "pm_step": ("one FD step moves PM by %.3g deg" % st) if (st is not None and st > PM_BAND) else None,
                                        "max_fd_pm_step": st, "probed": c[2] in info[a]["probed"],
                                        "shape": r["shape"], "pm_deg": r["pm_deg"], "ptp": r["ptp"]})
            if a not in chosen:
                depth[a] += 16
    # ---- ordinary
    ordin, pools = {}, {}
    for amp in amps:
        env = new_env(amp)
        d0, _ = env.released_design()
        pools[amp] = ordinary_pool(amp, env, d0)
    res1 = rmap(solve_design, [(a, d) for a in amps for d in pools[a][0]], nproc)
    k = 0
    for a in amps:
        n = len(pools[a][0])
        ordin[a] = {"round1": list(zip(pools[a][0], res1[k:k + n]))}
        k += n
    need2 = [a for a in amps if not any(r["feasible"] for _, r in ordin[a]["round1"])]
    if need2:
        res2 = rmap(solve_design, [(a, d) for a in need2 for d in pools[a][1]], nproc)
        k = 0
        for a in need2:
            n = len(pools[a][1])
            ordin[a]["round2"] = list(zip(pools[a][1], res2[k:k + n]))
            k += n
    # ---- records
    wits, summary = [], {}
    for a in amps:
        allr = ordin[a]["round1"] + ordin[a].get("round2", [])
        feas = [(d, r) for d, r in allr if r["feasible"]]
        od = max(feas, key=lambda t: t[1]["objective"]) if feas else None
        env = new_env(a)
        w = {}
        if od is not None:
            w["ordinary"] = (od[0], "v4 T1 rule (v4.1 keeps v4's ordinary): best feasible of the released sizing and 40 "
                             "sizings log-uniform within x/3..x3 of it (L x/sqrt3..xsqrt3), clipped to the Eq. 7 box%s" % (
                                 "; with 40 more within x/2..x2 and capacitors x2..x10" if "round2" in ordin[a] else ""))
        ch = chosen.get(a)
        n_skip = 0
        if ch is not None:
            c, r = ch
            n_skip = sum(1 for s in info[a]["walk"] if s["objective_logged"] > c[0] + 1e-9)
            w["better"] = (env.design_from_net(c[1]),
                           "best stored design on the solver of record (episode and finish calls, feasible, output "
                           "peak-to-peak 351-401 us < 1e-3 mV) not resting on an EQ5 4.5 reading: %s%s" % (
                               c[2], "; %d higher stored design(s) excluded" % n_skip if n_skip else ""))
        wits.append((M.ORDER.index(a), w))
        summary[a] = {"walk": info[a]["walk"], "chosen": None if ch is None else ch[0][2], "n_excluded": n_skip,
                      "probed": info[a]["probed"], "ordinary_n": len(allr), "ordinary_feasible": len(feas),
                      "ordinary_round2": "round2" in ordin[a],
                      "cpu_episode": info[a]["cpu"]["episode"], "cpu_finish": info[a]["cpu"]["finish"],
                      "ordinary_pool": [r for _, r in allr]}
    recs = rmap(build_record, wits, nproc)
    os.makedirs(out, exist_ok=True)
    tmp = os.path.join(out, split + ".jsonl.tmp")
    with open(tmp, "w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    os.replace(tmp, os.path.join(out, split + ".jsonl"))
    json.dump(summary, open(os.path.join(out, split + "_build.json"), "w"), indent=1, default=str)
    for r in recs:
        wp = r["witnesses_private"]
        print(r["problem_id"], r["split"], "d0", r["reading0"]["result"]["objective"], r["reading0"]["result"]["feasible"],
              "ord", (wp.get("ordinary") or {}).get("objective"), "better", (wp.get("better") or {}).get("objective"),
              (wp.get("better") or {}).get("feasible"), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 32)
