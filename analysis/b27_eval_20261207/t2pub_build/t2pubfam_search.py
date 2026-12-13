"""Searches on the T2 published problems: ref_search.py (T3 rebuild family) on t2pub.solve.

usage: python t2_search.py OUT_DIR START IDXS PROBLEM [PROBLEM ...]     env WORKERS, EVALS_PER_D (2500), ALGOS
  START  naca0012 | path to a JSON {problem: vector} (episode ends)
  IDXS   comma list of run indices, e.g. 0 or 0,1,2

Genes: the unit cube of the problem's published box. Budget EVALS_PER_D x D solver calls per run.
  de   scipy differential_evolution, library defaults (best1bin, dithered F in [0.5, 1), CR 0.7, Latin hypercube
       start, Lampinen's feasibility rule on the summed violation), population D (popsize 1); the start design is the
       library's x0 (it replaces one member of the first population); a new population is drawn if the library stops
       on a collapsed population before the budget is used.
  cma  pycma, default population 4 + 3 ln D, sigma0 0.18 of each range, Deb scalar (0.5 + atan(o/ref)/pi if
       feasible, 1 + violation if not); the first run starts at the start design, IPOP restarts (doubled population)
       start uniform in the box until the budget is used.
Violation = sum over constraints of min(10, max(0, -margin)), 10 for a missing value (unconverged point).
ref = |objective of the start| (1 if the start has none). Seed = sha256(problem|start|algo|idx).
Each run ends with t2_finish.finish from the run's best feasible design. Every call is logged (calls.jsonl).
Resumable: an existing OUT_DIR/<problem>/<start>_<algo>_<idx>.json is skipped.

Resume after preemption (v3): a run that finds its own calls.jsonl replays it. The algorithm is re-run from the same
seed and every call up to the end of the log is answered from the log instead of the solver, so the run continues
exactly where it stopped. Checks: each logged call written by v3 carries a hash of its genes, compared on replay; and
before the first live call (or at the budget) the last replayed converged design is solved again and its objective
must equal the logged one. A failed check discards the log and starts the run afresh. The finish is redone in full.
v3 logs the violation unrounded and flushes the log every 20 calls; progress.json carries the best design."""
import hashlib, json, math, os, resource, sys, time, traceback, warnings
import numpy as np
from multiprocessing import Pool
import t2pub_rec as T

EPD = int(os.environ.get("EVALS_PER_D", "2500"))
ALGOS = tuple(os.environ.get("ALGOS", "cma,de").split(","))
REPLAY = os.environ.get("REPLAY", "1") == "1"


class Budget(Exception):
    pass


class Restart(Exception):
    pass


def dump(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp%d" % os.getpid()
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def ghash(g):
    return hashlib.sha1(np.round(np.asarray(g, float), 12).tobytes()).hexdigest()[:12]


def read_log(path):
    """Complete leading lines of a calls log whose n run 1, 2, 3, ..."""
    lines, recs = [], []
    if not os.path.exists(path):
        return lines, recs
    with open(path) as fh:
        for line in fh:
            if not line.endswith("\n"):
                break
            try:
                d = json.loads(line)
            except Exception:
                break
            if d.get("n") != len(recs) + 1:
                break
            lines.append(line)
            recs.append(d)
    return lines, recs


def run(arg):
    pname, start_label, v_start, algo, idx, out_dir = arg
    base = os.path.join(out_dir, pname, "%s_%s_%02d" % (start_label, algo, idx))
    if os.path.exists(base + ".json"):
        return {"problem": pname, "start": start_label, "algo": algo, "idx": idx, "skipped": True}
    warnings.simplefilter("ignore")
    t0 = time.time()
    out = {"problem": pname, "start": start_label, "algo": algo, "idx": idx, "version": 3}
    try:
        prob = T.problems()[pname]
        D, lo, hi = prob.D, prob.lo, prob.hi
        mn = prob.sense == "min"
        sgn = 1.0 if mn else -1.0
        seed = int(hashlib.sha256(("%s|%s|%s|%d" % (pname, start_label, algo, idx)).encode()).hexdigest()[:8], 16)
        budget = EPD * D
        g_start = np.clip((np.asarray(v_start, float) - lo) / (hi - lo), 0.0, 1.0)
        out.update({"D": D, "seed": seed, "budget": budget, "npan": prob.npan_search,
                    "v_start": [float(q) for q in v_start]})
        r0 = T.solve(prob, np.asarray(v_start, float))
        ref = abs(r0["objective"]) if r0["objective"] else 1.0
        os.makedirs(os.path.dirname(base), exist_ok=True)
        calls_path, fprog = base + ".calls.jsonl", base + ".progress.json"
        lines, replay = read_log(calls_path) if REPLAY else ([], [])
        resume_notes = []
        for attempt in range(2):
            if attempt == 1:
                if os.path.exists(calls_path):
                    os.replace(calls_path, calls_path + ".discarded%d" % int(time.time()))
                lines, replay = [], []
            with open(calls_path + ".tmp", "w") as fh:
                fh.writelines(lines)
            os.replace(calls_path + ".tmp", calls_path)
            st = {"n": 0, "best": None, "nfeas": 0, "nconv": 0, "cpu": 0.0, "ref": ref, "checked": False,
                  "last_conv": None, "live": 0}
            trace = []
            flog = open(calls_path, "a")

            def check():
                st["checked"] = True
                if st["last_conv"] is None:
                    resume_notes.append({"replayed": len(replay), "check": "no converged call to check"})
                    return
                o_rec, v_rec = st["last_conv"]
                rr = T.solve(prob, np.asarray(v_rec, float))
                ok = rr["objective"] is not None and rr["objective"] == o_rec
                resume_notes.append({"replayed": len(replay), "check_objective": rr["objective"], "logged": o_rec,
                                     "ok": bool(ok)})
                if not ok:
                    raise Restart("end check: logged %r, solved %r" % (o_rec, rr["objective"]))

            def evaluate(g):
                if st["n"] >= budget:
                    raise Budget()
                g = np.clip(np.asarray(g, float), 0.0, 1.0)
                v = lo + g * (hi - lo)
                k = st["n"]
                if k < len(replay):
                    rec = replay[k]
                    if "h" in rec and rec["h"] != ghash(g):
                        raise Restart("gene hash differs at call %d" % (k + 1))
                    r = {"feasible": rec["f"], "objective": rec["o"], "violation": rec["V"], "cpu_s": rec["c"],
                         "converged": rec.get("cv", rec["o"] is not None), "passes": rec["p"]}
                    if r["objective"] is not None:
                        st["last_conv"] = (r["objective"], [float(q) for q in v])
                else:
                    if len(replay) and not st["checked"]:
                        check()
                    r = T.solve(prob, v)
                    st["live"] += 1
                    flog.write(json.dumps({"n": k + 1, "f": r["feasible"], "o": r["objective"], "V": r["violation"],
                                           "c": r["cpu_s"], "p": r["passes"], "cv": r["converged"],
                                           "h": ghash(g)}) + "\n")
                    if st["live"] % 20 == 0:
                        flog.flush()
                st["n"] += 1
                st["cpu"] += r["cpu_s"]
                st["nconv"] += int(r["converged"])
                if st["n"] % 200 == 0 and st["n"] > len(replay):
                    flog.flush()
                    dump(fprog, {"n": st["n"], "budget": budget, "nfeas": st["nfeas"], "nconv": st["nconv"],
                                 "solver_cpu_s": round(st["cpu"], 1), "best": st["best"][0] if st["best"] else None,
                                 "best_v": st["best"][1] if st["best"] else None, "replayed": len(replay),
                                 "wall_s": round(time.time() - t0, 1)})
                o = r["objective"]
                if r["feasible"]:
                    st["nfeas"] += 1
                    if st["best"] is None or (o < st["best"][0] if mn else o > st["best"][0]):
                        st["best"] = (float(o), [float(q) for q in v])
                        trace.append([st["n"], float(o)])
                    return True, float(o), 0.0
                return False, o, max(r["violation"], 1e-9)

            info = {}
            rng = np.random.default_rng(seed)
            try:
                try:
                    if algo == "de":
                        from scipy.optimize import differential_evolution, NonlinearConstraint
                        last = {}

                        def both(x):
                            k = np.asarray(x, float).tobytes()
                            if last.get("k") != k:
                                last["v"] = evaluate(np.asarray(x, float))
                                last["k"] = k
                            return last["v"]

                        def obj(x):
                            feas, o, V = both(x)
                            return sgn * o / ref if (o is not None and math.isfinite(o)) else 1.0e6

                        info["populations"] = []
                        first = True
                        while st["n"] < budget:
                            n0 = st["n"]
                            r = differential_evolution(obj, [(0.0, 1.0)] * D, strategy="best1bin", maxiter=EPD + 1,
                                                       popsize=1, tol=0.0, atol=0.0, mutation=(0.5, 1.0),
                                                       recombination=0.7, rng=rng, polish=False,
                                                       init="latinhypercube", updating="immediate",
                                                       x0=g_start if first else None,
                                                       constraints=NonlinearConstraint(lambda x: both(x)[2], -np.inf,
                                                                                       0.0))
                            first = False
                            info["populations"].append([n0, st["n"], str(r.message)[:60]])
                            if st["n"] == n0:
                                break
                    else:
                        import cma

                        def scalar(x):
                            feas, o, V = evaluate(np.asarray(x, float))
                            return 0.5 + math.atan(sgn * o / ref) / math.pi if feas else 1.0 + V

                        pop0 = 4 + int(3 * math.log(D))
                        info["restarts"] = []
                        k = 0
                        while st["n"] < budget:
                            n0 = st["n"]
                            x0 = g_start if k == 0 else rng.random(D)
                            opts = {"bounds": [[0.0] * D, [1.0] * D], "CMA_stds": [1.0] * D, "popsize": pop0 * 2 ** k,
                                    "seed": int(rng.integers(1, 2 ** 31 - 1)), "verbose": -9, "verb_log": 0}
                            es = cma.CMAEvolutionStrategy(list(map(float, x0)), 0.18, opts)
                            while not es.stop():
                                X = es.ask()
                                es.tell(X, [scalar(x) for x in X])
                            info["restarts"].append([n0, st["n"], pop0 * 2 ** k, sorted(es.stop().keys())])
                            k += 1
                            if st["n"] == n0:
                                break
                except Budget:
                    pass
                if len(replay) and not st["checked"]:
                    check()
            except Restart as e:
                flog.close()
                resume_notes.append({"restart": str(e)})
                continue
            flog.close()
            break
        out["resume"] = resume_notes
        out.update({"evals": st["n"], "feasible_evals": st["nfeas"], "converged_evals": st["nconv"],
                    "solver_cpu_s": round(st["cpu"], 1), "trace": trace, "info": info,
                    "search_objective": st["best"][0] if st["best"] else None,
                    "search_v": st["best"][1] if st["best"] else None, "search_wall_s": round(time.time() - t0, 1)})
        dump(base + ".search.json", out)
        out["end_objective"], out["end_v"] = out["search_objective"], out["search_v"]
        if out["search_v"] is not None and os.environ.get("FINISH", "1") == "1":
            import t2_finish as F
            open(base + ".finish_calls.jsonl", "w").close()
            fo = F.finish(prob, np.array(out["search_v"]), base + ".finish.json", log_calls=base + ".finish_calls.jsonl")
            out.update({"finish_stop": fo.get("stop"), "finish_calls": fo.get("calls"), "finish_error": fo.get("error"),
                        "finish_objective": fo.get("best_objective"), "finish_rounds": len(fo.get("rounds") or [])})
            if fo.get("best_objective") is not None and \
                    (fo["best_objective"] <= out["search_objective"] if mn else fo["best_objective"] >= out["search_objective"]):
                out["end_objective"], out["end_v"] = fo["best_objective"], fo["best_v"]
    except Exception as e:
        out["error"] = "%s: %s" % (type(e).__name__, str(e)[:300])
        out["tb"] = traceback.format_exc(limit=6)[-1500:]
    ru, rc = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    out["cpu_s"] = round(ru.ru_utime + ru.ru_stime + rc.ru_utime + rc.ru_stime, 1)
    out["wall_s"] = round(time.time() - t0, 1)
    dump(base + (".json" if "error" not in out else ".error.json"), out)
    return {k: out.get(k) for k in ("problem", "start", "algo", "idx", "evals", "feasible_evals", "search_objective",
                                    "end_objective", "finish_stop", "finish_calls", "cpu_s", "error", "resume")}


if __name__ == "__main__":
    out_dir, start, idxs = sys.argv[1], sys.argv[2], [int(q) for q in sys.argv[3].split(",")]
    names = sys.argv[4:]
    P = T.problems()
    starts = {}
    if start == "naca0012":
        for n in names:
            starts[n] = P[n].v0.tolist()
        label = "naca0012"
    else:
        starts = json.load(open(start))
        label = "episode"
    tasks = [(n, label, starts[n], a, i, out_dir) for n in names for a in ALGOS for i in idxs]
    tasks.sort(key=lambda t: -P[t[0]].D * (30 if t[0] == "P1" else 1))
    print("tasks", len(tasks), "evals per D", EPD, flush=True)
    t0, cpu = time.time(), 0.0
    with Pool(int(os.environ.get("WORKERS", "20")), maxtasksperchild=1) as pool:
        for k, r in enumerate(pool.imap_unordered(run, tasks, chunksize=1)):
            cpu += r.get("cpu_s") or 0.0
            print(k + 1, len(tasks), json.dumps(r), flush=True)
    print("DONE wall_h", round((time.time() - t0) / 3600, 2), "cpu_h", round(cpu / 3600, 1), flush=True)
