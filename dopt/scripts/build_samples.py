"""Generate sample problems for one family and measure the per-call solve time.

    python -m dopt.scripts.build_samples --family T3 --n 20 --workers 20 --out DIR

Writes DIR/problems.jsonl (full problem records, witnesses included),
DIR/calls.jsonl (one row per timed solver call) and DIR/summary.json.
Timed calls per problem: design0, both witnesses, and a few native edits of
design0 (single verbs and one bundle) applied through env.apply().
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from dopt.families import ALIASES, load_env, make_problem  # noqa: E402
from dopt.parse import parse_action  # noqa: E402


def sample_actions(rec: dict, env, rng) -> list:
    fam = rec["family"]
    d0 = rec["design0"]
    acts = []
    if fam == "T1_analog":
        devs = env.free_devices()
        a = devs[int(rng.integers(len(devs)))]
        dv = env.topo.devices[a]
        acts.append("SET_W(%s, %.3f)" % (a, min(100, max(0.42, d0["params"][dv.W] * 1.3))))
        acts.append("SET_L(%s, %.3f)" % (a, min(20, max(0.15, d0["params"][dv.L] * 0.8))))
        if env.topo.bias:
            n, (p, u) = next(iter(env.topo.bias.items()))
            v = d0["params"][p]
            acts.append("SET_BIAS(%s, %.4g)" % (n, v * 1.2 if u == "uA" else min(v + 0.02, env.cond["VDD"])))
        b = devs[int(rng.integers(len(devs)))]
        acts.append("BUNDLE[SET_W(%s, %.3f); SET_M(%s, %d)]" % (
            b, min(100, max(0.42, d0["params"][env.topo.devices[b].W] * 0.8)), b,
            max(1, int(d0["params"][env.topo.devices[b].M]) + 1)))
    elif fam == "T2_airfoil":
        acts += ["MOVE_CP(upper, %d, %.4f)" % (int(rng.integers(1, 6)), rng.uniform(-0.008, 0.008)),
                 "SET_THICKNESS(%.3f)" % rng.uniform(0.9, 1.1),
                 "SET_CAMBER(%.3f, %.2f)" % (rng.uniform(0.0, 0.05), rng.uniform(0.3, 0.5)),
                 "BUNDLE[SET_LE_RADIUS(%.4f); MOVE_CP(lower, 2, %.4f)]" % (rng.uniform(0.006, 0.015),
                                                                          rng.uniform(-0.005, 0.005))]
    elif fam == "T3_frame":
        M = env.M
        inst = [m for m in range(M) if d0["installed"][m]]
        opt = [m for m in range(M) if not d0["installed"][m]]
        m = inst[int(rng.integers(len(inst)))]
        acts.append("SET_RADIUS(%d, %.5f)" % (m, min(0.12, d0["r"][m] * 1.2)))
        acts.append("SET_MATERIAL(%d, Ti6Al4V)" % m)
        if opt:
            acts.append("INSTALL_MEMBER(%d)" % opt[int(rng.integers(len(opt)))])
        j = int(rng.integers(len(env.joints)))
        nd = env.joints[j]
        ax = next(a for a in range(3) if not env.geo["locked"][nd, a])
        acts.append("BUNDLE[MOVE_JOINT(%d, %s, %.4f); SET_RADIUS(%d, %.5f)]" % (
            M + j, "xyz"[ax], float(env.geo["off_step"]), m, min(0.12, d0["r"][m] * 1.1)))
    elif fam == "T4_thermal":
        mov = [n for n, c in env.comps.items() if not c.get("fixed")]
        n = mov[int(rng.integers(len(mov)))]
        x, y, _ = d0["components"][n]
        acts.append("PLACE(%s, %.1f, %.1f)" % (n, x + rng.uniform(-6, 6), y + rng.uniform(-6, 6)))
        acts.append("ADD_SPREADER(%s, Cu, 0.5)" % env.regions[int(rng.integers(len(env.regions)))])
        s = next(iter(env.sinks))
        z = env.sp["sink_zone_mm"]
        acts.append("MOVE_SINK(%s, %.1f, %.1f)" % (s, 0.5 * (z[0] + z[2]), 0.5 * (z[1] + z[3])))
        acts.append("BUNDLE[ADD_SPREADER(A1, PGS, 0.07); ADD_SPREADER(B2, PGS, 0.07); SET_REGION_K(C2, %.1f)]"
                    % (env.k_max() * 0.8))
    return acts


def one(args):
    family, index, split = args
    t0 = time.perf_counter()
    try:
        rec = make_problem(family, index, split=split)
    except Exception as e:
        return {"index": index, "error": "%s: %s" % (type(e).__name__, e), "tb": traceback.format_exc()}
    t_gen = time.perf_counter() - t0
    env = load_env(rec)
    calls = []
    rng = np.random.default_rng(index + 7)
    assert env.key(rec["design0"]) == rec["design0_key"], "design key changed on reload"
    todo = [("design0", rec["design0"])]
    for w in ("ordinary", "better"):
        if w in rec["witnesses_private"]:
            todo.append(("witness_" + w, rec["witnesses_private"][w]["design"]))
    applied = []
    n_legal = len(env.legal_edits(rec["design0"], rng))
    for a in sample_actions(rec, env, rng):
        act = parse_action(a, env.grammar())
        if isinstance(act, tuple):
            act, why = act
        else:
            why = None
        if act is None:
            applied.append({"action": a, "refused": "parse: %s" % why})
            continue
        d, why = env.apply(rec["design0"], act)
        applied.append({"action": a, "refused": why})
        if d is not None:
            todo.append(("edit " + a, d))
    for what, d in todo:
        r = env.solve(d)
        calls.append({"problem_id": rec["problem_id"], "family": rec["family"], "what": what,
                      "seconds": r.solver_seconds, "feasible": r.feasible,
                      "objective": r.objective, "failure": r.failure})
    rec["sample_edits"] = applied
    rec["generation_seconds"] = t_gen
    rec["n_legal_edits_design0"] = n_legal
    return {"index": index, "record": rec, "calls": calls}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fam = ALIASES.get(a.family, a.family)
    os.makedirs(a.out, exist_ok=True)
    jobs = [(fam, i, a.split) for i in range(a.start, a.start + a.n)]
    t0 = time.perf_counter()
    with Pool(a.workers) as pool:
        res = pool.map(one, jobs, chunksize=1)
    res.sort(key=lambda r: r["index"])
    recs = [r["record"] for r in res if "record" in r]
    calls = [c for r in res for c in r.get("calls", [])]
    errs = [{"index": r["index"], "error": r["error"], "tb": r["tb"]} for r in res if "error" in r]
    with open(os.path.join(a.out, "problems.jsonl"), "w") as fh:
        for rec in recs:
            fh.write(json.dumps(rec) + "\n")
    with open(os.path.join(a.out, "calls.jsonl"), "w") as fh:
        for c in calls:
            fh.write(json.dumps(c) + "\n")
    ts = np.array([c["seconds"] for c in calls]) if calls else np.zeros(1)
    summ = {
        "family": fam, "n_requested": a.n, "n_ok": len(recs), "errors": errs,
        "wall_seconds": time.perf_counter() - t0, "workers": a.workers,
        "solve_seconds": {"n_calls": len(calls), "mean": float(ts.mean()), "median": float(np.median(ts)),
                          "p90": float(np.percentile(ts, 90)), "max": float(ts.max()),
                          "min": float(ts.min())},
        "generation_seconds_mean": float(np.mean([r["generation_seconds"] for r in recs])) if recs else None,
        "problems": [{
            "problem_id": r["problem_id"], "start": r.get("start"), "group_id": r["group_id"],
            "design0_feasible": r["reading0"]["result"]["feasible"],
            "design0_objective": r["reading0"]["result"]["objective"],
            "design0_worst_margin": min([c["margin"] for c in r["reading0"]["result"]["constraints"]] or [None]),
            "n_legal_edits_design0": r["n_legal_edits_design0"],
            "ordinary": r["witnesses_private"].get("ordinary", {}).get("objective"),
            "ordinary_feasible": r["witnesses_private"].get("ordinary", {}).get("feasible"),
            "better": r["witnesses_private"].get("better", {}).get("objective"),
            "better_feasible": r["witnesses_private"].get("better", {}).get("feasible"),
            "refused_sample_edits": sum(1 for e in r["sample_edits"] if e["refused"]),
        } for r in recs],
    }
    with open(os.path.join(a.out, "summary.json"), "w") as fh:
        json.dump(summ, fh, indent=1)
    print(json.dumps({k: summ[k] for k in ("family", "n_ok", "wall_seconds", "solve_seconds",
                                            "generation_seconds_mean")}, indent=1))
    for e in errs:
        print("ERROR", e["index"], e["error"])
        print(e["tb"])
    for p in summ["problems"]:
        print(p)
    sys.exit(0 if not errs else 1)


if __name__ == "__main__":
    main()
