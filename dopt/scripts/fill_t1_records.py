"""Fill the W1 T1 records (reading0, prior_evals, witnesses, budget) on their own benches.

    python -m dopt.scripts.fill_t1_records --in T1.jsonl.gz --out T1_filled.jsonl.gz \
        --sources slic,loadbench --workers 20

Rules (fixed for the whole T1 family):
- design0 becomes the env's design ({"params": ...} in verb units); the source's own design is kept in
  spec.source_design0.
- Pool: every distinct design of a group (each record's design0 plus archive witness designs) is
  solved once on the record's bench; records of a group share the bench, so a pool reading is
  rescored (not re-solved) under each record's constraints.
- reading0: design0's reading.
- sweep and coverage search (sources in SWEEP_N / COVER_N, i.e. SLIC, whose goals sit near the best
  known designs and which ships no reference solution): the group pool gains SWEEP_N designs, half
  log-uniform x/4..x4 around the records' starts, half x/2..x2 around the 50 pool designs that meet
  the most of the group's goals; then, for each goal no pool design meets, a (1+4)-ES on log-sizes
  from the least-violating pool design (COVER_ES calls), up to COVER_N calls per group.
- witnesses: the archive's pair (LOADBench) when both are feasible on this bench; otherwise from
  the pool: ordinary = the median-objective feasible design, better = the best feasible design. If the
  pool has one feasible design it is the ordinary witness and coordinate search from it gives the
  better one; if none, coordinate search on the worst margin from the least-violating pool design
  looks for a feasible design first (the T1 generator's rule: x0.8 / x1.25 per parameter).
- prior_evals: 3 pool designs of the same group and split, other than design0 and the witnesses,
  in sha256(problem_id|design) order, with their readings.
- budget_B 40, think_budget_tokens 8000.
"""

from __future__ import annotations

import argparse
import collections
import copy
import gzip
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
import time
import traceback
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")

from dopt.env import canonical_json  # noqa: E402
from dopt.families.common import DEFAULT_THINK_BUDGET, reading  # noqa: E402
from dopt.families.t1_analog.env import AnalogEnv  # noqa: E402
from dopt.families.t1_analog.topology import si  # noqa: E402

SOURCE_OF = lambda r: str(r.get("source_group", "")).split(":")[0]   # noqa: E731
K_PRIOR = 3
SEARCH_FEAS = {"analoggym": 600, "slic": 60}        # default 120 calls (cached pool designs are free)
SEARCH_FEAS_DEFAULT = 120
SEARCH_OBJ = 60
SWEEP_N = {"slic": 3000}                             # per-group sizing sweep (0.06-0.3 s per SLIC call)
COVER_N = {"slic": 6000}                             # per-group coverage search budget
COVER_ES = 48                                        # calls per goal attempt ((1+4)-ES, 12 generations)


def mutate(env, center, rnd, sigma):
    """center with every parameter x exp(N(0, sigma)) (V: + N(0, sigma/6) V), clipped to bounds."""
    d = copy.deepcopy(center)
    for p_, k_ in env.kinds.items():
        lo, hi = env.bounds[k_]
        v = center["params"][p_]
        v = v + rnd.gauss(0.0, sigma / 6.0) if k_ == "V" else v * math.exp(rnd.gauss(0.0, sigma))
        v = min(max(v, lo), hi)
        d["params"][p_] = int(min(max(round(v), max(lo, 1)), hi)) if k_ in ("M", "CN", "RN") else float("%.4g" % v)
    return d


def cover_search(prepped, env0, pool, evaluate, budget, rnd):
    """Group-level search for designs meeting the goals no pool design meets yet. For each
    uncovered goal (random order), a (1+4)-ES on log-sizes from the pool design with the least
    capped violation of that goal, COVER_ES calls or until it is met; every new design is
    checked against all the group's goals. Returns the number of calls."""
    import numpy as np
    goals = [e for _r, e in prepped if compatible(env0, _r["design0"])]
    if not goals:
        return 0
    obj = env0.problem["objective"]["name"]
    metrics = sorted({c["metric"] for e in goals for c in e.cons_spec} | {obj})
    mi = {m: i for i, m in enumerate(metrics)}
    G = [(np.array([mi[c["metric"]] for c in e.cons_spec], int),
          np.array([float(c["limit"]) for c in e.cons_spec]),
          np.array([1.0 if c["op"] == ">=" else -1.0 for c in e.cons_spec])) for e in goals]
    keys, rows = [], []

    def add(k):
        d, res = pool[k]
        if res.failure or not compatible(env0, d):
            return None
        vals = (res.diagnostics.get("native") or {}).get("values", {})
        row = [np.nan if vals.get(m) is None else float(vals[m]) for m in metrics]
        keys.append(k)
        rows.append(row)
        return row

    for k in list(pool):
        add(k)

    def viol(X, g):
        idx, lim, sgn = g
        m = sgn * (X[:, idx] - lim) / np.abs(lim)
        m = np.where(np.isnan(m), -10.0, m)
        v = np.minimum(np.maximum(0.0, -m), 10.0).sum(axis=1)
        return np.where(np.isnan(X[:, mi[obj]]), v + 10.0, v)

    X = np.array(rows, float) if rows else np.zeros((0, len(metrics)))
    covered = np.array([bool((viol(X, g) == 0).any()) for g in G])
    todo = [j for j in range(len(G)) if not covered[j]]
    rnd.shuffle(todo)
    used = 0
    for j in todo:
        if used >= budget:
            break
        if covered[j]:
            continue
        X = np.array(rows, float)
        v = viol(X, G[j])
        i0 = int(np.argmin(v))
        cur, cur_v, sigma, n_new = pool[keys[i0]][0], float(v[i0]), 0.3, len(rows)
        for _gen in range(COVER_ES // 4):
            best = None
            for _c in range(4):
                child = mutate(env0, cur, rnd, sigma)
                k = dkey(child)
                known = k in pool
                evaluate(env0, child)
                if known:
                    continue
                used += 1
                row = add(k)
                if row is None:
                    continue
                cv = float(viol(np.array([row], float), G[j])[0])
                if best is None or cv < best[1]:
                    best = (child, cv)
            if best is not None and best[1] < cur_v:
                cur, cur_v, sigma = best[0], best[1], min(sigma * 1.5, 1.0)
            else:
                sigma = max(sigma * 0.7, 0.02)
            if cur_v == 0:
                break
        if len(rows) > n_new:
            Xn = np.array(rows[n_new:], float)
            for jj in range(len(G)):
                if not covered[jj] and (viol(Xn, G[jj]) == 0).any():
                    covered[jj] = True
    return used


def perturb(env, center, rnd, span):
    """center with every parameter x span^U(-1,1) (V: +-0.1 V), clipped to the env's bounds."""
    d = copy.deepcopy(center)
    for p_, k_ in env.kinds.items():
        lo, hi = env.bounds[k_]
        v = center["params"][p_]
        v = v + rnd.uniform(-0.1, 0.1) if k_ == "V" else v * (span ** rnd.uniform(-1, 1))
        v = min(max(v, lo), hi)
        d["params"][p_] = int(min(max(round(v), max(lo, 1)), hi)) if k_ in ("M", "CN", "RN") else float("%.4g" % v)
    return d


def dkey(d):
    return canonical_json(d)


def compatible(env, d):
    """d is in env's parameter set (records of one group can differ in their device lists)."""
    return set(d["params"]) == set(env.kinds)


class Unsupported(Exception):
    pass


EXCLUDED_GROUPS = {
    "sky130:ocb_101": "label defect",
    "sky130:ocb_301_bo": "label defect",
}
EXCLUSION_NOTE = ("pphilip OCB rows: the release bench drives VDD with AC 1 in the same AC analysis as the "
                  "signal, so its gain is supply feed-through; with the signal source alone 0 of 80 sampled OCB "
                  "rows (40 ocb_101, 40 ocb_301_bo) have gain above 0 dB (medians -28 and -42 dB; released "
                  "medians +6.3 and +10 dB), against 31 of 40 analogtobi rows")


def source_design(rec, group):
    """The design in a format the T1 backends read. AnalogGym sweep variants are AnalogGym's
    default sizing with every W x w_scale and every L x l_scale (the release's design sweep)."""
    d0 = rec["design0"]
    if rec.get("source_group") in EXCLUDED_GROUPS:
        raise Unsupported(EXCLUDED_GROUPS[rec["source_group"]])
    if SOURCE_OF(rec) == "analoggym":
        if d0.get("format") == "netlist_json":
            base = next(r["design0"] for r in group if r["design0"].get("format") == "spice_params")
            sw = (d0.get("sweep") or {}).get("design", {})
            P = {}
            ldo = (rec.get("meta") or {}).get("kind") == "ldo"
            for k, v in base["params"].items():
                if ldo and re.match(r"W_\w+$", k):
                    try:
                        P[k] = float(si(str(v))) * float(sw.get("w_scale", 1.0))
                    except ValueError:
                        P[k] = v                       # tied to another device's W
                elif ldo and re.match(r"L_\w+$", k):
                    try:
                        P[k] = float(si(str(v))) * float(sw.get("l_scale", 1.0))
                    except ValueError:
                        P[k] = v
                elif re.match(r"MOSFET_\d+_\d+_W_", k):
                    P[k] = float(si(str(v))) * float(sw.get("w_scale", 1.0))
                elif re.match(r"MOSFET_\d+_\d+_L_", k):
                    P[k] = float(si(str(v))) * float(sw.get("l_scale", 1.0))
                else:
                    P[k] = v
            return dict(base, params=P, sweep=d0.get("sweep"))
    return d0


def prepare(rec, group):
    r = copy.deepcopy(rec)
    r["spec"] = {"source_design0": source_design(rec, group), "source_solver": rec.get("solver"),
                 "convention": rec.get("convention")}
    env = AnalogEnv()
    env.load(r)
    r["design0"] = env.design0_params()
    env.load(r)
    return r, env


def better(a, b, direction):
    return a < b if direction == "min" else a > b


def coord_search(env, start, res0, budget, feasible_first, evaluate=None):
    """First-improvement coordinate search over env.legal_edits (the T1 generator's rule).
    Every evaluated design goes into the group pool through `evaluate` (shared readings)."""
    direction = env.problem["objective"]["direction"]
    cur, cres, used = start, res0, 0

    def score(r):
        # infeasible designs: total violation with each constraint's relative violation capped at 10
        # (a missing measurement counts 10), so progress on any constraint registers
        if r.failure:
            return (-1, -1e18)
        if r.feasible and r.objective is not None:
            return (1, -r.objective if direction == "min" else r.objective)
        return (0, -sum(min(max(0.0, -c.margin), 10.0) for c in r.constraints))

    while used < budget:
        gained = False
        for e in env.legal_edits(cur):
            nd, why = env.apply(cur, e)
            if nd is None:
                continue
            if evaluate is not None:
                known = dkey(nd) in evaluate.pool
                nr = env.rescore(evaluate(env, nd)[1])
                used += 0 if known else 1
            else:
                nr = env.solve(nd)
                used += 1
            if score(nr) > score(cres):
                cur, cres, gained = nd, nr, True
                if feasible_first and cres.feasible:
                    return cur, cres, used
                break
            if used >= budget:
                break
        if not gained:
            break
    return cur, cres, used


def fill_group(args):
    gid, recs = args
    t0 = time.perf_counter()
    out, stats = [], {"solves": 0, "solve_seconds": [], "search_calls": 0, "no_witness": 0, "errors": []}
    try:
        prepped = [prepare(r, recs) for r in recs]
        env0 = prepped[0][1]
        pool, order = {}, []

        def evaluate(env, d):
            k = dkey(d)
            if k not in pool:
                res = env.solve(d)
                stats["solves"] += 1
                stats["solve_seconds"].append(res.solver_seconds)
                pool[k] = (d, res)
                order.append(k)
            return pool[k]

        evaluate.pool = pool
        for r, env in prepped:
            evaluate(env, r["design0"])
            w = r.get("witnesses_private") or {}
            if hasattr(env, "witness_params"):
                for name in ("ordinary", "better"):
                    if isinstance(w.get(name), dict) and isinstance(w[name].get("design"), dict):
                        evaluate(env, env.witness_params(w[name]["design"]))
        base_keys = list(order)                 # records' starts + archive witnesses (prior-eval pool)
        if any(hasattr(env, "fill_limits") and any(c.get("limit") is None for c in r["constraints"])
               for r, env in prepped) and len(base_keys) < 12:
            # too few measured designs to set limits from: 16 sizings around the group's
            # starts (log-uniform x/2..x2 on every parameter, the bias voltages kept) join the
            # pool and the prior-eval pool
            rnd = random.Random(int(hashlib.sha256(str(gid).encode()).hexdigest(), 16) % (2 ** 32))
            for i in range(16):
                r, env = prepped[i % len(prepped)]
                d = copy.deepcopy(r["design0"])
                for p_, k_ in env.kinds.items():
                    lo, hi = env.bounds[k_]
                    v = d["params"][p_] * (2.0 ** rnd.uniform(-1, 1)) if k_ != "V" else d["params"][p_]
                    d["params"][p_] = int(min(max(round(v), lo), hi)) if k_ in ("M", "CN", "RN") else float("%.4g" % min(max(v, lo), hi))
                evaluate(env, d)
            base_keys = list(order)

            def needs_reference():
                for r_, e_ in prepped:
                    if hasattr(e_, "fill_limits") and any(c.get("limit") is None for c in r_["constraints"]):
                        pv_ = [(k, (res.diagnostics.get("native") or {}).get("values", {}))
                               for k, (d_, res) in pool.items() if not res.failure and compatible(e_, d_)]
                        if e_.fill_limits(pv_, random.Random(0))[1] is None:
                            return True
                return False

            # the T1 generator's further rounds when no sizing qualifies as the reference:
            # 40 sizings x/3..x3, then 40 with the capacitors x2..x10
            for rnd_i, cap in enumerate((None, (2.0, 10.0))):
                if not needs_reference():
                    break
                rnd2 = random.Random(int(hashlib.sha256(("ref%d|%s" % (rnd_i, gid)).encode()).hexdigest(), 16) % (2 ** 32))
                for i in range(40):
                    r, env = prepped[i % len(prepped)]
                    d = perturb(env, r["design0"], rnd2, 3.0)
                    for p_, k_ in env.kinds.items():
                        if k_ == "V":
                            d["params"][p_] = r["design0"]["params"][p_]
                        elif cap and k_ in ("C", "CN"):
                            lo, hi = env.bounds[k_]
                            v = min(max(r["design0"]["params"][p_] * rnd2.uniform(*cap), lo), hi)
                            d["params"][p_] = int(round(v)) if k_ == "CN" else float("%.4g" % v)
                    evaluate(env, d)
                base_keys = list(order)
        n_sweep = SWEEP_N.get(SOURCE_OF(recs[0]), 0)
        if n_sweep:
            rnd = random.Random(int(hashlib.sha256(("sweep|" + str(gid)).encode()).hexdigest(), 16) % (2 ** 32))
            starts = [r["design0"] for r, _e in prepped if compatible(env0, r["design0"])]
            for i in range(n_sweep // 2):
                evaluate(env0, perturb(env0, starts[rnd.randrange(len(starts))], rnd, 4.0))
            # second half around the designs that meet the most of the group's goals
            goal_envs = {}
            for r, env in prepped:
                goal_envs.setdefault(json.dumps(r["constraints"], sort_keys=True), env)
            met = []
            for k, (d, res) in pool.items():
                if res.failure or not compatible(env0, d):
                    continue
                met.append((sum(e.rescore(res).feasible for e in goal_envs.values()), k))
            met.sort(key=lambda t: -t[0])
            centers = [pool[k][0] for _n, k in met[:50]] or starts
            for i in range(n_sweep - n_sweep // 2):
                evaluate(env0, perturb(env0, centers[i % len(centers)], rnd, 2.0))
        n_cover = COVER_N.get(SOURCE_OF(recs[0]), 0)
        if n_cover:
            rnd_c = random.Random(int(hashlib.sha256(("cover|" + str(gid)).encode()).hexdigest(), 16) % (2 ** 32))
            stats["cover_calls"] = cover_search(prepped, env0, pool, evaluate, n_cover, rnd_c)
        n_done = 0
        for (r, env), src in zip(prepped, recs):
            limits_missing = None
            if hasattr(env, "fill_limits") and any(c.get("limit") is None for c in r["constraints"]):
                env.load(r)
                rnd_l = random.Random(int(hashlib.sha256(("limits|" + r["problem_id"]).encode()).hexdigest(), 16) % (2 ** 32))
                pv = [(k, (res.diagnostics.get("native") or {}).get("values", {})) for k, (d, res) in pool.items()
                      if not res.failure and compatible(env, d)]
                r["limits_from_n_designs"] = len(pv)
                r["constraints"], r["limit_reference_key"] = env.fill_limits(pv, rnd_l)
                if r["limit_reference_key"] is None:
                    limits_missing = ("no amplifying sizing (gain >= 5 dB, PM >= 45 deg) among the group's %d "
                                      "measured designs; limits not set" % len(pv))
            env.load(r)
            direction = r["objective"]["direction"]
            res0 = env.rescore(pool[dkey(r["design0"])][1])
            r["reading0"] = reading(env, res0)
            r["design0_key"] = env.key(r["design0"])
            scored = [(k, d, env.rescore(res)) for k, (d, res) in pool.items() if compatible(env, d)]
            feas = [s for s in scored if s[2].feasible and s[2].objective is not None]
            wit, how = None, None
            w = src.get("witnesses_private") or {}
            if hasattr(env, "witness_params") and isinstance(w.get("ordinary"), dict) and isinstance(w.get("better"), dict):
                o = env.witness_params(w["ordinary"]["design"])
                b = env.witness_params(w["better"]["design"])
                ro, rb = env.rescore(pool[dkey(o)][1]), env.rescore(pool[dkey(b)][1])
                if ro.feasible and rb.feasible and better(rb.objective, ro.objective, direction):
                    wit, how = ((o, ro), (b, rb)), ("archive pair (%s)" % SOURCE_OF(src),) * 2
            why_missing = limits_missing or "no feasible design found in the group pool or by search"
            if wit is None and limits_missing is None:
                feas.sort(key=lambda s: s[2].objective, reverse=(direction == "max"))
                if len(feas) >= 2 and better(feas[0][2].objective, feas[len(feas) // 2][2].objective, direction):
                    mid = feas[len(feas) // 2]
                    wit = ((mid[1], mid[2]), (feas[0][1], feas[0][2]))
                    how = ("pool median feasible", "pool best feasible")
                else:
                    if feas:
                        start = (feas[0][1], feas[0][2])
                    else:
                        cand = [s for s in scored if not s[2].failure] or scored
                        best = max(cand, key=lambda s: -sum(min(max(0.0, -c.margin), 10.0) for c in s[2].constraints))
                        budget = SEARCH_FEAS.get(SOURCE_OF(src), SEARCH_FEAS_DEFAULT)
                        d1, r1, n1 = coord_search(env, best[1], best[2], budget, True, evaluate)
                        stats["search_calls"] += n1
                        start = (d1, r1) if r1.feasible else None
                        if budget == 0:
                            why_missing = "no feasible design in the group pool; witness search not run (budget 0)"
                    if start is not None:
                        d2, r2, n2 = coord_search(env, start[0], start[1], SEARCH_OBJ, False, evaluate)
                        stats["search_calls"] += n2
                        if r2.feasible and better(r2.objective, start[1].objective, direction):
                            wit = (start, (d2, r2))
                            how = ("pool / search feasible", "coordinate search x0.8/x1.25 from ordinary")
                        else:
                            why_missing = "one feasible design found; coordinate search found none better"
            if wit:
                r["witnesses_private"] = {
                    "ordinary": {"objective": wit[0][1].objective, "design": wit[0][0], "feasible": True,
                                 "key": env.key(wit[0][0]), "construction": how[0]},
                    "better": {"objective": wit[1][1].objective, "design": wit[1][0], "feasible": True,
                               "key": env.key(wit[1][0]), "construction": how[1]}}
            else:
                r["witnesses_private"] = {"ordinary": None, "better": None, "missing": why_missing}
                stats["no_witness"] += 1
            excl = {dkey(r["design0"])} | ({dkey(wit[0][0]), dkey(wit[1][0])} if wit else set())
            same_split = [k for k in base_keys if k not in excl and compatible(env, pool[k][0])]
            same_split.sort(key=lambda k: hashlib.sha256((r["problem_id"] + "|" + k).encode()).hexdigest())
            r["prior_evals"] = [{"design": pool[k][0], "reading": reading(env, env.rescore(pool[k][1]))}
                                for k in same_split[:K_PRIOR]]
            r["prior_evals_rule"] = ("%d designs of the same group pool (other records' starts, archive "
                                     "witnesses, and for groups under 12 designs the 16 sampled sizings) in the "
                                     "record's parameter set, excluding design0 and the witnesses, in "
                                     "sha256(problem_id|design) order" % K_PRIOR)
            r["witness_pool"] = {"designs": len(pool), "sweep_designs": n_sweep,
                                 "cover_calls": stats.get("cover_calls", 0),
                                 "search_calls_group_so_far": stats["search_calls"]}
            r["solver"] = env.solver_id()
            r["budget_B"] = 40
            r["think_budget_tokens"] = DEFAULT_THINK_BUDGET
            r["family"] = "T1"
            # keep "metric": a renamed constraint (x_satisfied_fraction, x_max) must still read x
            r["constraints"] = [dict(c) for c in env.cons_spec]
            r["source_constraints"] = src.get("constraints")
            r["missing"] = {k: v for k, v in (src.get("missing") or {}).items()
                            if k not in ("budget_B", "think_budget_tokens", "prior_evals", "reading0",
                                         "witnesses_private", "constraints.limit")}
            out.append(r)
            n_done += 1
            if n_done % 50 == 0:
                print("  group %s: %d/%d records, pool %d, search calls %d, %.0f s" % (
                    gid[1], n_done, len(recs), len(pool), stats["search_calls"], time.perf_counter() - t0), flush=True)
    except Unsupported as e:
        stats["unsupported"] = str(e)
        out = []
    except Exception as e:
        stats["errors"].append("%s: %s" % (type(e).__name__, e))
        stats["traceback"] = traceback.format_exc(limit=6)
    stats["group_seconds"] = time.perf_counter() - t0
    return gid, out, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sources", default="slic,loadbench,analoggym,sky130")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-groups", type=int, default=0)
    ap.add_argument("--match", default="", help="keep groups whose group_id contains one of these comma-separated texts")
    ap.add_argument("--search-feas", type=int, default=None,
                    help="override the feasibility-search budget for every source (0: no search)")
    a = ap.parse_args()
    if a.search_feas is not None:
        global SEARCH_FEAS, SEARCH_FEAS_DEFAULT
        SEARCH_FEAS, SEARCH_FEAS_DEFAULT = {}, a.search_feas
    want = set(a.sources.split(","))
    groups = collections.OrderedDict()
    with gzip.open(a.inp, "rt") as f:
        for line in f:
            r = json.loads(line)
            if SOURCE_OF(r) not in want:
                continue
            groups.setdefault((r.get("source_group"), r["group_id"]), []).append(r)
    items = list(groups.items())
    if a.match:
        items = [(k, v) for k, v in items if any(m and m in k[1] for m in a.match.split(","))]
    if a.max_groups:
        per = collections.defaultdict(int)
        keep = []
        for k, v in items:
            s = SOURCE_OF(v[0])
            if per[s] < a.max_groups:
                keep.append((k, v))
                per[s] += 1
        items = keep
    t0 = time.perf_counter()
    counts = collections.Counter()
    times = collections.defaultdict(list)
    summ = {"groups": len(items), "errors": [], "no_witness": collections.Counter(), "search_calls": collections.Counter()}
    with gzip.open(a.out, "wt") as fo, Pool(a.workers) as pool:
        for gid, recs, st in pool.imap_unordered(fill_group, items, chunksize=1):
            for r in recs:
                fo.write(json.dumps(r) + "\n")
                counts["%s|%s" % (r.get("source_group"), r["split"])] += 1
            src = SOURCE_OF(groups[gid][0])
            conv = groups[gid][0].get("convention", "?")
            times[conv] += st["solve_seconds"]
            summ["no_witness"][src] += st["no_witness"]
            summ["search_calls"][src] += st["search_calls"]
            summ.setdefault("cover_calls", collections.Counter())[src] += st.get("cover_calls", 0)
            if st.get("unsupported"):
                summ.setdefault("unsupported", collections.Counter())["%s: %s" % (src, st["unsupported"])] += len(groups[gid])
            if st["errors"]:
                summ["errors"].append({"group": list(gid), "errors": st["errors"], "tb": st.get("traceback")})
            print("done", gid, len(recs), "recs", st["solves"], "solves", round(st["group_seconds"], 1), "s",
                  st["errors"][:1], flush=True)
    summ["records_by_source_group_split"] = dict(counts)
    summ["exclusion_note"] = EXCLUSION_NOTE
    summ["records_total"] = sum(counts.values())
    summ["solve_seconds_by_convention"] = {
        c: {"n": len(v), "median": statistics.median(v), "mean": statistics.mean(v),
            "p90": sorted(v)[int(0.9 * (len(v) - 1))], "max": max(v)} for c, v in times.items() if v}
    summ["wall_seconds"] = time.perf_counter() - t0
    summ["no_witness"] = dict(summ["no_witness"])
    summ["search_calls"] = dict(summ["search_calls"])
    with open(a.out.replace(".jsonl.gz", "") + ".summary.json", "w") as fh:
        json.dump(summ, fh, indent=1, default=str)
    with open(a.out.replace(".jsonl.gz", "") + ".solve_seconds.json", "w") as fh:
        json.dump({c: [round(x, 5) for x in v] for c, v in times.items()}, fh)
    print(json.dumps({k: summ[k] for k in ("records_total", "no_witness", "search_calls",
                                           "solve_seconds_by_convention", "wall_seconds")}, indent=1, default=str))
    for e in summ["errors"][:5]:
        print("ERROR", e)


if __name__ == "__main__":
    main()
