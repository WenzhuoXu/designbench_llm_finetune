"""Problem set v4.1 (coordinator 12-03): heldout `better` witness of T1, T3, T4 = the best
feasible design known for the problem. Same problem ids, designs and specs as v4; only
witnesses_private.better changes, and it records its provenance.

    python -m dopt.scripts.witness_v41 collect --family T4 --heldout v4/T4/heldout.jsonl \
        --episodes DIR [--episodes DIR ...] --out work/T4.cands.jsonl --workers 32
    python -m dopt.scripts.witness_v41 search  --family T4 --heldout v4/T4/heldout.jsonl \
        --cands work/T4.cands.jsonl --problem PID --out work/search/T4/PID.json [--threads 8]
    python -m dopt.scripts.witness_v41 write   --family T4 --heldout v4/T4/heldout.jsonl \
        --cands work/T4.cands.jsonl --search work/search/T4 --out v4.1/T4 --commit SHA
    python -m dopt.scripts.witness_v41 rescore --heldout v4.1/T4/heldout.jsonl \
        --episodes DIR [...] --out score.json

Known designs: the v4 witnesses and design0, and every design an episode recorded as feasible
(base heldout episodes, gate episodes). Each is re-solved here; only re-solved feasible designs
count.

New witness search, per family, seeded from the best re-solved designs, every native verb:
- T1: batched (1+8) evolution strategy on the parameter vector (SET_W / SET_L / SET_M /
  SET_BIAS / SET_CC / SET_RZ values: subsets in log space, full-vector steps, objective-directed
  bias cuts), plus random legal single edits including MATCH; feasible strict gains only;
  6 x 360 = 2,160 ngspice calls (the old search's cap was 360).
- T3: iterated local search: the old member-wise search (min radius per material by bisection,
  REMOVE_MEMBER, MOVE_JOINT steps) as the local step, perturbed by INSTALL_MEMBER, continuous
  MOVE_JOINT, SET_MATERIAL and radius scaling; 10 x the old search's measured calls.
- T4: iterated local search: per region the cheapest feasible of sheet removed, each material
  at its least feasible thickness, and least feasible SET_REGION_K (bisection, sheet removed or
  kept); perturbed by SET_REGION_K up to the maximum, PLACE / ROTATE / MOVE_SINK steps and the
  margin layout search; 5 x the old search's measured calls.
"""

from __future__ import annotations

import argparse
import copy
import glob
import hashlib
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")

from dopt.env import canonical_json  # noqa: E402
from dopt.families import make_env  # noqa: E402

FAMS = ("T1", "T3", "T4")


def load_jsonl(path):
    with open(path) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def better_than(a, b, direction):
    return a < b - 1e-12 if direction == "min" else a > b + 1e-12


def dkey(d):
    return hashlib.sha256(canonical_json(d).encode()).hexdigest()[:24]


def env_for(rec):
    env = make_env(rec["family"])
    env.load(rec)
    return env


# ───────────────────────────── collect ─────────────────────────────

def _episode_files(dirs):
    out = []
    for d in dirs:
        out += sorted(glob.glob(os.path.join(d, "**", "*.jsonl"), recursive=True))
    return out


def _gather(heldout, dirs):
    """{pid: {dkey: {"design", "provenance": [...], "recorded": [...]}}}"""
    by = {pid: {} for pid in heldout}

    def add(pid, d, prov, rec_obj=None):
        k = dkey(d)
        e = by[pid].setdefault(k, {"design": d, "provenance": [], "recorded_objective": []})
        e["provenance"].append(prov)
        if rec_obj is not None:
            e["recorded_objective"].append(rec_obj)

    for pid, r in heldout.items():
        w = r["witnesses_private"]
        add(pid, w["ordinary"]["design"], "v4 witness ordinary", w["ordinary"]["objective"])
        add(pid, w["better"]["design"], "v4 witness better", w["better"]["objective"])
        add(pid, r["design0"], "design0")
    n_files = 0
    for path in _episode_files(dirs):
        with open(path) as fh:
            h = None
            for line in fh:
                if not line.strip():
                    continue
                x = json.loads(line)
                if x["type"] == "header":
                    h = x
                    n_files += 1
                    continue
                if h is None or h["problem_id"] not in by:
                    continue
                nd = x.get("node")
                if not nd:
                    continue
                res = nd.get("result") or {}
                if not (res.get("feasible") and res.get("objective") is not None):
                    continue
                prov = "episode %s/%s seed %s node %s (call %s)" % (
                    h["method"], os.path.basename(path), h.get("seed"), nd["id"], nd.get("call"))
                add(h["problem_id"], nd["design"], prov, res["objective"])
    return by, n_files


_ENVS = {}
_HELD = {}


def _init(heldout_path):
    global _HELD
    _HELD = {r["problem_id"]: r for r in load_jsonl(heldout_path)}


def _resolve(job):
    pid, k, design = job
    env = _ENVS.get(pid)
    if env is None:
        env = _ENVS[pid] = env_for(_HELD[pid])
    t0 = time.perf_counter()
    res = env.solve(design)
    return pid, k, {"feasible": bool(res.feasible), "objective": res.objective, "failure": res.failure,
                    "worst": res.worst()[1] if res.constraints else None,
                    "seconds": time.perf_counter() - t0}


def cmd_collect(a):
    held = {r["problem_id"]: r for r in load_jsonl(a.heldout)}
    by, n_files = _gather(held, a.episodes)
    jobs = [(pid, k, e["design"]) for pid, ds in by.items() for k, e in ds.items()]
    print("%d episode files, %d distinct designs to re-solve" % (n_files, len(jobs)), flush=True)
    with Pool(a.workers, initializer=_init, initargs=(a.heldout,)) as pool, open(a.out + ".tmp", "w") as fo:
        for i, (pid, k, rs) in enumerate(pool.imap_unordered(_resolve, jobs, chunksize=1)):
            e = by[pid][k]
            fo.write(json.dumps({"problem_id": pid, "key": k, "design": e["design"],
                                 "provenance": e["provenance"],
                                 "recorded_objective": e["recorded_objective"], "resolve": rs}) + "\n")
            if (i + 1) % 200 == 0:
                print("%d / %d" % (i + 1, len(jobs)), flush=True)
    os.replace(a.out + ".tmp", a.out)
    print("wrote", a.out)


def best_known(cands, pid, direction, n=None):
    rows = [c for c in cands if c["problem_id"] == pid and c["resolve"]["feasible"]
            and c["resolve"]["objective"] is not None]
    rows.sort(key=lambda c: c["resolve"]["objective"] * (1 if direction == "min" else -1))
    return rows if n is None else rows[:n]


# ───────────────────────────── search: T1 ─────────────────────────────

def t1_search(env, seeds, budget, threads, rnd, log):
    from dopt.families.t1_analog.env import _clip_param, _unit_of
    direction = env.problem["objective"]["direction"]
    params = sorted(seeds[0][0]["params"])
    unit = {p: _unit_of(env, p) for p in params}
    bias_i = [p for p in params if unit[p] == "uA"]
    seen = set()
    used = [0]
    best = [seeds[0][0], seeds[0][1]]

    def clip(d):
        for p in params:
            d["params"][p] = _clip_param(env, p, d["params"][p])
        return d

    def child(cur, sigma):
        u = rnd.random()
        if u < 0.4:                                # 1-3 parameters, log-normal
            d = copy.deepcopy(cur)
            for p in rnd.sample(params, min(len(params), rnd.choice((1, 1, 2, 3)))):
                v = d["params"][p]
                d["params"][p] = v + rnd.gauss(0, sigma / 4) if unit[p] == "V" else v * math.exp(rnd.gauss(0, sigma))
            return clip(d)
        if u < 0.6:                                # every parameter, small step
            d = copy.deepcopy(cur)
            for p in params:
                v = d["params"][p]
                d["params"][p] = v + rnd.gauss(0, sigma / 12) if unit[p] == "V" else v * math.exp(rnd.gauss(0, sigma / 3))
            return clip(d)
        if u < 0.8 and bias_i:                     # objective-directed: cut one or all bias currents
            d = copy.deepcopy(cur)
            ps = bias_i if rnd.random() < 0.5 else [rnd.choice(bias_i)]
            f = math.exp(-abs(rnd.gauss(0, sigma)))
            for p in ps:
                d["params"][p] = d["params"][p] * f
            return clip(d)
        edits = env.legal_edits(cur)               # any single native edit (incl. MATCH)
        e = rnd.choice(edits)
        d = env.apply(cur, e)[0]
        return d if d is not None else clip(copy.deepcopy(cur))

    def batch_eval(ds):
        with ThreadPoolExecutor(threads) as ex:
            return list(ex.map(env.solve, ds))

    alloc = [0.6, 0.2, 0.2][:len(seeds)]
    alloc = [x / sum(alloc) for x in alloc]
    for si, (sd, so) in enumerate(seeds):
        cur, cur_o, sigma, fails = sd, so, 0.3, 0
        stop_at = used[0] + int(round(alloc[si] * budget)) if si < len(seeds) - 1 else budget
        while used[0] < stop_at:
            ds, tries = [], 0
            while len(ds) < threads and tries < 200:
                tries += 1
                d = child(cur, sigma)
                k = dkey(d)
                if k in seen:
                    continue
                seen.add(k)
                ds.append(d)
            if not ds:
                break
            rs = batch_eval(ds)
            used[0] += len(ds)
            gain = None
            for d, r in zip(ds, rs):
                if r.feasible and r.objective is not None and better_than(r.objective, cur_o if gain is None else gain[1], direction):
                    gain = (d, r.objective)
            if gain:
                cur, cur_o = gain
                sigma, fails = min(1.0, sigma * 1.3), 0
                if better_than(cur_o, best[1], direction):
                    best[:] = [cur, cur_o]
                    log("call %d seed %d: %.6g" % (used[0], si, cur_o))
            else:
                sigma, fails = max(0.02, sigma * 0.88), fails + 1
                if fails >= 40:                    # stalled: continue from the overall best
                    cur, cur_o, sigma, fails = best[0], best[1], 0.3, 0
    return best[0], best[1], used[0]


# ───────────────────────────── search: T3 ─────────────────────────────

def t3_search(env, seeds, budget, rnd, log, counter):
    from dopt.families.t3_frame.env import MAT, R_MAX, R_MIN
    from dopt.families.t3_frame.legacy.domains import frame3d2 as F
    geo = env.geo
    bound, step = float(geo["off_bound"]), float(geo["off_step"])
    free = [(j, ax) for j, nd in enumerate(env.joints) for ax in range(3) if not geo["locked"][nd, ax]]

    def mass_ok(d):
        r = env.solve(d)
        return (r.objective if r.feasible else None)

    def local(d):
        e = env.improve(d, passes=9)
        return e, mass_ok(e)

    best_d, best_m = None, None
    for d, m in seeds:
        e, me = local(d)
        if me is not None and (best_m is None or me < best_m - 1e-12):
            best_d, best_m = e, me
        elif best_m is None or m < best_m - 1e-12:
            best_d, best_m = d, m
    log("after seeds: %.6g (%d calls)" % (best_m, counter[0]))
    while counter[0] < budget:
        d = copy.deepcopy(best_d)
        kind = rnd.choice(("install", "joint", "material", "scale", "joint", "install"))
        if kind == "install":
            off = [m for m in range(env.M) if not d["installed"][m]]
            if not off:
                kind = "joint"
            else:
                for m in rnd.sample(off, min(len(off), rnd.choice((1, 1, 2)))):
                    d["installed"][m] = 1
                    on = [d["r"][i] for i in range(env.M) if d["installed"][i]]
                    d["r"][m] = round(float(sorted(on)[len(on) // 2]), 5)
        if kind == "joint" and free:
            for j, ax in rnd.sample(free, min(len(free), rnd.choice((1, 1, 2)))):
                v = d["offset"][j][ax] + rnd.choice((-1, 1)) * step * rnd.choice((0.5, 1, 2, 3))
                d["offset"][j][ax] = round(min(bound, max(-bound, v)), 4)
        elif kind == "material":
            on = [m for m in range(env.M) if d["installed"][m]]
            for m in rnd.sample(on, min(len(on), rnd.choice((1, 2, 3)))):
                d["mat"][m] = rnd.choice([q for q in MAT if q != d["mat"][m]])
        elif kind == "scale":
            on = [m for m in range(env.M) if d["installed"][m]]
            for m in rnd.sample(on, max(1, len(on) // 3)):
                d["r"][m] = round(float(min(R_MAX, max(R_MIN, d["r"][m] * rnd.uniform(1.0, 1.3)))), 5)
        if env.check_design(d):
            continue
        e, me = local(d)
        if me is not None and me < best_m - 1e-12:
            best_d, best_m = e, me
            log("call %d %s: %.6g" % (counter[0], kind, me))
    return best_d, best_m


# ───────────────────────────── search: T4 ─────────────────────────────

def t4_search(env, seeds, budget, rnd, log, counter):
    import numpy as np
    from dopt.families.t4_thermal.env import FILL_PRICE, K_CU, SHEETS
    k0, km = float(env.sp["k_board"]), env.k_max()
    cm2 = (env.Lx / env.nc) * (env.Ly / env.nr) / 100.0

    def reg_cost(d, r):
        c = cm2 * FILL_PRICE * (float(d["k"][r]) - k0) / (K_CU - k0)
        if d["spreader"][r] is not None:
            m, t = d["spreader"][r]
            c += cm2 * (SHEETS[m][5] + SHEETS[m][6] * float(t))
        return c

    def cost_ok(d):
        if env.check_design(d):
            return None
        ok, _wm, c = env.worst(d)
        return c if ok else None

    def bisect(d, setter, lo, hi, it=10):
        """least value in [lo, hi] that keeps d feasible (feasible at hi assumed checked)."""
        e = setter(copy.deepcopy(d), lo)
        if cost_ok(e) is not None:
            return e
        for _ in range(it):
            mid = 0.5 * (lo + hi)
            if cost_ok(setter(copy.deepcopy(d), mid)) is not None:
                hi = mid
            else:
                lo = mid
        return setter(copy.deepcopy(d), hi)

    def set_k(r):
        def f(d, v):
            d["k"][r] = round(float(v), 3)
            return d
        return f

    def set_t(r, m):
        def f(d, v):
            d["spreader"][r] = [m, round(float(v), 4)]
            return d
        return f

    def tighten(d, c):
        """region by region, the cheapest feasible of: sheet removed; each material at its least
        feasible thickness; least feasible copper fill with the sheet kept or removed."""
        for _ in range(4):
            gained = False
            for r in sorted(env.regions, key=lambda r: -reg_cost(d, r)):
                opts = []
                if d["spreader"][r] is not None:
                    e = copy.deepcopy(d)
                    e["spreader"][r] = None
                    opts.append(e)
                    if float(d["k"][r]) < km:          # sheet -> copper fill
                        e2 = set_k(r)(copy.deepcopy(e), km)
                        if cost_ok(e2) is not None:
                            opts.append(bisect(e2, set_k(r), k0, km))
                for m in SHEETS:
                    e = set_t(r, m)(copy.deepcopy(d), SHEETS[m][3])
                    if (cost_ok(e) is not None and
                            env.added_cost(set_t(r, m)(copy.deepcopy(d), SHEETS[m][2]))[0] < c):
                        opts.append(bisect(e, set_t(r, m), SHEETS[m][2], SHEETS[m][3]))
                if float(d["k"][r]) > k0:
                    opts.append(bisect(d, set_k(r), k0, float(d["k"][r])))
                bestc = None
                for e in opts:
                    ce = cost_ok(e)
                    if ce is not None and ce < c - 1e-9 and (bestc is None or ce < bestc[0]):
                        bestc = (ce, e)
                if bestc:
                    c, d, gained = bestc[0], bestc[1], True
                if counter[0] >= budget:
                    return d, c
            if not gained:
                break
        return d, c

    best_d, best_c = None, None

    def consider(d, why):
        nonlocal best_d, best_c
        c = cost_ok(d)
        if c is None:
            return
        d, c = tighten(d, c)
        if best_c is None or c < best_c - 1e-9:
            best_d, best_c = d, c
            log("call %d %s: %.6g" % (counter[0], why, c))

    for i, (d, c) in enumerate(seeds):
        consider(d, "seed %d" % i)
    # layout tuned for margin, then copper fill only (all regions at the maximum, tightened)
    lay, _wm = env.optimize_layout(best_d, np.random.default_rng(1), passes=1)
    full = copy.deepcopy(lay)
    for r in env.regions:
        full["spreader"][r], full["k"][r] = None, km
    consider(full, "layout + fill")
    movable = env.movable()
    while counter[0] < budget:
        d = copy.deepcopy(best_d)
        kind = rnd.choice(("raise", "raise", "place", "rotate", "sink", "layout", "raise2"))
        if kind in ("raise", "raise2"):
            for r in rnd.sample(env.regions, 1 if kind == "raise" else 2):
                d["spreader"][r], d["k"][r] = None, km
        elif kind == "place" and movable:
            n = rnd.choice(movable)
            x, y, rot = d["components"][n]
            d["components"][n] = [round(x + rnd.choice((-1, 1)) * rnd.choice((2.5, 5, 10)), 2),
                                  round(y + rnd.choice((-1, 1)) * rnd.choice((2.5, 5, 10)), 2), rot]
        elif kind == "rotate" and movable:
            n = rnd.choice(movable)
            d["components"][n][2] = 1 - int(d["components"][n][2])
        elif kind == "sink":
            s = rnd.choice(list(d["sinks"]))
            x, y = d["sinks"][s]
            d["sinks"][s] = [round(x + rnd.choice((-1, 1)) * rnd.choice((2.5, 5, 10)), 2),
                             round(y + rnd.choice((-1, 1)) * rnd.choice((2.5, 5, 10)), 2)]
        elif kind == "layout":
            d, _ = env.optimize_layout(d, np.random.default_rng(rnd.randrange(1 << 30)), passes=1)
        if env.check_design(d):
            continue
        c = cost_ok(d)
        if c is None:          # an edit that broke feasibility: give the edited region(s) full fill
            e = copy.deepcopy(d)
            for r in env.regions:
                e["k"][r] = km
            if cost_ok(e) is None:
                continue
            d = e
        consider(d, kind)
    return best_d, best_c


# ───────────────────────────── search driver ─────────────────────────────

def _count(env, fam):
    counter = [0]
    if fam == "T3":
        orig = env.dom.evaluate

        def ev(st):
            counter[0] += 1
            return orig(st)
        env.dom.evaluate = ev
    else:
        orig = env._solve

        def sv(d):
            counter[0] += 1
            return orig(d)
        env._solve = sv
    return counter


def cmd_search(a):
    import numpy as np
    held = {r["problem_id"]: r for r in load_jsonl(a.heldout)}
    rec = held[a.problem]
    fam = rec["family"]
    direction = rec["objective"]["direction"]
    cands = [c for c in load_jsonl(a.cands) if c["problem_id"] == a.problem]
    env = env_for(rec)
    counter = _count(env, fam)
    t0 = time.time()
    lines = []

    def log(s):
        s = "[%s %6.0f s] %s" % (a.problem, time.time() - t0, s)
        lines.append(s)
        print(s, flush=True)

    # the old search's calls, measured by re-running it (T1: its cap)
    w = rec["witnesses_private"]
    if fam == "T1":
        old_calls = 360
    else:
        counter[0] = 0
        if fam == "T3":
            env.improve(w["ordinary"]["design"])
        else:
            seed = (rec.get("generator") or {}).get("seed", 0)
            env.improve(w["ordinary"]["design"], np.random.default_rng(seed + 1))
        old_calls = counter[0]
    mult = int(os.environ.get("W41_MULT") or {"T1": 6, "T3": 10, "T4": 5}[fam])
    budget = mult * old_calls
    log("old search calls %d, budget %d (x%d)" % (old_calls, budget, mult))
    seeds = [(c["design"], c["resolve"]["objective"]) for c in best_known(cands, a.problem, direction, 3)]
    for sd in a.seed_search:                      # an earlier search's result joins the seeds
        sp = os.path.join(sd, a.problem + ".json")
        if os.path.exists(sp):
            s = json.load(open(sp))
            if s["feasible"]:
                seeds.append((s["design"], s["objective"]))
    seeds = sorted(seeds, key=lambda x: x[1] * (1 if direction == "min" else -1))[:3]
    counter[0] = 0
    rnd = random.Random(int(hashlib.sha256(a.problem.encode()).hexdigest()[:8], 16))
    if fam == "T1":
        d, o, used = t1_search(env, seeds, budget, a.threads, rnd, log)
    elif fam == "T3":
        d, o = t3_search(env, seeds, budget, rnd, log, counter)
        used = counter[0]
    else:
        d, o = t4_search(env, seeds, budget, rnd, log, counter)
        used = counter[0]
    r = env.solve(d)
    out = {"problem_id": a.problem, "family": fam, "old_calls": old_calls, "budget": budget,
           "calls_used": used if fam == "T1" else counter[0], "seed_objectives": [s[1] for s in seeds],
           "design": d, "objective": r.objective, "feasible": r.feasible, "wall_s": time.time() - t0,
           "log": lines}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as fo:
        json.dump(out, fo)
    log("done: %.6g feasible %s, %d calls" % (r.objective, r.feasible, out["calls_used"]))


# ───────────────────────────── write ─────────────────────────────

def cmd_write(a):
    from dopt.families.common import witness_entry
    rows = load_jsonl(a.heldout)
    cands = load_jsonl(a.cands)
    out_rows, table = [], []
    for rec in rows:
        pid, fam = rec["problem_id"], rec["family"]
        direction = rec["objective"]["direction"]
        env = env_for(rec)
        old = rec["witnesses_private"]["better"]
        top = best_known(cands, pid, direction, 5)
        pool = [(c["resolve"]["objective"], c["design"], {"source": "episode" if c["provenance"][0].startswith("episode") else "v4",
                                                            "provenance": c["provenance"]})
                for c in top]
        seed_prov = ["seed %.6g: %s" % (c["resolve"]["objective"], c["provenance"][0]) for c in top[:3]]
        for i, sp in enumerate([os.path.join(sd, pid + ".json") for sd in a.search]):
            if not os.path.exists(sp):
                continue
            s = json.load(open(sp))
            if s["feasible"]:
                pool.append((s["objective"], s["design"], {
                    "source": "search", "provenance": ["witness_v41 search: %d calls (%d x the old search's %d), "
                                                       "seeded from the best %d known designs"
                                                       % (s["calls_used"], s["budget"] // max(1, s["old_calls"]),
                                                          s["old_calls"], len(s["seed_objectives"]))]
                    + (["seeded also from the result of the search in %s" % a.search[0]] if i else [])
                    + seed_prov + ["seed objectives used: %s" % ", ".join("%.6g" % v for v in s["seed_objectives"])]}))
        pool.sort(key=lambda x: x[0] * (1 if direction == "min" else -1))
        chosen = None
        for obj, d, prov in pool:                 # re-solved here; only feasible counts
            r = env.solve(d)
            if r.feasible and r.objective is not None:
                chosen = (r.objective, d, prov)
                break
        ordn = rec["witnesses_private"]["ordinary"]
        assert chosen and better_than(chosen[0], ordn["objective"], direction), pid
        how = ("v4.1: best feasible design known for the problem (re-solved); from %s" % chosen[2]["source"])
        nb = witness_entry(env, chosen[1], how)
        nb["provenance"] = chosen[2]
        nb["v4_better_objective"] = old["objective"]
        r2 = dict(rec)
        r2["witnesses_private"] = dict(rec["witnesses_private"], better=nb)
        r2["set"] = "v4.1"
        out_rows.append(r2)
        table.append({"problem_id": pid, "ordinary": ordn["objective"], "v4_better": old["objective"],
                      "v41_better": nb["objective"], "source": chosen[2]["source"],
                      "provenance": chosen[2]["provenance"][:3]})
        print("%-28s ord %.6g  v4 %.6g  v4.1 %.6g  (%s)" % (pid, ordn["objective"], old["objective"],
                                                              nb["objective"], chosen[2]["source"]), flush=True)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "heldout.jsonl"), "w") as fo:
        for r in out_rows:
            fo.write(json.dumps(r) + "\n")
    ready = {"family": rows[0]["family"], "set": "v4.1", "commit": a.commit,
             "files": {"heldout": os.path.join(a.out, "heldout.jsonl")},
             "counts": {"heldout": len(out_rows)},
             "change": "witnesses_private.better only (problem ids, design0, specs as v4); train unchanged",
             "witnesses": table, "rule": __doc__.split("Known designs:")[1].strip()}
    with open(os.path.join(a.out, "READY"), "w") as fh:
        json.dump(ready, fh, indent=1)


# ───────────────────────────── rescore ─────────────────────────────

def cmd_rescore(a):
    from dopt.replay import read_log
    from dopt.score import aggregate, episode_score
    held = {r["problem_id"]: r for r in load_jsonl(a.heldout)}
    rows = []
    for path in _episode_files(a.episodes):
        for recs in read_log(path):
            h, foot = recs[0], recs[-1]
            pid = h["problem_id"]
            if pid not in held:
                continue
            h["problem"] = dict(h["problem"], witnesses_private=held[pid]["witnesses_private"])
            sc = None if foot.get("failed") else episode_score(recs)
            rows.append({"method": h["method"], "family": h["family"], "problem_id": pid, "score": sc,
                         "witnesses": held[pid]["witnesses_private"]})
    agg = aggregate(rows)
    with open(a.out, "w") as fo:
        json.dump(agg, fo, indent=1)
    for m, v in sorted(agg.items()):
        print("%-14s S_B %s  S_20 %s  n_failed %d" % (m, "%.3f" % v["S_B"] if v["S_B"] is not None else "-",
                                                     "%.3f" % v["S_20"] if v["S_20"] is not None else "-",
                                                     v["n_failed_episodes"]))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("collect")
    p.add_argument("--family", required=True)
    p.add_argument("--heldout", required=True)
    p.add_argument("--episodes", action="append", default=[])
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=16)
    p = sub.add_parser("search")
    p.add_argument("--family", required=True)
    p.add_argument("--heldout", required=True)
    p.add_argument("--cands", required=True)
    p.add_argument("--problem", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed-search", action="append", default=[], help="earlier search output dir(s)")
    p = sub.add_parser("write")
    p.add_argument("--family", required=True)
    p.add_argument("--heldout", required=True)
    p.add_argument("--cands", required=True)
    p.add_argument("--search", action="append", required=True, help="search output dir(s)")
    p.add_argument("--out", required=True)
    p.add_argument("--commit", default="")
    p = sub.add_parser("rescore")
    p.add_argument("--heldout", required=True)
    p.add_argument("--episodes", action="append", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"collect": cmd_collect, "search": cmd_search, "write": cmd_write, "rescore": cmd_rescore}[a.cmd](a)


if __name__ == "__main__":
    main()
