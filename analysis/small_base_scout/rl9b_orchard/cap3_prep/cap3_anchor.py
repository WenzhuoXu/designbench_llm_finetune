"""cap3 (coordinator 12-09 08:20) item (4): T3 anchor search and reset bank. CPU only, no model, no API.

Recipe: analysis/b27_eval_20261207/PLAN_capstage_20261208.md, "Stage 3 (cap3) as fixed 12-09 08:15", item (4).
witnesses_private is never read: the problem record is used only through env.load (spec) and design0 / reading0.

Per T3 train problem with a stored cs3 episode holding a feasible design:
  stage i   t3_search (dopt/scripts/witness_v41.py at commit d0684e2, imported unmodified from the copy next to
            this file) with the stored cs3 incumbent (best feasible node of the episode) as its sole seed. Every
            inner solver evaluation (env.dom.evaluate, the count witness_v41's own driver uses) is counted; at
            CAP_I (15,000) the next evaluation raises and the search ends, also inside env.improve. The retained
            best starts at the seed (re-solved, feasible) and is updated on every feasible evaluation lighter than
            it: inside env.improve through env._ok (the same feasibility test as env.solve: no mechanism, both
            FOS >= 1.5, deflection <= limit and <= 0.1 span), and on t3_search's own verified solves.
            The stock driver (cmd_search) is not used: it reads the private ordinary design for its budget.
  stage ii  N_II (20) solver evaluations of native edit bundles around the best design so far, alternating
            (a) SET_MATERIAL + SET_RADIUS on one installed member (material uniform over the other two, radius
            uniform on [R_MIN, R_MAX]) and (b) INSTALL_MEMBER / REMOVE_MEMBER of one member (uniform over all
            members; installs keep the member's current radius and material) with a SET_RADIUS on one surviving
            installed member (uniform, radius uniform on [R_MIN, R_MAX]). Feasible and lighter -> new best.
  anchor    A = best feasible design seen, re-solved once (env.solve) for its reading.
            Composition-differing member: installed status differs from design0, or installed in both with a
            different material (an uninstalled member's material has no physical effect). Problems with none
            are dropped.
  bank      per rho band (.10-.25, .25-.50, .50-1.0) at most 40 draws: rho uniform in the band,
            k = max(1, round(rho n_diff)) members chosen uniformly, each set back to design0's installed /
            material / radius. Unique designs are solved; kept if feasible and strictly heavier than A.
            Native design0: listed if design0 re-solves feasible and strictly heavier than A (and its stored
            reading0 says feasible).
Every stage-ii and bank solve is logged (key, mass, feasible); stage i logs its improvement events.

Usage (bundle python, PYTHONPATH=<harness 55159df>:<this dir>):
  python cap3_anchor.py search --episodes 'DIR/T3_*__cs3_qwen35_9b_merged__s0.jsonl' --out OUT --workers 50
  -> OUT/search/<pid>.json, OUT/summary.md, OUT/summary.json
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
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")

CAP_I = 15000
N_II = 20
N_BANK = 40
BANDS = ((0.10, 0.25), (0.25, 0.50), (0.50, 1.00))
EPS = 1e-12


class _Cap(BaseException):          # not caught by FamilyEnv.solve's "except Exception"
    pass


def load_episode(path):
    with open(path) as fh:
        L = [json.loads(l) for l in fh if l.strip()]
    h = L[0]
    assert h["type"] == "header"
    nodes = [r["node"] for r in L if r.get("node")]
    feas = [n for n in nodes if (n.get("result") or {}).get("feasible") and n["result"].get("objective") is not None]
    return h, feas


def comp_diff(A, d0):
    out = []
    for m in range(len(d0["installed"])):
        ia, i0 = int(A["installed"][m]), int(d0["installed"][m])
        if ia != i0 or (ia and i0 and A["mat"][m] != d0["mat"][m]):
            out.append(m)
    return out


def run_problem(job):
    path, out_dir = job
    from dopt.families import make_env
    import witness_v41_d0684e2 as W
    from dopt.families.t3_frame.env import MAT, R_MAX, R_MIN

    t0 = time.time()
    h, feas = load_episode(path)
    rec = h["problem"]
    pid = rec["problem_id"]
    env = make_env("T3")
    env.load(rec)
    lines = []

    def log(s):
        lines.append("[%7.1f s] %s" % (time.time() - t0, s))

    if not feas:
        res = {"problem_id": pid, "status": "no feasible cs3 design", "wall_s": time.time() - t0}
        json.dump(res, open(os.path.join(out_dir, "search", pid + ".json"), "w"))
        return res
    seed_node = min(feas, key=lambda n: (n["result"]["objective"], n["id"]))
    seed = copy.deepcopy(seed_node["design"])

    # inner evaluation counter with the cap (witness_v41._count's hook, plus the cap)
    counter = [0]
    orig_eval = env.dom.evaluate

    def ev(st):
        if counter[0] >= CAP_I:
            raise _Cap()
        counter[0] += 1
        return orig_eval(st)

    env.dom.evaluate = ev

    r_seed = env.solve(seed)
    if not r_seed.feasible:
        res = {"problem_id": pid, "status": "cs3 seed re-solves infeasible", "seed_node": seed_node["id"],
               "wall_s": time.time() - t0}
        json.dump(res, open(os.path.join(out_dir, "search", pid + ".json"), "w"))
        return res
    best = {"d": copy.deepcopy(seed), "m": float(r_seed.objective), "src": "seed", "at": counter[0]}
    seed_mass = best["m"]
    log("seed node %d call %s mass %.6g" % (seed_node["id"], seed_node.get("call"), seed_mass))

    def offer(d, m, src):
        if m < best["m"] - EPS:
            best.update(d=copy.deepcopy(d), m=float(m), src=src, at=counter[0])

    orig_ok = env._ok

    import numpy as np

    def exact(d, st):
        """the design dict reproduces the evaluated state exactly (bisection midpoints are unrounded and are
        not designs the harness can hold; the rounded radius env.improve keeps is evaluated next)"""
        s2 = env.state_from_design(d)
        return (np.array_equal(s2["r"], np.asarray(st["r"], dtype=float))
                and np.array_equal(s2["act"], np.asarray(st["act"], dtype=float))
                and np.array_equal(s2["mat"], np.asarray(st["mat"], dtype=np.int64))
                and np.array_equal(s2["off"], np.asarray(st["off"], dtype=float)))

    def ok_hook(st):
        ok, mass = orig_ok(st)
        if ok and mass < best["m"] - EPS:
            d = env.design_from_state(st)
            if exact(d, st):
                offer(d, mass, "improve")
        return ok, mass

    env._ok = ok_hook
    orig_solve = env.solve

    def solve_hook(d):
        r = orig_solve(d)
        if r.feasible and r.objective is not None:
            offer(d, float(r.objective), "solve")
        return r

    env.solve = solve_hook
    rnd = random.Random(int(hashlib.sha256(pid.encode()).hexdigest()[:8], 16))
    capped = False
    try:
        W.t3_search(env, [(copy.deepcopy(seed), seed_mass)], CAP_I, rnd, log, counter)
    except _Cap:
        capped = True
    n_i = counter[0]
    log("stage i end: %d inner evals (cap hit %s), best %.6g from %s at eval %d"
        % (n_i, capped, best["m"], best["src"], best["at"]))
    mass_i = best["m"]

    # stage ii: N_II native edit bundles around the best design so far
    env.dom.evaluate = orig_eval
    env._ok = orig_ok
    env.solve = orig_solve
    M = env.M
    ii_log = []
    n_ii = 0
    for i in range(N_II):
        d = copy.deepcopy(best["d"])
        on = [m for m in range(M) if d["installed"][m]]
        if i % 2 == 0:
            m = rnd.choice(on)
            q = rnd.choice([x for x in MAT if x != d["mat"][m]])
            r = round(rnd.uniform(R_MIN, R_MAX), 5)
            d["mat"][m], d["r"][m] = q, r
            edit = {"kind": "material+radius", "member": m, "material": q, "radius": r}
        else:
            m = rnd.randrange(M)
            was = int(d["installed"][m])
            d["installed"][m] = 0 if was else 1
            surv = [x for x in range(M) if d["installed"][x] and x != m]
            m2 = rnd.choice(surv)
            r = round(rnd.uniform(R_MIN, R_MAX), 5)
            d["r"][m2] = r
            edit = {"kind": ("remove" if was else "install") + "+radius", "member": m, "radius_member": m2,
                    "radius": r}
        if env.check_design(d):
            ii_log.append({"i": i, "edit": edit, "solved": False, "why": env.check_design(d)})
            continue
        rr = env.solve(d)
        n_ii += 1
        imp = bool(rr.feasible and rr.objective is not None and rr.objective < best["m"] - EPS)
        ii_log.append({"i": i, "edit": edit, "solved": True, "key": env.key(d), "feasible": bool(rr.feasible),
                       "mass": rr.objective, "improved": imp})
        if imp:
            best.update(d=copy.deepcopy(d), m=float(rr.objective), src="stage_ii", at=n_i + n_ii)
    log("stage ii: %d solves, best %.6g" % (n_ii, best["m"]))

    # anchor
    A = best["d"]
    rA = env.solve(A)
    n_verify = 1
    aM = float(rA.objective) if rA.objective is not None else float("nan")
    d0 = rec["design0"]
    diff = comp_diff(A, d0)
    n_mat = sum(1 for m in diff if int(A["installed"][m]) == int(d0["installed"][m]))
    n_inst = len(diff) - n_mat
    res = {"problem_id": pid, "start": rec.get("start"), "episode": os.path.basename(path),
           "seed_node": seed_node["id"], "seed_call": seed_node.get("call"), "seed_mass": seed_mass,
           "mass_after_i": mass_i, "anchor_mass": float(rA.objective) if rA.objective is not None else None,
           "anchor_feasible": bool(rA.feasible), "anchor_src": best["src"],
           "gain_over_seed": seed_mass - aM, "gain_frac": (seed_mass - aM) / seed_mass,
           "evals_i": n_i, "cap_hit": capped, "evals_ii": n_ii, "verify_solves": n_verify,
           "n_members": M, "n_diff": len(diff), "n_diff_material": n_mat, "n_diff_installed": n_inst,
           "diff_members": diff,
           "installed_A": int(sum(A["installed"])), "installed_0": int(sum(d0["installed"])),
           "mat_A": {q: sum(1 for m in range(M) if A["installed"][m] and A["mat"][m] == q) for q in MAT},
           "mat_0": {q: sum(1 for m in range(M) if d0["installed"][m] and d0["mat"][m] == q) for q in MAT},
           "anchor": A, "stage_ii": ii_log}
    qualified = bool(rA.feasible and diff)
    res["qualified"] = qualified

    # bank
    bank = {}
    n_bank = 0
    if qualified:
        for bi, (lo, hi) in enumerate(BANDS):
            seen, cand = set(), []
            for _ in range(N_BANK):
                rho = rnd.uniform(lo, hi)
                k = max(1, min(len(diff), int(round(rho * len(diff)))))
                ms = sorted(rnd.sample(diff, k))
                d = copy.deepcopy(A)
                for m in ms:
                    d["installed"][m] = int(d0["installed"][m])
                    d["mat"][m] = d0["mat"][m]
                    d["r"][m] = d0["r"][m]
                key = env.key(d)
                if key in seen:
                    cand.append({"rho": rho, "k": k, "members": ms, "dup": True, "key": key})
                    continue
                seen.add(key)
                if env.check_design(d):
                    cand.append({"rho": rho, "k": k, "members": ms, "key": key, "solved": False})
                    continue
                rr = env.solve(d)
                n_bank += 1
                keep = bool(rr.feasible and rr.objective is not None and rr.objective > float(rA.objective) + EPS)
                cand.append({"rho": rho, "k": k, "members": ms, "key": key, "solved": True,
                             "feasible": bool(rr.feasible), "mass": rr.objective, "kept": keep,
                             "design": d if keep else None})
            bank["b%d" % bi] = cand
        r0 = env.solve(d0)
        n_bank += 1
        nat = bool(rec["reading0"]["result"].get("feasible") and r0.feasible
                   and r0.objective is not None and r0.objective > float(rA.objective) + EPS)
        res["design0_mass"] = r0.objective
        res["design0_feasible"] = bool(r0.feasible)
        res["native_start"] = nat
    res["bank"] = bank
    res["bank_solves"] = n_bank
    res["bank_kept"] = {b: sum(1 for c in v if c.get("kept")) for b, v in bank.items()}
    res["solves_total"] = n_i + n_ii + n_verify + n_bank
    res["wall_s"] = time.time() - t0
    res["log"] = lines
    res["status"] = "ok"
    with open(os.path.join(out_dir, "search", pid + ".json"), "w") as fo:
        json.dump(res, fo)
    return {k: v for k, v in res.items() if k not in ("anchor", "bank", "stage_ii", "log")}


def summary(rows, out_dir, wall):
    rows = sorted(rows, key=lambda r: r["problem_id"])
    L = ["# cap3 T3 anchor search and reset bank", "",
         "Stage i cap %d inner evaluations, stage ii %d bundle solves, bank %d draws per band; wall %.0f s for all "
         "problems." % (CAP_I, N_II, N_BANK, wall), "",
         "| problem | start | qualified | n_diff (material / installed) | installed A / d0 | A mat Al/St/Ti | seed mass | A mass | "
         "gain % | evals i (cap) / ii / bank | wall s | kept b0 / b1 / b2 | native d0 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("status") != "ok":
            L.append("| %s | | %s |" % (r["problem_id"], r.get("status")))
            continue
        ma = r["mat_A"]
        kept = r.get("bank_kept") or {}
        L.append("| %s | %s | %s | %d (%d / %d) | %d / %d | %s | %.4g | %.4g | %.1f | %d (%s) / %d / %d | %.0f | %s | %s |" % (
            r["problem_id"], r["start"], "yes" if r["qualified"] else "no", r["n_diff"], r["n_diff_material"],
            r["n_diff_installed"], r["installed_A"], r["installed_0"],
            "/".join(str(ma[q]) for q in sorted(ma)), r["seed_mass"], r["anchor_mass"], 100 * r["gain_frac"],
            r["evals_i"], "hit" if r["cap_hit"] else "not hit", r["evals_ii"], r["bank_solves"], r["wall_s"],
            " / ".join(str(kept.get("b%d" % i, 0)) for i in range(3)),
            {True: "yes", False: "no"}.get(r.get("native_start"), "")))
    q = [r for r in rows if r.get("qualified")]
    L += ["", "Problems: %d searched, %d qualified (A feasible with >= 1 composition-differing member)." % (len(rows), len(q))]
    for i, (lo, hi) in enumerate(BANDS):
        n = sum(1 for r in q if (r.get("bank_kept") or {}).get("b%d" % i, 0) > 0)
        tot = sum((r.get("bank_kept") or {}).get("b%d" % i, 0) for r in q)
        L.append("- band %d (rho %.2f-%.2f): %d problems with >= 1 kept reset, %d kept resets in all" % (i, lo, hi, n, tot))
    L.append("- native design0 starts (design0 feasible and heavier than A): %d problems"
             % sum(1 for r in q if r.get("native_start")))
    open(os.path.join(out_dir, "summary.md"), "w").write("\n".join(L) + "\n")
    json.dump(rows, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("--episodes", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--workers", type=int, default=8)
    s.add_argument("--only", nargs="*")
    a = ap.parse_args()
    files = sorted(glob.glob(a.episodes))
    if a.only:
        files = [f for f in files if any(os.path.basename(f).startswith(p + "__") for p in a.only)]
    os.makedirs(os.path.join(a.out, "search"), exist_ok=True)
    t0 = time.time()
    with Pool(a.workers) as P:
        rows = P.map(run_problem, [(f, a.out) for f in files], chunksize=1)
    summary(rows, a.out, time.time() - t0)


if __name__ == "__main__":
    main()
