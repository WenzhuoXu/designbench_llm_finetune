"""cap3 T3 reset bank, rule "resize" (coordinator 12-09 08:45; replaces "reverted together with its radius" of the
recipe's item 1, the rest of the recipe stands). CPU only, no model, no API.

Per qualified problem of the anchor search (anchor/search/<pid>.json: anchor A, its composition-differing members, the
problem record from the cs3 episode header) and per rho band (.10-.25, .25-.50, .50-1.0):
  draw       rho uniform in the band, k = max(1, round(rho n_diff)) members chosen uniformly from the differing ones
             (cap3_anchor.py's draw). Each chosen member takes design0's installed status and material; one that ends
             installed is set to R_MAX, one that ends uninstalled (A installed it, design0 does not) is removed (its
             radius entry set to design0's; an uninstalled member's radius has no physical effect). Members not chosen
             keep A's installed status, material and radius; joint offsets stay A's.
  R_MAX      the draw is evaluated (env._ok, the feasibility test env.solve applies); infeasible -> discarded.
  sizing     the installed reverted members once, in random order: env.improve's step for one member at its material,
             others held: r = R_MIN feasible -> R_MIN, else 14 bisection steps on [R_MIN, R_MAX] keeping the feasible
             end; rounded as env.improve rounds (F._round_r(hi + 1e-5 if hi > R_MIN else hi)) and re-evaluated; if the
             rounded radius is infeasible the member keeps its previous (feasible) R_MAX, as env.improve keeps the
             previous radius. No material change, no removal, no joint step.
  keep       the sized design is solved (env.solve, its genuine reading); kept if feasible and strictly heavier than A.
Draws: 40 per band per problem; a band then counted with fewer than MIN_PROBLEMS (40) problems holding a kept reset
(this rule's or the old rule's) gets draws 41-80 for every problem. Duplicate draws (same R_MAX design) are not
re-solved. Every evaluation is logged: R_MAX check, each bisection step (r, feasible, mass), the rounded re-check and
the final solve, per problem and band in resize/<pid>.b<band>.<first>-<last>.json.gz.

  PYTHONPATH=<harness 55159df>:<this dir> $DOPT_PYTHON cap3_resize.py --search anchor/search \
      --episodes <pool_v1_9b>/episodes --out resize_out --workers 32
  -> resize_out/resize/*.json.gz, resize_out/RESIZE_REPORT.{md,json}
"""

from __future__ import annotations

import argparse
import copy
import glob
import gzip
import hashlib
import json
import os
import random
import statistics
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")

N_FIRST, N_MAX = 40, 80
MIN_PROBLEMS = 40
BANDS = ((0.10, 0.25), (0.25, 0.50), (0.50, 1.00))
EPS = 1e-12


def _seed(*parts):
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:8], 16)


def _fname(out_dir, pid, b, i0, i1):
    return os.path.join(out_dir, "resize", "%s.b%d.%02d-%02d.json.gz" % (pid, b, i0 + 1, i1))


def run_band(job):
    spath, ep_dir, out_dir, b, i0, i1 = job
    from dopt.families import make_env
    from dopt.families.t3_frame.env import R_MAX, R_MIN
    from dopt.families.t3_frame.legacy.domains import frame3d2 as F
    import numpy as np

    t0 = time.time()
    r = json.load(open(spath))
    pid = r["problem_id"]
    with open(os.path.join(ep_dir, r["episode"]), encoding="utf-8") as fh:
        rec = json.loads(fh.readline())["problem"]
    env = make_env("T3")
    env.load(rec)
    A, d0, diff = r["anchor"], rec["design0"], list(r["diff_members"])
    A_mass = float(r["anchor_mass"])
    seen = set()
    for f in sorted(glob.glob(os.path.join(out_dir, "resize", "%s.b%d.*.json.gz" % (pid, b)))):
        with gzip.open(f, "rt") as fh:
            o = json.load(fh)
        if o["draws_last"] <= i0:                  # earlier draws of this band (draws 1-40 when drawing 41-80)
            seen.update(x["key_rmax"] for x in o["draws"] if x.get("key_rmax"))
    lo, hi = BANDS[b]
    rnd = random.Random(_seed(pid, "resize", "b%d" % b, i0))
    draws, n_eval = [], 0
    for i in range(i0, i1):
        rho = rnd.uniform(lo, hi)
        k = max(1, min(len(diff), int(round(rho * len(diff)))))
        ms = sorted(rnd.sample(diff, k))
        d = copy.deepcopy(A)
        sized, removed = [], []
        for m in ms:
            d["installed"][m] = int(d0["installed"][m])
            d["mat"][m] = d0["mat"][m]
            if d["installed"][m]:
                d["r"][m] = R_MAX
                sized.append(m)
            else:
                d["r"][m] = d0["r"][m]
                removed.append(m)
        x = {"i": i, "rho": rho, "k": k, "members": ms, "sized": sized, "removed": removed}
        draws.append(x)
        key0 = env.key(d)
        x["key_rmax"] = key0
        if key0 in seen:
            x["dup"] = True
            continue
        seen.add(key0)
        bad = env.check_design(d)
        if bad:
            x["illegal"] = bad
            continue
        st = env.state_from_design(d)
        ok, mass = env._ok(st)
        n_eval += 1
        x["rmax"] = [bool(ok), float(mass)]
        if not ok:
            continue
        order = list(sized)
        rnd.shuffle(order)
        x["order"] = order
        steps = []
        for m in order:
            ev = []
            a_, b_ = R_MIN, R_MAX
            st["r"][m] = a_
            o, mm = env._ok(st)
            ev.append([a_, bool(o), float(mm)])
            if o:
                b_ = a_
            else:
                for _ in range(14):
                    mid = 0.5 * (a_ + b_)
                    st["r"][m] = mid
                    o, mm = env._ok(st)
                    ev.append([mid, bool(o), float(mm)])
                    if o:
                        b_ = mid
                    else:
                        a_ = mid
            rr = F._round_r(b_ + 1e-5 if b_ > R_MIN else b_)
            st["r"][m] = rr
            o, mm = env._ok(st)
            ev.append([rr, bool(o), float(mm)])
            if not o:
                rr = R_MAX
                st["r"][m] = rr
            d["r"][m] = rr
            n_eval += len(ev)
            steps.append({"m": m, "r": rr, "evals": ev})
        x["sizing"] = steps
        s2 = env.state_from_design(d)
        x["exact"] = bool(np.array_equal(s2["r"], np.asarray(st["r"], dtype=float))
                          and np.array_equal(s2["act"], np.asarray(st["act"], dtype=float))
                          and np.array_equal(s2["mat"], np.asarray(st["mat"], dtype=np.int64)))
        res = env.solve(d)
        n_eval += 1
        x["key"] = env.key(d)
        x["feasible"] = bool(res.feasible)
        x["mass"] = None if res.objective is None else float(res.objective)
        x["kept"] = bool(x["exact"] and res.feasible and res.objective is not None and res.objective > A_mass + EPS)
        x["lighter_than_A"] = bool(res.feasible and res.objective is not None and res.objective < A_mass - EPS)
        if x["kept"]:
            x["design"] = d
            x["excess_pct"] = 100.0 * (float(res.objective) - A_mass) / A_mass
    out = {"problem_id": pid, "band": "b%d" % b, "draws_first": i0 + 1, "draws_last": i1, "anchor_mass": A_mass,
           "n_diff": len(diff), "evaluations": n_eval, "wall_s": time.time() - t0, "draws": draws}
    tmp = _fname(out_dir, pid, b, i0, i1) + ".tmp"
    with gzip.open(tmp, "wt") as fh:
        json.dump(out, fh)
    os.replace(tmp, _fname(out_dir, pid, b, i0, i1))
    return {"problem_id": pid, "band": b, "kept": sum(1 for x in draws if x.get("kept")), "evaluations": n_eval}


def load_all(out_dir):
    rows = {}
    for f in sorted(glob.glob(os.path.join(out_dir, "resize", "*.json.gz"))):
        with gzip.open(f, "rt") as fh:
            o = json.load(fh)
        rows.setdefault((o["problem_id"], o["band"]), []).append(o)
    return rows


def old_kept(search):
    """problems -> bands with >= 1 kept reset under the old rule (cap3_anchor.py's bank)"""
    out = {}
    for p in sorted(glob.glob(os.path.join(search, "*.json"))):
        r = json.load(open(p))
        if r.get("qualified"):
            out[r["problem_id"]] = {b for b, n in (r.get("bank_kept") or {}).items() if n > 0}
    return out


def report(search, ep_dir, out_dir, raised, wall):
    from dopt.families import make_env
    rows = load_all(out_dir)
    old = old_kept(search)
    L = ["# cap3 reset bank, rule resize", "",
         "50 qualified problems; draws per band per problem: %s; wall %.0f s." % (
             ", ".join("b%d %d" % (b, N_MAX if b in raised else N_FIRST) for b in range(3)), wall), "",
         "| band | problems with >= 1 kept reset: resize / old rule / either | kept resets: resize / old rule | "
         "unique draws solved at R_MAX | infeasible at R_MAX | reverted members, median (kept / all solved) | "
         "mass excess over A %, median (kept) [IQR] | sized design lighter than A | evaluations |",
         "|---|---|---|---|---|---|---|---|---|"]
    rep = {"bands": {}, "raised_to_80": sorted("b%d" % b for b in raised)}
    kept_all = []
    for b in range(3):
        bn = "b%d" % b
        X = [(pid, x) for (pid, band), os_ in rows.items() if band == bn for o in os_ for x in o["draws"]]
        solved = [x for _, x in X if "rmax" in x]
        inf = [x for x in solved if not x["rmax"][0]]
        kept = [(pid, x) for pid, x in X if x.get("kept")]
        kept_all += [(pid, bn, x) for pid, x in kept]
        p_new = {pid for pid, _ in kept}
        p_old = {pid for pid, bs in old.items() if bn in bs}
        n_old = 0
        for p in sorted(glob.glob(os.path.join(search, "*.json"))):
            n_old += (json.load(open(p)).get("bank_kept") or {}).get(bn, 0)
        exc = sorted(x["excess_pct"] for _, x in kept)
        q = statistics.quantiles(exc, n=4) if len(exc) >= 2 else [float("nan")] * 3
        nev = sum(o["evaluations"] for (pid, band), os_ in rows.items() if band == bn for o in os_)
        row = {"problems_resize": len(p_new), "problems_old": len(p_old), "problems_either": len(p_new | p_old),
               "kept_resize": len(kept), "kept_old": n_old, "solved_rmax": len(solved), "infeasible_rmax": len(inf),
               "share_infeasible_rmax": len(inf) / max(1, len(solved)),
               "median_reverted_kept": statistics.median([x["k"] for _, x in kept]) if kept else None,
               "median_reverted_solved": statistics.median([x["k"] for x in solved]) if solved else None,
               "median_excess_pct": statistics.median(exc) if exc else None, "excess_iqr": [q[0], q[2]],
               "lighter_than_A": sum(1 for x in solved if x.get("lighter_than_A")), "evaluations": nev,
               "not_exact": sum(1 for x in solved if x.get("exact") is False),
               "draws": len(X), "dups": sum(1 for _, x in X if x.get("dup")),
               "illegal": sum(1 for _, x in X if x.get("illegal"))}
        rep["bands"][bn] = row
        L.append("| %s | %d / %d / %d | %d / %d | %d | %d (%.1f%%) | %s / %s | %s [%s-%s] | %d | %d |" % (
            bn, row["problems_resize"], row["problems_old"], row["problems_either"], row["kept_resize"], row["kept_old"],
            row["solved_rmax"], row["infeasible_rmax"], 100 * row["share_infeasible_rmax"],
            row["median_reverted_kept"], row["median_reverted_solved"],
            "%.1f" % row["median_excess_pct"] if exc else "-", "%.1f" % q[0], "%.1f" % q[2],
            row["lighter_than_A"], nev))
    # sample of 5 kept resets: one reverted member back to A's installed / material / radius, looked up among the
    # designs already solved for that problem (no new solve)
    rnd = random.Random(_seed("resize", "sample5"))
    sample = rnd.sample(kept_all, min(5, len(kept_all)))
    L += ["", "Sample of 5 kept resets: one reverted member converted back to A's installed / material / radius, "
              "looked up among the designs already solved for the problem (search stage ii, old-rule bank, this "
              "rule's R_MAX and final designs); no new solve.", "",
          "| problem | band | reverted | excess % | conversions with a logged solve | best recovered share of the excess |",
          "|---|---|---|---|---|---|"]
    rep["sample5"] = []
    for pid, bn, x in sample:
        r = json.load(open(os.path.join(search, pid + ".json")))
        env = make_env("T3")
        with open(os.path.join(ep_dir, r["episode"]), encoding="utf-8") as fh:
            env.load(json.loads(fh.readline())["problem"])
        logged = {}
        for c in (r.get("stage_ii") or []):
            if c.get("solved") and c.get("feasible") is not None:
                logged[c["key"]] = (c["feasible"], c["mass"])
        for cs in (r.get("bank") or {}).values():
            for c in cs:
                if c.get("solved"):
                    logged[c["key"]] = (c["feasible"], c["mass"])
        for os_ in rows.values():
            for o in os_:
                if o["problem_id"] != pid:
                    continue
                for y in o["draws"]:
                    if y.get("key"):
                        logged[y["key"]] = (y["feasible"], y["mass"])
        A, d = r["anchor"], x["design"]
        hits = []
        for m in x["members"]:
            d2 = copy.deepcopy(d)
            d2["installed"][m], d2["mat"][m], d2["r"][m] = A["installed"][m], A["mat"][m], A["r"][m]
            kk = env.key(d2)
            if kk in logged and logged[kk][0] and logged[kk][1] is not None:
                hits.append((m, (x["mass"] - logged[kk][1]) / (x["mass"] - float(r["anchor_mass"]))))
        rep["sample5"].append({"problem_id": pid, "band": bn, "k": x["k"], "excess_pct": x["excess_pct"],
                               "logged_conversions": hits})
        L.append("| %s | %s | %d | %.1f | %d of %d | %s |" % (pid, bn, x["k"], x["excess_pct"], len(hits), x["k"],
                                                            "%.2f" % max(h[1] for h in hits) if hits else "-"))
    open(os.path.join(out_dir, "RESIZE_REPORT.md"), "w").write("\n".join(L) + "\n")
    json.dump(rep, open(os.path.join(out_dir, "RESIZE_REPORT.json"), "w"), indent=1)
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", required=True)
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "resize"), exist_ok=True)
    t0 = time.time()
    S = [p for p in sorted(glob.glob(os.path.join(a.search, "*.json"))) if json.load(open(p)).get("qualified")]
    with Pool(a.workers) as P:
        res = P.map(run_band, [(s, a.episodes, a.out, b, 0, N_FIRST) for s in S for b in range(3)], chunksize=1)
        old = old_kept(a.search)
        raised = []
        for b in range(3):
            p = {r["problem_id"] for r in res if r["band"] == b and r["kept"] > 0} | \
                {q for q, bs in old.items() if "b%d" % b in bs}
            print("band b%d after %d draws: %d problems with a kept reset (either rule)" % (b, N_FIRST, len(p)), flush=True)
            if len(p) < MIN_PROBLEMS:
                raised.append(b)
        if raised:
            P.map(run_band, [(s, a.episodes, a.out, b, N_FIRST, N_MAX) for s in S for b in raised], chunksize=1)
    report(a.search, a.episodes, a.out, raised, time.time() - t0)


if __name__ == "__main__":
    main()
