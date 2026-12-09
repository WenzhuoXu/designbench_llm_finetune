"""cap3 T3 reset bank, rule "path" (coordinator 12-09, after the bank2 report). CPU only, no model, no API.

Stage i of the anchor search (cap3_anchor.py) re-run exactly: same cs3 seed node, same 15,000 inner-evaluation cap,
witness_v41 t3_search unmodified, witnesses_private not read; the retained best design is recorded at every update
(every feasible evaluation lighter than it: inside env.improve through env._ok when the evaluated state is an exact
design, and on t3_search's own env.solve calls), with the inner-evaluation index. Path 0 uses the search's own generator
(random.Random(sha256(problem_id))) and must reproduce the search's stage-i mass and evaluation count. t3_search takes its
generator as an argument (it draws which members to install, re-material or scale and which joints to move); env.improve
takes no order or generator argument (members in index order). So paths 1 and 2 pass t3_search other generators
(random.Random(sha256(problem_id|path|i))); the kernel is unchanged.

  rho(D) = |members whose installed status or (both installed) material differ between D and A| / n_diff(design0, A)
  kept    0 < rho, env.solve(D) feasible, strictly heavier than A (the search's anchor, after stage ii)
  bands   b0 (0, .25], b1 (.25, .50], b2 (.50, inf)
  per problem and band at most 8 designs (the three paths pooled, one per design key), spread evenly over rho: targets
  at 8 evenly spaced rho values between the band's lowest and highest candidate rho, the nearest unchosen candidate to
  each; the cs3 seed (when kept) takes the target nearest to its rho.

Also (rmax): the infeasible R_MAX draws of the resize rule (cap3_resize.py logs, bank2) re-evaluated from their logged
draws (A with the drawn members at design0's installed status / material and R_MAX; the log holds only feasible and
mass), to name the violated constraint and whether the failing members are reverted ones.

  PYTHONPATH=<harness 55159df>:<this dir>:<cap3_prep> $DOPT_PYTHON cap3_path.py run --search anchor/search \
      --episodes <pool_v1_9b>/episodes --resize resize --out path_out --workers 48
  -> path_out/path/<pid>.p<i>.json.gz, path_out/selected.json, path_out/RMAX_SPLIT.json, path_out/PATH_RUN.json
  $DOPT_PYTHON cap3_path.py report --out path_out --bank bank3/anchor_bank.jsonl   -> path_out/PATH_REPORT.{md,json}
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
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")

CAP_I = 15000
N_PATHS = 3
PER_BAND = 8
EPS = 1e-12


class _Cap(BaseException):          # not caught by FamilyEnv.solve's "except Exception"
    pass


def _band(rho):
    return "b0" if rho <= 0.25 else ("b1" if rho <= 0.50 else "b2")


def run_path(job):
    spath, ep_dir, out_dir, pi = job
    import numpy as np
    import witness_v41_d0684e2 as W
    from cap3_anchor import comp_diff, load_episode
    from dopt.families import make_env

    t0 = time.time()
    r = json.load(open(spath))
    pid = r["problem_id"]
    h, feas = load_episode(os.path.join(ep_dir, r["episode"]))
    rec = h["problem"]
    env = make_env("T3")
    env.load(rec)
    seed_node = min(feas, key=lambda n: (n["result"]["objective"], n["id"]))
    assert seed_node["id"] == r["seed_node"], (pid, seed_node["id"], r["seed_node"])
    seed = copy.deepcopy(seed_node["design"])
    counter = [0]
    orig_eval = env.dom.evaluate

    def ev(st):
        if counter[0] >= CAP_I:
            raise _Cap()
        counter[0] += 1
        return orig_eval(st)

    env.dom.evaluate = ev
    r_seed = env.solve(seed)
    assert r_seed.feasible
    best = {"d": copy.deepcopy(seed), "m": float(r_seed.objective)}
    recs = [{"at": counter[0], "mass": best["m"], "src": "seed", "design": copy.deepcopy(seed)}]

    def offer(d, m, src):
        if m < best["m"] - EPS:
            best.update(d=copy.deepcopy(d), m=float(m))
            recs.append({"at": counter[0], "mass": float(m), "src": src, "design": copy.deepcopy(d)})

    orig_ok = env._ok

    def exact(d, st):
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
        rr = orig_solve(d)
        if rr.feasible and rr.objective is not None:
            offer(d, float(rr.objective), "solve")
        return rr

    env.solve = solve_hook
    if pi == 0:
        rs = int(hashlib.sha256(pid.encode()).hexdigest()[:8], 16)          # cap3_anchor.py's generator
    else:
        rs = int(hashlib.sha256(("%s|path|%d" % (pid, pi)).encode()).hexdigest()[:8], 16)
    rnd = random.Random(rs)
    capped = False
    try:
        W.t3_search(env, [(copy.deepcopy(seed), best["m"])], CAP_I, rnd, lambda s: None, counter)
    except _Cap:
        capped = True
    n_i = counter[0]
    env.dom.evaluate, env._ok, env.solve = orig_eval, orig_ok, orig_solve

    A, A_mass, n_diff = r["anchor"], float(r["anchor_mass"]), int(r["n_diff"])
    out_recs, prev = [], None
    for k, x in enumerate(recs):
        D = x["design"]
        comp = comp_diff(D, A)
        y = {"n": k, "at": x["at"], "mass": x["mass"], "src": x["src"], "key": env.key(D),
             "n_comp": len(comp), "rho": len(comp) / n_diff,
             "comp_change": None if prev is None else len(comp_diff(D, prev))}
        prev = D
        if y["rho"] > 0 and x["mass"] > A_mass + EPS:
            rr = env.solve(D)
            y["solve_feasible"] = bool(rr.feasible)
            y["solve_mass"] = None if rr.objective is None else float(rr.objective)
            if rr.feasible and rr.objective is not None and rr.objective > A_mass + EPS:
                y["cand"] = True
                y["design"] = D
                y["members"] = comp
        out_recs.append(y)
    res = {"problem_id": pid, "path": pi, "rnd_seed": rs, "evals": n_i, "capped": capped, "final_mass": best["m"],
           "anchor_mass": A_mass, "n_diff": n_diff, "seed_node": seed_node["id"],
           "reproduces_search": (bool(n_i == r["evals_i"] and abs(best["m"] - float(r["mass_after_i"])) <= 1e-9 * best["m"])
                                 if pi == 0 else None),
           "wall_s": time.time() - t0, "records": out_recs}
    fn = os.path.join(out_dir, "path", "%s.p%d.json.gz" % (pid, pi))
    with gzip.open(fn + ".tmp", "wt") as fh:
        json.dump(res, fh)
    os.replace(fn + ".tmp", fn)
    return {k: v for k, v in res.items() if k != "records"} | {
        "n_records": len(out_recs), "n_cand": sum(1 for y in out_recs if y.get("cand"))}


def pick(cands, k=PER_BAND):
    cands = sorted(cands, key=lambda c: (c["rho"], c["path"], c["at"]))
    if len(cands) <= k:
        return cands
    lo, hi = cands[0]["rho"], cands[-1]["rho"]
    targets = [lo + (hi - lo) * j / (k - 1) for j in range(k)]
    chosen = []
    seed = [c for c in cands if c["src"] == "seed"]
    if seed:
        s = seed[0]
        chosen.append(s)
        targets.remove(min(targets, key=lambda t: abs(t - s["rho"])))
    for t in targets:
        free = [c for c in cands if not any(c is q for q in chosen)]
        chosen.append(min(free, key=lambda c: (abs(c["rho"] - t), c["path"], c["at"])))
    return sorted(chosen, key=lambda c: (c["rho"], c["path"], c["at"]))


def rmax_problem(job):
    spath, ep_dir, rs_dir = job
    from cap3_anchor import load_episode
    from dopt.families import make_env
    from dopt.families.t3_frame.env import FOS_MIN, R_MAX
    import numpy as np
    r = json.load(open(spath))
    pid = r["problem_id"]
    h, _ = load_episode(os.path.join(ep_dir, r["episode"]))
    rec = h["problem"]
    env = make_env("T3")
    env.load(rec)
    A, d0 = r["anchor"], rec["design0"]
    out = Counter()
    for f in sorted(glob.glob(os.path.join(rs_dir, "resize", "%s.b*.json.gz" % pid))):
        with gzip.open(f, "rt") as fh:
            o = json.load(fh)
        for x in o["draws"]:
            if "rmax" not in x or x["rmax"][0]:
                continue
            d = copy.deepcopy(A)
            for m in x["members"]:
                d["installed"][m] = int(d0["installed"][m])
                d["mat"][m] = d0["mat"][m]
                d["r"][m] = R_MAX if d["installed"][m] else d0["r"][m]
            if env.key(d) != x["key_rmax"]:
                out["key_mismatch"] += 1
                continue
            st = env.state_from_design(d)
            st["_sh"] = {}
            mt = env.dom.evaluate(st)
            if abs(float(mt["mass"]) - x["rmax"][1]) > 1e-9 * max(1.0, abs(x["rmax"][1])):
                out["mass_mismatch"] += 1
            bad = []
            if mt["mechanism"] >= 0.5:
                bad.append("mechanism")
            if mt["fos_buckling"] < FOS_MIN:
                bad.append("buckling")
            if mt["fos_yielding"] < FOS_MIN:
                bad.append("yielding")
            if mt["max_deflection_m"] > env.lim["defl"]:
                bad.append("deflection")
            if mt["max_deflection_m"] > 0.1 * env.geo["span"]:
                bad.append("deflection_span")
            out["n"] += 1
            out[o["band"] + "|n"] += 1
            for b in bad:
                out[b] += 1
                out[o["band"] + "|" + b] += 1
            out["only:" + "+".join(bad)] += 1
            try:
                st2 = env.state_from_design(d)
                env._ok(st2)
                nom = env.dom._nominal(st2)
                if not nom["mech"]:
                    gov = np.where(nom["tiny"] | (st2["act"] < 0.5), np.inf, np.nan_to_num(nom["gov"], nan=np.inf))
                    fail = set(int(v) for v in np.flatnonzero(gov < FOS_MIN))
                    if fail:
                        rev = fail & set(x["members"])
                        out["fail_members_any_reverted" if rev else "fail_members_none_reverted"] += 1
                        out["fail_members_only_reverted" if fail <= set(x["members"]) else "fail_members_some_not_reverted"] += 1
            except Exception as e:                  # the member split is extra; the constraint counts above stand
                out["nominal_error:" + type(e).__name__] += 1
    return pid, dict(out)


def cmd_run(a):
    os.makedirs(os.path.join(a.out, "path"), exist_ok=True)
    t0 = time.time()
    S = [p for p in sorted(glob.glob(os.path.join(a.search, "*.json"))) if json.load(open(p)).get("qualified")]
    with Pool(a.workers) as P:
        runs = P.map(run_path, [(s, a.episodes, a.out, pi) for s in S for pi in range(N_PATHS)], chunksize=1)
        rm = P.map(rmax_problem, [(s, a.episodes, a.resize) for s in S], chunksize=1) if a.resize else []
    tot = Counter()
    for _, c in rm:
        tot.update(c)
    json.dump({"total": dict(tot), "by_problem": dict(rm)}, open(os.path.join(a.out, "RMAX_SPLIT.json"), "w"), indent=1)
    # selection
    sel, comp_at, comp_at_p0 = {}, [], []
    for s in S:
        pid = json.load(open(s))["problem_id"]
        pool, seen = defaultdict(list), set()
        for pi in range(N_PATHS):
            with gzip.open(os.path.join(a.out, "path", "%s.p%d.json.gz" % (pid, pi)), "rt") as fh:
                o = json.load(fh)
            for y in o["records"]:
                if y["comp_change"]:
                    comp_at.append(y["at"])
                    if pi == 0:
                        comp_at_p0.append(y["at"])
                if not y.get("cand") or y["key"] in seen:
                    continue
                seen.add(y["key"])
                y["path"] = pi
                pool[_band(y["rho"])].append(y)
        sel[pid] = {b: pick(v) for b, v in sorted(pool.items())}
        for b in sel[pid]:
            for c in sel[pid][b]:
                c["n_cand_in_band"] = len(pool[b])
    json.dump(sel, open(os.path.join(a.out, "selected.json"), "w"))
    q = lambda v: (statistics.quantiles(v, n=4) if len(v) >= 2 else [None] * 3)
    run = {"wall_s": time.time() - t0, "paths": runs,
           "path0_reproduces_search": sum(1 for x in runs if x["path"] == 0 and x["reproduces_search"]),
           "path0_n": sum(1 for x in runs if x["path"] == 0),
           "comp_change_at": {"n": len(comp_at), "median": statistics.median(comp_at) if comp_at else None,
                              "quartiles": q(comp_at)},
           "comp_change_at_path0": {"n": len(comp_at_p0),
                                    "median": statistics.median(comp_at_p0) if comp_at_p0 else None,
                                    "quartiles": q(comp_at_p0)}}
    json.dump(run, open(os.path.join(a.out, "PATH_RUN.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in run.items() if k != "paths"}), flush=True)
    print("RMAX split", json.dumps(dict(sorted(tot.items()))), flush=True)


def cmd_report(a):
    sel = json.load(open(os.path.join(a.out, "selected.json")))
    run = json.load(open(os.path.join(a.out, "PATH_RUN.json")))
    rmx = json.load(open(os.path.join(a.out, "RMAX_SPLIT.json")))["total"]
    B = [json.loads(l) for l in open(a.bank, encoding="utf-8") if l.strip()]
    rep = {"bands": {}}
    L = ["# cap3 reset bank 3 (rule path added)", "",
         "Stage i re-run on %d problems x %d paths (path 0 = the search's own generator; reproduces the search's stage-i "
         "mass and evaluation count on %d of %d); wall %.0f s." % (
             run["path0_n"], N_PATHS, run["path0_reproduces_search"], run["path0_n"], run["wall_s"]), "",
         "| band | problems with >= 1 path entry | problems with >= 1 entry of any rule | entries path / revert / resize | "
         "path entries: rho median [IQR] | path entries: mass excess over A %, median [IQR] | path entries: inner-evaluation index, median [IQR] | cs3 seeds among path entries |",
         "|---|---|---|---|---|---|---|---|"]
    for b in ("b0", "b1", "b2"):
        E = [e for e in B if e["stratum"] == "T3|anchor|" + b]
        P = [e for e in E if e.get("reset_rule") == "path"]
        rules = Counter(e.get("reset_rule") for e in E)
        rho = sorted(e["rho"] for e in P)
        exc = sorted(100 * (e["reset_mass"] - e["anchor_mass"]) / e["anchor_mass"] for e in P)
        at = sorted(e["inner_eval"] for e in P)
        q = lambda v: (statistics.quantiles(v, n=4) if len(v) >= 2 else [float("nan")] * 3)
        row = {"problems_path": len({e["problem_id"] for e in P}), "problems_any": len({e["problem_id"] for e in E}),
               "entries_by_rule": dict(rules), "rho_median": statistics.median(rho) if rho else None, "rho_iqr": [q(rho)[0], q(rho)[2]],
               "excess_median": statistics.median(exc) if exc else None, "excess_iqr": [q(exc)[0], q(exc)[2]],
               "inner_eval_median": statistics.median(at) if at else None, "inner_eval_iqr": [q(at)[0], q(at)[2]],
               "seeds": sum(1 for e in P if e.get("path_src") == "seed")}
        rep["bands"][b] = row
        f = lambda v: "-" if v is None else ("%.3g" % v)
        L.append("| %s | %d | %d | %d / %d / %d | %s [%s-%s] | %s [%s-%s] | %s [%s-%s] | %d |" % (
            b, row["problems_path"], row["problems_any"], rules.get("path", 0), rules.get("revert", 0),
            rules.get("resize", 0), f(row["rho_median"]), f(q(rho)[0]), f(q(rho)[2]), f(row["excess_median"]),
            f(q(exc)[0]), f(q(exc)[2]), f(row["inner_eval_median"]), f(q(at)[0]), f(q(at)[2]), row["seeds"]))
    nat = [e for e in B if e["stratum"] == "T3|anchor|nat"]
    L += ["", "nat: %d entries / %d problems (unchanged)." % (len(nat), len({e["problem_id"] for e in nat}))]
    c, c0 = run["comp_change_at"], run["comp_change_at_path0"]
    L += ["", "Composition changes on the paths (retained-best updates whose installed status or material differs from "
              "the previous retained best): %d over all paths, inner-evaluation index median %s [IQR %s-%s] of 15,000; "
              "path 0 only: %d, median %s [IQR %s-%s]." % (
                  c["n"], c["median"], *(c["quartiles"][0], c["quartiles"][2]),
                  c0["n"], c0["median"], *(c0["quartiles"][0], c0["quartiles"][2]))]
    n = rmx.get("n", 0)
    L += ["", "bank2's infeasible R_MAX draws re-evaluated (%d; key mismatches %d, mass mismatches %d): " % (
        n, rmx.get("key_mismatch", 0), rmx.get("mass_mismatch", 0)) + ", ".join(
        "%s %.1f%%" % (k, 100 * rmx.get(k, 0) / max(1, n)) for k in
        ("mechanism", "buckling", "yielding", "deflection", "deflection_span")) +
          "; combinations " + ", ".join("%s %d" % (k[5:] or "none", v) for k, v in sorted(rmx.items()) if k.startswith("only:")) +
          "; failing members (non-mechanism draws): include a reverted member %d, none reverted %d; only reverted %d, "
          "some not reverted %d." % (rmx.get("fail_members_any_reverted", 0), rmx.get("fail_members_none_reverted", 0),
                                      rmx.get("fail_members_only_reverted", 0), rmx.get("fail_members_some_not_reverted", 0))]
    rep["comp_change_at"], rep["comp_change_at_path0"], rep["rmax_split"] = c, c0, rmx
    open(os.path.join(a.out, "PATH_REPORT.md"), "w").write("\n".join(L) + "\n")
    json.dump(rep, open(os.path.join(a.out, "PATH_REPORT.json"), "w"), indent=1)
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("--search", required=True)
    s.add_argument("--episodes", required=True)
    s.add_argument("--resize", default=None)
    s.add_argument("--out", required=True)
    s.add_argument("--workers", type=int, default=8)
    s = sub.add_parser("report")
    s.add_argument("--out", required=True)
    s.add_argument("--bank", required=True)
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
