"""exr1 (stage 8, 12-19): fin_t2cd (dopt_rl/t2val.py) on the design 0 of every T2pub training airfoil, written into the
stage's cache (DOPT_T2CD_CACHE), with the measured time per finish (coordinator 12-19 05:45 amendment 3).

Usage: DOPT_T2CD_CACHE=<run>/t2cd_cache python t2cd_prewarm.py PROBLEMS.jsonl OUT.json [WORKERS]
Every T2pub tree start whose root incumbent is a design 0 then reads its d0 value from the cache.
"""
import json
import os
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed


def one(problem: dict) -> dict:
    from dopt.families import make_env
    from dopt_rl import t2val
    env = make_env(problem["family"])
    env.load(problem)
    d0 = problem["design0"]
    t0 = time.time()
    r0 = env.solve(d0)
    t_d0 = time.time() - t0
    o = t2val.value(env, problem, d0, r0, design_key=env.key(d0))
    return {"problem_id": problem["problem_id"], "d0_cd": r0.objective, "d0_feasible": bool(r0.feasible),
            "d0_solve_s": round(t_d0, 2), "best_cd": o.get("best_obj"), "calls": o.get("calls"), "sweeps": o.get("sweeps"),
            "wall_s": o.get("wall_s"), "solve_s": o.get("solve_s"), "local_opt": o.get("local_opt"),
            "cached": bool(o.get("cached"))}


def main(pf: str, out: str, workers: int) -> int:
    probs = [json.loads(l) for l in open(pf, encoding="utf-8") if l.strip()]
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, p): p["problem_id"] for p in probs}
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception as e:                          # noqa: BLE001
                r = {"problem_id": futs[f], "error": repr(e)[-400:]}
            res.append(r)
            print(json.dumps(r), flush=True)
    w = [r["wall_s"] for r in res if r.get("wall_s") is not None and not r.get("cached")]
    c = [r["calls"] for r in res if r.get("calls") is not None and not r.get("cached")]
    gain = [1.0 - float(r["best_cd"]) / float(r["d0_cd"]) for r in res
            if r.get("best_cd") is not None and r.get("d0_cd")]
    summ = {"problems": len(probs), "finished": len(w), "errors": sum(1 for r in res if "error" in r),
            "workers": workers, "elapsed_s": round(time.time() - t0, 1),
            "wall_s": {"median": statistics.median(w), "p90": sorted(w)[int(0.9 * (len(w) - 1))], "max": max(w),
                       "mean": statistics.mean(w)} if w else None,
            "calls": {"median": statistics.median(c), "max": max(c), "at_cap_40": sum(1 for x in c if x >= 40)} if c else None,
            "cd_reduction_vs_d0": {"median": statistics.median(gain), "max": max(gain)} if gain else None,
            "per_problem": sorted(res, key=lambda r: r["problem_id"])}
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(summ, f, indent=1)
    os.replace(tmp, out)
    print(json.dumps({k: v for k, v in summ.items() if k != "per_problem"}))
    return 0 if not summ["errors"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 16))
