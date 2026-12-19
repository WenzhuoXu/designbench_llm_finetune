"""exr1b (coordinator 12-19 07:55, point 2): uncapped fin_t2cd (impl_exr1b dopt_rl/t2val.py) on every distinct start
incumbent of the fixed T2pub pool entries (pool_exr1, source initial / base, improve phase), written into exr1b's own
cache (DOPT_T2CD_CACHE = exr1/t2cd_cache_b), with the time and calls per finish. Order: a fixed shuffle (seed 0), so a
partial log is a random sample. A design already in the cache is skipped (a rerun continues).
usage: DOPT_T2CD_CACHE=... python t2cd_prewarm_pool.py POOL_DIR OUT.json [WORKERS]
"""
import json
import os
import random
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed


def incumbents(pool_dir: str):
    from dopt.episode import Episode
    from dopt.families import make_env
    logs = {}
    for line in open(os.path.join(pool_dir, "pool.jsonl"), encoding="utf-8"):
        e = json.loads(line)
        if e.get("family_id") != "T2pub" or e.get("source") not in ("initial", "base") or e.get("phase") != "improve":
            continue
        logs.setdefault(e["log"], set()).add(int(e["upto"]))
    seen, out = set(), []
    for lg, ups in sorted(logs.items()):
        records = [json.loads(l) for l in open(os.path.join(pool_dir, lg), encoding="utf-8")]
        for t in sorted(ups):
            ep, _m = Episode.from_log(records, make_env(records[0]["problem"]["family"]), upto=t, resolve=False)
            inc = ep.incumbent()
            if inc is None:
                continue
            k = (ep.problem["problem_id"], str(inc.key))
            if k in seen:
                continue
            seen.add(k)
            out.append({"problem": ep.problem, "design": inc.design, "start": inc.result.to_json(), "key": str(inc.key)})
    return out


def one(it: dict) -> dict:
    from dopt.env import Result
    from dopt.families import make_env
    from dopt_rl import t2val
    env = make_env(it["problem"]["family"])
    env.load(it["problem"])
    o = t2val.value(env, it["problem"], it["design"], Result.from_json(it["start"]), design_key=it["key"])
    return {"problem_id": it["problem"]["problem_id"], "key": it["key"], "start_cd": o.get("start_obj"),
            "best_cd": o.get("best_obj"), "calls": o.get("calls"), "sweeps": o.get("sweeps"), "wall_s": o.get("wall_s"),
            "solve_s": o.get("solve_s"), "local_opt": o.get("local_opt"), "cached": bool(o.get("cached"))}


def q(v, p):
    v = sorted(v)
    return v[int(p * (len(v) - 1))]


def main(pool_dir: str, out: str, workers: int) -> int:
    from dopt_rl import t2val
    items = incumbents(pool_dir)
    random.Random(0).shuffle(items)
    print(json.dumps({"distinct_incumbents": len(items), "bound": t2val.B_CALLS}), flush=True)
    t0, res = time.time(), []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, it): it["problem"]["problem_id"] for it in items}
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception as e:                          # noqa: BLE001
                r = {"problem_id": futs[f], "error": repr(e)[-400:]}
            res.append(r)
            print(json.dumps(r), flush=True)
    new = [r for r in res if r.get("wall_s") is not None and not r.get("cached")]
    w, c = [r["wall_s"] for r in new], [r["calls"] for r in new]
    summ = {"distinct_incumbents": len(items), "finished": len(new), "errors": sum(1 for r in res if "error" in r),
            "workers": workers, "elapsed_s": round(time.time() - t0, 1), "bound": t2val.B_CALLS,
            "wall_s": {"median": statistics.median(w), "p90": q(w, 0.9), "max": max(w), "mean": statistics.mean(w)} if w else None,
            "calls": {"median": statistics.median(c), "p90": q(c, 0.9), "max": max(c),
                      "at_bound": sum(1 for r in new if not r.get("local_opt"))} if c else None,
            "per_item": res}
    with open(out + ".tmp", "w", encoding="utf-8") as f:
        json.dump(summ, f, indent=1)
    os.replace(out + ".tmp", out)
    print(json.dumps({k: v for k, v in summ.items() if k != "per_item"}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 32))
