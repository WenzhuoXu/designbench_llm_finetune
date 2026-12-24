"""rs16_run.py NEED_T4 NEED_T1 PROBLEMS CACHE_DIR WORKERS STOP_FILE (bundle python, CPU): the missing T4 finishes (dopt_rl.t4val.finished)
and T1pub one-pass operator runs (dopt_rl.t1tree.value) of rs16_need.py's lists, into CACHE_DIR/fin_t4 and CACHE_DIR/op1p. T1pub runs
first (the longest). A rerun skips what is stored."""
import json
import os
import sys
import time
from multiprocessing import Pool
from types import SimpleNamespace as NS

N4, N1, PR, CACHE, NW, STOP = sys.argv[1:7]
PROB = {}


def one(a):
    k, x = a
    p = f"{CACHE}/{'fin_t4' if k == 'T4' else 'op1p'}/{x['rel']}"
    if os.path.exists(STOP) or os.path.exists(p):
        return None
    t = time.time()
    try:
        if k == "T4":
            from dopt_rl import t4val
            o = t4val.finished(PROB[x["problem_id"]], NS(key=x["key"], design=x["design"], result=NS(objective=x["raw"])))
            assert os.path.exists(p), o.get("error") or "no file"
            return f"T4 {x['rel']} {time.time() - t:.1f} s"
        from dopt.env import Result
        from dopt.families import make_env
        from dopt_rl import t1tree
        env = make_env(x["family"])
        env.load(x["problem"])
        o = t1tree.value(env, x["problem"], x["design"], Result.from_json(x["start"]), design_key=x["design_key"])
        assert os.path.exists(p), "cache name differs"
        return f"T1 {x['rel']} calls {o['calls']} {time.time() - t:.1f} s"
    except Exception as e:                                       # noqa: BLE001
        return f"{k} {x['rel']} ERROR {e!r}"[:400]


if __name__ == "__main__":
    if os.path.exists(PR):
        PROB.update(json.load(open(PR)))
    jobs = [("T1", json.loads(l)) for l in open(N1)] + [("T4", json.loads(l)) for l in open(N4)]
    if os.environ.get("RS16_REV"):                                 # a second job on the same cache works from the other end (T4 first)
        jobs.reverse()
    t0, n, e = time.time(), 0, 0
    print(time.strftime("%F %T"), len(jobs), "runs", flush=True)
    with Pool(int(NW)) as pool:
        for r in pool.imap_unordered(one, jobs, chunksize=1):
            if r:
                n += 1
                e += " ERROR " in r
                if n % 50 == 0 or " ERROR " in r:
                    print(time.strftime("%H:%M:%S"), n, "errors", e, r, flush=True)
    print(time.strftime("%F %T"), "ended", n, "runs, errors", e, f"{time.time() - t0:.0f} s", flush=True)
