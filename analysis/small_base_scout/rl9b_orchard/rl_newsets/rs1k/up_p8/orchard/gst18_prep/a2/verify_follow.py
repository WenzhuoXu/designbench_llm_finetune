"""verify_follow.py PROBLEMS N_PER_LINE WORKERS CACHE_DIR LINE=EPISODE_DIR=OUT.json=DONE_MARK ...
The replay check (dopt.cli verify's own _verify_one, one process per episode) as episodes land, for a job without GPUs. Lines are taken in the order
given. Each episode's report is kept in CACHE_DIR, so a restarted job goes on; an episode file that changed is checked again. When all N of a line are
in, OUT.json gets the summary dopt.cli verify writes and DONE_MARK is touched. A line whose mark exists is skipped. Ends when every line has its mark."""
import glob
import json
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

from dopt.cli import _load_problems, _verify_one

pf, n, workers, cache = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
LINES = [a.split("=") for a in sys.argv[5:]]
problems = {p["problem_id"]: p for p in _load_problems(pf)}
os.makedirs(cache, exist_ok=True)


def put(path, obj):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


def rep_path(line, p):
    s = os.stat(p)
    return os.path.join(cache, "%s__%s__%d_%d.json" % (line, os.path.basename(p)[:-6], s.st_size, int(s.st_mtime)))


def files(d):
    return sorted(p for p in glob.glob(os.path.join(d, "*__s*.jsonl")) if time.time() - os.path.getmtime(p) > 30)


busy, told = {}, {}
with ProcessPoolExecutor(workers) as ex:
    while True:
        left = [x for x in LINES if not os.path.exists(x[3])]
        if not left:
            break
        for line, d, out, mark in left:
            fs = files(d)
            reps = [rep_path(line, p) for p in fs]
            have = [r for r in reps if os.path.exists(r)]
            if len(fs) == n and len(have) == n:
                R = [x for r in have for x in json.load(open(r, encoding="utf-8"))]
                bad = [r for r in R if not r["ok"]]
                put(out, {"n_episodes": len(R), "n_ok": len(R) - len(bad), "n_failed_runs": sum(1 for r in R if r["failed"]),
                          "problems_checked": True, "failures": bad[:20]})
                open(mark, "w").close()
                print(time.strftime("%F %T"), "%s: %d episodes, %d ok" % (line, len(R), len(R) - len(bad)), flush=True)
                continue
            if told.get(line) != (len(fs), len(have)):
                told[line] = (len(fs), len(have))
                print(time.strftime("%F %T"), "%s: finished %d, checked %d of %d" % (line, len(fs), len(have), n), flush=True)
            for p, r in zip(fs, reps):
                if len(busy) >= workers:
                    break
                if r not in busy.values() and not os.path.exists(r):
                    busy[ex.submit(_verify_one, p, problems)] = r
        done, _ = wait(list(busy), timeout=30, return_when=FIRST_COMPLETED) if busy else (time.sleep(30) or [], None)
        for f in done:
            put(busy.pop(f), f.result())
    ex.shutdown(wait=False, cancel_futures=True)
print(time.strftime("%F %T"), "END", flush=True)
os._exit(0)
