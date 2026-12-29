"""row_check.py PROBLEMS.jsonl OUT.json: design 0 of each held-out circuit solved alone, then inside 84 simultaneous threads
(21 per circuit, mixed) of one process, as the held-out client runs; the full reading text must be the same."""
import collections
import difflib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from dopt.families import load_env

P = [json.loads(x) for x in open(sys.argv[1], encoding="utf-8") if x.strip()]
assert len(P) == 4
FIELD = "output peak-to-peak"
field = lambda t: next((x[x.index(FIELD):][:60] for x in t.split("\n") if FIELD in x), "no such field")      # noqa: E731
alone = {}
for r in P:
    env = load_env(r)
    alone[r["problem_id"]] = env.render(env.solve(r["design0"]))
bar = threading.Barrier(84)


def one(i):
    r = P[i % 4]
    env = load_env(r)
    bar.wait()
    return r["problem_id"], env.render(env.solve(r["design0"]))


t0 = time.time()
with ThreadPoolExecutor(84) as ex:
    got = list(ex.map(one, range(84)))
rows, bad = [], 0
for r in P:
    p = r["problem_id"]
    ts = [t for q, t in got if q == p]
    same = sum(t == alone[p] for t in ts)
    bad += len(ts) - same
    d = next((list(difflib.unified_diff(alone[p].split("\n"), t.split("\n"), lineterm="", n=0))[:12] for t in ts if t != alone[p]), None)
    rows.append({"problem": p, "threads": len(ts), "same_text": same, "field_alone": field(alone[p]),
                 "fields_in_threads": dict(collections.Counter(field(t) for t in ts)), "text_chars": len(alone[p]), "first_diff": d})
    print("| %s | %d/%d | %s | %s |" % (p, same, len(ts), field(alone[p]), rows[-1]["fields_in_threads"]), d or "", flush=True)
json.dump({"stack": os.environ["DOPT_AGFEAS"], "harness": os.environ["DOPT_CODE"], "threads_seconds": time.time() - t0, "rows": rows,
           "texts_alone": alone}, open(sys.argv[2], "w"), indent=1)
print("84 threads: %.0f s; different texts: %d" % (time.time() - t0, bad))
sys.exit(1 if bad else 0)
