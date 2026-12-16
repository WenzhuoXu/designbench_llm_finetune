"""imp1d build check: requests_for on restored pool starts whose L(d0) the run cache already holds, one spawned
search (lsearch.spawn -> --one) into an empty scratch cache, its record against the run cache's record of the same key.
  python check_one.py POOL RUN_CACHE SCRATCH_CACHE   (bundle python, PYTHONPATH=<harness>:<impl_imp1d>)"""
import json, os, sys, time
pool, run_cache, scratch = sys.argv[1:4]
os.environ["DOPT_LS_CACHE"] = scratch
os.environ["DOPT_LS_SEED"] = ""
from dopt.episode import Episode
from dopt.families import make_env
from dopt.replay import read_log
from dopt_rl import lsearch
for line in open(os.path.join(pool, "pool.jsonl")):
    e = json.loads(line)
    if e["family_id"] != "T1pub" or e["phase"] != "improve":
        continue
    recs = [dict(r) for r in read_log(os.path.join(pool, e["log"]))[0]]
    ep, mism = Episode.from_log(recs, make_env(e["family"]), upto=int(e["upto"]), resolve=False, branch=True,
                                actor={"kind": "llm"}, method="b1")
    d0 = lsearch.first_feasible(ep)
    reqs = lsearch.requests_for(ep, ep.incumbent())
    if not reqs or d0 is None:
        continue
    r = [q for q in reqs if q["design_key"] == d0.key][0]
    ref = os.path.join(run_cache, os.path.relpath(r["out"], scratch))
    if not os.path.exists(ref):
        continue
    print("request", r["out"], "| reference", ref, flush=True)
    t0 = time.time()
    p = lsearch.spawn(r, os.path.join(scratch, "spawn.log"))
    rc = p.wait()
    a, b = json.load(open(r["out"])), json.load(open(ref))
    same = all(a[k] == b[k] for k in ("best_obj", "calls", "path", "stop", "best_design", "crn_key", "design_key"))
    print(f"--one rc {rc} in {time.time() - t0:.0f} s; start_solved {a['start_solved']}; best {a['best_obj']} vs {b['best_obj']}; "
          f"record equal (best, calls, path, stop, design): {same}")
    sys.exit(0 if rc == 0 and same else 1)
print("no pool start with a reference record")
sys.exit(2)
