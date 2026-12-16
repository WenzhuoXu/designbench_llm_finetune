"""imp1: IN rows for dopt_rl.lsearch (the seed cache of pool_imp1b) from the T1pub improve starts of the given prefix pools.
Each start is restored as the harness worker restores it (Episode.from_log, resolve=False, upto); d0 = lsearch.first_feasible
(ep), d = ep.incumbent(); both need L (V(d) = max(0, L(d) - L(d0)) / s). One row per distinct (problem, design key, crn key),
ordered by the number of starts that need it (d0 rows count every start of their lineage), most first.
Also prints problem_version of the episode's own problem record next to the train file's, which must agree (the cache key).
  python mk_seed_in.py OUT.jsonl TRAIN.jsonl POOL_DIR [POOL_DIR ...]      (bundle python, PYTHONPATH=<harness>:<impl_imp1>)
"""
import json, os, sys
from collections import Counter

from dopt.episode import Episode
from dopt.families import make_env
from dopt_rl import lsearch

out, train, pools = sys.argv[1], sys.argv[2], sys.argv[3:]
probs = {json.loads(l)["problem_id"]: json.loads(l) for l in open(train, encoding="utf-8") if l.strip()}
need, rows, envs, pv, logs = Counter(), {}, {}, {}, {}
n_start, bad = 0, Counter()
for pdir in pools:
    for line in open(os.path.join(pdir, "pool.jsonl"), encoding="utf-8"):
        e = json.loads(line)
        if e["family_id"] != "T1pub" or e["phase"] != "improve":
            continue
        path = os.path.join(pdir, e["log"])
        if path not in logs:
            logs[path] = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        env = envs.setdefault(e["family"], make_env(e["family"]))
        ep, mism = Episode.from_log([dict(r) for r in logs[path]], env, upto=int(e["upto"]), resolve=False)
        if mism:
            bad["mismatch"] += 1
            continue
        d0, d = lsearch.first_feasible(ep), ep.incumbent()
        if d0 is None or d is None:
            bad["no_incumbent"] += 1
            continue
        pid = ep.problem["problem_id"]
        if pid not in pv:
            pv[pid] = (lsearch.problem_version(ep.env, ep.problem), ep.problem.get("objective"))
        crn = f"{pid}|{d0.key}"
        n_start += 1
        for nd in ([d0] if d0.key == d.key else [d0, d]):
            k = (pid, nd.key, crn)
            need[k] += 1
            rows.setdefault(k, {"id": f"{pid}#{nd.key[:16]}#{crn.split('|')[1][:12]}", "problem_id": pid,
                                "design": nd.design, "crn_key": crn, "is_d0": nd.key == d0.key,
                                "obj": nd.result.objective})
for pid, (v, obj) in sorted(pv.items()):
    env = make_env(probs[pid]["family"]); env.load(probs[pid])
    v2 = lsearch.problem_version(env, probs[pid])
    print(f"{pid}: problem_version episode {v} train file {v2} {'SAME' if v == v2 else 'DIFFERENT'}; objective {obj}")
order = sorted(rows, key=lambda k: (-need[k], not rows[k]["is_d0"], k))
with open(out, "w", encoding="utf-8", newline="\n") as f:
    for k in order:
        f.write(json.dumps(dict(rows[k], n_starts=need[k])) + "\n")
print(json.dumps({"starts": n_start, "rows": len(rows), "d0_rows": sum(1 for r in rows.values() if r["is_d0"]),
                  "skipped": dict(bad), "by_problem": dict(Counter(k[0] for k in rows))}))
