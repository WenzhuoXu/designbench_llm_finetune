"""imp1 (path stage 5): the frozen per-circuit scale s of reward lsv1 (coordinator 12-16 01:40, item 2):
s = the circuit's median positive first-feasible objective over its stored training episodes; a circuit with none is left
out of the table (lsearch.V then uses d0's own objective for that lineage).
Episodes: every complete recorded training episode behind the T1pub improve pool: the 18 lab27 step-4 episodes behind
lab27/t1c/pool2 (pool2/episodes) and the drc shards (imp1_prep/drc_src/*/). Flash continuations are branches of lab27
step-4 episodes (their prefix is another episode's), not episodes of their own, and are not counted.
first-feasible objective = objective of the first design in tree order (supplied designs, then by decision) whose stored
result is feasible with an objective (dopt_rl/lsearch.py first_feasible on the restored episode).
  python3 s_table_imp1.py OUT.json TRAIN.jsonl DIR [DIR ...]   (DIR: *.jsonl episode logs, searched one level deep)
"""
import glob, json, os, statistics, sys

out, train, dirs = sys.argv[1], sys.argv[2], sys.argv[3:]
pids = {json.loads(l)["problem_id"] for l in open(train, encoding="utf-8") if l.strip()}
files = sorted({f for d in dirs for f in glob.glob(os.path.join(d, "*.jsonl")) + glob.glob(os.path.join(d, "*", "*.jsonl"))})
by, eps = {p: [] for p in sorted(pids)}, []
for f in files:
    recs = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
    h = recs[0]
    if h.get("type") != "header" or h.get("method") == "pool_initial":   # the pool's initial states are no episodes
        continue
    pid = h["problem"]["problem_id"]
    if pid not in pids or h["problem"].get("split") != "train":
        continue
    first = None
    for r in recs:
        n = r.get("node") if r.get("type") in ("supplied", "decision") else None
        res = (n or {}).get("result") or {}
        if res.get("feasible") and res.get("objective") is not None:
            first = float(res["objective"]); break
    eps.append({"file": f, "problem_id": pid, "episode_id": h.get("episode_id"), "first_feasible_obj": first})
    if first is not None and first > 0.0:
        by[pid].append(first)
s = {p: statistics.median(v) for p, v in by.items() if v}
rep = {"s": s, "n_episodes": {p: sum(1 for e in eps if e["problem_id"] == p) for p in by},
       "n_positive_first_feasible": {p: len(v) for p, v in by.items()}, "circuits_without": sorted(p for p in by if not by[p]),
       "rule": "median positive first-feasible objective over stored training episodes (coordinator 12-16 01:40 item 2)",
       "sources": dirs, "episodes": eps}
tmp = out + ".tmp"
with open(tmp, "w", encoding="utf-8", newline="\n") as fo:
    json.dump(rep, fo, indent=1)
os.replace(tmp, out)
for p in sorted(by):
    print(f"{p:28s} episodes {rep['n_episodes'][p]:3d}  positive first-feasible {len(by[p]):3d}  s {s.get(p, 'none')}")
