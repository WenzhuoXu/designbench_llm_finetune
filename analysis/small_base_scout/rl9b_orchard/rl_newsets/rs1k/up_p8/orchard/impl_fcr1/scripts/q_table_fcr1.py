"""fcr1 (path stage 9, 12-20): q_table_fcr1.json = q_table_exr1.json unchanged + T3 record levels for the pool's T3
problems that have none (108 of 158 in q_table_exr1: no raw-feasible pool episode), by tables_exr1.py's rule
(ordinary = median over episodes of the first raw-feasible objective in call order, better = the lowest raw-feasible
objective), read from the stored training rollouts of the earlier 9B runs (train split only; one record per distinct
first raw-feasible (call, objective) of a problem, so a tree's trunk and leaf logs sharing it count once).
A problem without any raw-feasible stored episode keeps no levels (t1tree.q_join gives Q_FEAS).
Usage: python q_table_fcr1.py Q_EXR1.json POOL.jsonl OUT.json ROLLOUT_DIR [ROLLOUT_DIR ...]
"""
import json
import os
import statistics
import sys


def main(q_in, pool, out, dirs):
    q = json.load(open(q_in, encoding="utf-8"))
    ordinary, better = dict(q["ordinary"]), dict(q["better"])
    rep = dict(q.get("report") or {})
    want = set()
    with open(pool, encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            if e["family_id"] == "T3" and (e["problem_id"] not in ordinary or e["problem_id"] not in better):
                want.add(e["problem_id"])
    firsts, best, n_logs = {}, {}, {}
    for d in dirs:
        for root, _ds, fs in os.walk(d):
            for fn in fs:
                if not fn.endswith(".jsonl"):
                    continue
                path = os.path.join(root, fn)
                try:
                    with open(path, encoding="utf-8") as f:
                        h = json.loads(f.readline())
                        pid = h.get("problem_id")
                        if h.get("type") != "header" or pid not in want or h.get("split") != "train":
                            continue
                        nodes = {}
                        for line in f:
                            r = json.loads(line)
                            nd = r.get("node") if isinstance(r.get("node"), dict) else None
                            if nd is not None and "result" in nd:
                                nodes[int(nd["id"])] = nd
                except (OSError, ValueError):
                    continue
                n_logs[pid] = n_logs.get(pid, 0) + 1
                feas = [n for n in sorted(nodes.values(), key=lambda n: (int(n.get("call") or 0), int(n["id"])))
                        if (n["result"] or {}).get("feasible") and (n["result"] or {}).get("objective") is not None]
                if not feas:
                    continue
                k = (int(feas[0].get("call") or 0), float(feas[0]["result"]["objective"]))
                firsts.setdefault(pid, {})[k] = k[1]
                b = min(float(n["result"]["objective"]) for n in feas)
                best[pid] = min(best.get(pid, b), b)
    added = 0
    for pid in sorted(want):
        if pid in firsts:
            ordinary[pid] = statistics.median(list(firsts[pid].values()))
            better[pid] = best[pid]
            added += 1
        rep[pid] = {"family": "T3", "source": "fcr1 rollouts", "logs": n_logs.get(pid, 0),
                    "feasible_firsts": len(firsts.get(pid, {})), "ordinary": ordinary.get(pid),
                    "better": better.get(pid)}
    doc = {"rule": __doc__.strip().splitlines()[0], "source_exr1": os.path.abspath(q_in),
           "sources_fcr1": [os.path.abspath(d) for d in dirs], "ordinary": ordinary, "better": better, "report": rep}
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, sort_keys=True)
    os.replace(tmp, out)
    print("T3 problems without levels", len(want), "levels added", added, "still none", len(want) - added)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]))
