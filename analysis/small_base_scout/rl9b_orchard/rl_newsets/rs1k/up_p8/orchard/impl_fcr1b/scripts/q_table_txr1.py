"""txr1 (stage 7, 12-17): the frozen record levels of the T1pub repair join (dopt_rl/t1tree.py q_join; PATH.md amendment 3).

dopt/score.py's q for a feasible design is Q_FEAS + (1 - Q_FEAS) clip(f, 0, 1), f the objective's position from the
problem's ordinary witness to its better witness. The witnesses are private and never read; the two levels here come
from the stage's own stored training episodes (pool_pkb1's T1pub logs, every distinct episode once):
  ordinary = median over episodes of the first raw-feasible FOM (nodes in call order) of episodes that reach feasibility,
  better   = the best raw-feasible FOM in those episodes.
Usage: python q_table_txr1.py POOL_DIR OUT.json
"""
import json
import os
import statistics
import sys


def main(pool_dir: str, out: str) -> int:
    logs = {}
    with open(os.path.join(pool_dir, "pool.jsonl"), encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            if e["family_id"] == "T1pub":
                logs.setdefault(e["log"], e["problem_id"])
    first, best, n_ep = {}, {}, {}
    for lp, pid in sorted(logs.items()):
        path = lp if os.path.isabs(lp) else os.path.join(pool_dir, lp)
        nodes = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                nd = r.get("node") if isinstance(r.get("node"), dict) else None
                if nd is None or "result" not in nd:
                    continue
                nodes[int(nd["id"])] = nd
        n_ep[pid] = n_ep.get(pid, 0) + 1
        feas = [n for n in sorted(nodes.values(), key=lambda n: (int(n.get("call") or 0), int(n["id"])))
                if (n["result"] or {}).get("feasible") and (n["result"] or {}).get("objective") is not None]
        if not feas:
            continue
        first.setdefault(pid, []).append(float(feas[0]["result"]["objective"]))
        b = max(float(n["result"]["objective"]) for n in feas)
        best[pid] = max(best.get(pid, b), b)
    o = {pid: statistics.median(v) for pid, v in first.items()}
    rep = {pid: {"episodes": n_ep[pid], "feasible_episodes": len(first.get(pid, [])),
                 "ordinary": o.get(pid), "better": best.get(pid)} for pid in sorted(n_ep)}
    doc = {"rule": __doc__.strip().splitlines()[0], "source": os.path.abspath(pool_dir),
           "ordinary": o, "better": best, "report": rep}
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, sort_keys=True)
    os.replace(tmp, out)
    for pid, v in rep.items():
        print(pid, v)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
