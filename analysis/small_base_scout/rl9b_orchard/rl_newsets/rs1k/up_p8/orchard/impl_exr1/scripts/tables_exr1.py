"""exr1 (stage 8, 12-19): frozen tables of the T3 / T2pub tree returns (dopt_rl/t1tree.py q_join and _scale).

q_table_exr1.json = q_table_txr1.json (T1pub, unchanged) + T3 and T2pub record levels by q_table_txr1.py's rule, in the
minimising direction: from the stage's own stored training episodes (every distinct episode log of the pools given, once)
  ordinary = median over episodes of the first raw-feasible objective (nodes in call order) of episodes that reach it,
  better   = the lowest raw-feasible objective in those episodes.
s_table_exr1.json {"s_P": {problem_id: |objective of design 0|}} (design 0 = node 0 of the problem's episodes; the median
over episodes when they differ) for T3 and T2pub: the utility scale of their tree returns (STAGE8_GEMINI.md 2.3 B).
Usage: python tables_exr1.py Q_TXR1.json OUT_Q.json OUT_S.json POOL_DIR:FAM [POOL_DIR:FAM ...]
"""
import json
import os
import statistics
import sys


def _nodes(path: str) -> dict:
    nodes = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            nd = r.get("node") if isinstance(r.get("node"), dict) else None
            if nd is None or "result" not in nd:
                continue
            nodes[int(nd["id"])] = nd
    return nodes


def main(q_in: str, q_out: str, s_out: str, srcs) -> int:
    q = json.load(open(q_in, encoding="utf-8"))
    ordinary, better = dict(q.get("ordinary") or {}), dict(q.get("better") or {})
    rep = dict(q.get("report") or {})
    s_P, src_used = {}, []
    for spec in srcs:
        pool_dir, fam = spec.rsplit(":", 1)
        src_used.append(os.path.abspath(pool_dir) + ":" + fam)
        logs = {}
        with open(os.path.join(pool_dir, "pool.jsonl"), encoding="utf-8") as f:
            for line in f:
                e = json.loads(line)
                if e["family_id"] == fam:
                    logs.setdefault(e["log"], e["problem_id"])
        first, best, n_ep, d0 = {}, {}, {}, {}
        for lp, pid in sorted(logs.items()):
            path = lp if os.path.isabs(lp) else os.path.join(pool_dir, lp)
            nodes = _nodes(path)
            n_ep[pid] = n_ep.get(pid, 0) + 1
            n0 = nodes.get(0)
            if n0 is not None and (n0["result"] or {}).get("objective") is not None:
                d0.setdefault(pid, []).append(abs(float(n0["result"]["objective"])))
            feas = [n for n in sorted(nodes.values(), key=lambda n: (int(n.get("call") or 0), int(n["id"])))
                    if (n["result"] or {}).get("feasible") and (n["result"] or {}).get("objective") is not None]
            if not feas:
                continue
            first.setdefault(pid, []).append(float(feas[0]["result"]["objective"]))
            b = min(float(n["result"]["objective"]) for n in feas)
            best[pid] = min(best.get(pid, b), b)
        for pid in sorted(n_ep):
            if pid in first:
                ordinary[pid] = statistics.median(first[pid])
                better[pid] = best[pid]
            if pid in d0:
                s_P[pid] = statistics.median(d0[pid])
            rep[pid] = {"family": fam, "episodes": n_ep[pid], "feasible_episodes": len(first.get(pid, [])),
                        "ordinary": ordinary.get(pid), "better": better.get(pid), "s_P": s_P.get(pid)}
    doc = {"rule": __doc__.strip().splitlines()[0], "source_txr1": os.path.abspath(q_in), "sources": src_used,
           "ordinary": ordinary, "better": better, "report": rep}
    for out, obj in ((q_out, doc), (s_out, {"rule": "design-0 |objective| of T3 / T2pub problems (tables_exr1.py)",
                                            "sources": src_used, "s_P": s_P})):
        tmp = out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=1, sort_keys=True)
        os.replace(tmp, out)
    fams = {}
    for pid, v in rep.items():
        fams.setdefault(v.get("family", "T1pub"), []).append(v)
    for fam, vs in sorted(fams.items()):
        print(fam, "problems", len(vs), "with levels", sum(1 for v in vs if v.get("better") is not None),
              "with s_P", sum(1 for v in vs if v.get("s_P") is not None))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]))
