"""t1s_admit3.py RECORDS.jsonl.gz OUT_DIR WORKERS (after t1s_admit2.py; REV16_ORDER.md "T1s amendments", 12-25): the op-amp tasks with no stored
design for which another published start of the same topology passes, and every admitted problem written again with the amended prompt text.

Same admission rule: the private reference (that start's W, L, bias, R, C) is solved on the task's own problem, passes SLIC's rule there and lies
inside SLIC's W and L ranges; the task's own start is infeasible. The range is applied to the references of t1s_admit2.py's rows as well.
OUT_DIR3/{tasks.jsonl, summary.json, added.jsonl}   OUT_DIR3 = OUT_DIR + "3"; OUT_DIR is only read. A reference is named by its row, never written."""
import collections
import glob
import gzip
import json
import multiprocessing as mp
import os
import sys

import t1s_admit as A


def solve(a):
    key, prob, d, text = a
    from dopt.families import make_env
    from dopt_rl import t1s_env  # noqa: F401
    env = make_env("T1s")
    env.load(prob)
    r = env.solve(d)
    n = r.diagnostics.get("native") or {}
    out = sum(1 for q, v in d["params"].items() if env.kinds[q] in env.bounds and not env.bounds[env.kinds[q]][0] <= v <= env.bounds[env.kinds[q]][1])
    o = {"m": None if r.failure else {"values": n["values"], **n["eval"]}, "feasible": r.feasible, "out": out, "seconds": r.solver_seconds}
    if text:
        o.update(reading0={"result": r.to_json(), "text": env.render(r)}, failure=r.failure, not_counted=n.get("not_counted"), values=n.get("values"),
                 unmet=[c.name for c in r.constraints if not c.satisfied])
    return key, o


def main():
    from dopt_rl import t1s_env as T
    src, old, nw = sys.argv[1], sys.argv[2], int(sys.argv[3])
    out = old + "3"
    os.makedirs(out, exist_ok=True)
    first = {}
    for f in sorted(glob.glob(old + "/part_*.jsonl")) + [old + "/part2.jsonl"]:
        for l in open(f):
            r = json.loads(l)
            first[r["row_id"]] = r
    recs, n_std, stored = {}, 0, set()
    for l in gzip.open(src, "rt"):
        r = json.loads(l)
        if r["source"]["cohort"] != "standard":
            continue
        n_std += 1
        assert r["split"] == "train" and r["source"]["file"] == "standard/train.parquet"
        i = r["source"]["row_id"]
        if any((r.get("witnesses_private") or {}).get(k) for k in ("ordinary", "better")):
            stored.add(i)
        for k in ("witness_pool", "prior_evals", "reading0", "witnesses_private"):
            r.pop(k, None)
        recs[i] = r
    op = [i for i, r in recs.items() if any(T.GROUP.match(p) for q in r["spec"]["source_design0"]["tunable"].values() for p in q)]
    top = {i: r["spec"]["source_design0"]["topology"] for i, r in recs.items()}
    keep = [i for i, r in first.items() if r["admitted"]]
    P = {i: T.problem_of(recs[i]) for i in set(op) | set(keep)}

    def passes(prob, m):
        return m is not None and all(c.satisfied for c in T.verdict(prob["constraints"], m["values"], m["valid"], m["inband_flatness_db"], m["phase_margin_status"])[0])

    with mp.get_context("spawn").Pool(nw) as pool:
        S = dict(pool.imap_unordered(solve, [(i, P[i], P[i]["design0"], True) for i in P], chunksize=4))
        by = collections.defaultdict(list)
        for i in op:
            by[top[i]].append(i)
        # references: another published start that passes on its own reading and lies in range, then solved on the task's own problem
        need = [i for i in op if not S[i]["feasible"] and (i not in stored or first[i].get("proof") == "published start")]
        cand = {i: [j for j in by[top[i]] if j != i and not S[j]["out"] and passes(P[i], S[j]["m"])] for i in need}
        anyc = {i for i in need if any(j != i and passes(P[i], S[j]["m"]) for j in by[top[i]])}
        ref, pos, tried = {}, {i: 0 for i in need if cand[i]}, 0
        while pos:
            res = dict(pool.imap_unordered(solve, [(i, P[i], P[cand[i][k]]["design0"], False) for i, k in pos.items()], chunksize=4))
            tried += len(res)
            nxt = {}
            for i, k in pos.items():
                if res[i]["feasible"] and not res[i]["out"]:
                    ref[i] = cand[i][k]
                elif k + 1 < len(cand[i]):
                    nxt[i] = k + 1
            pos = nxt
    new = [i for i in need if i not in stored and i in ref]
    dropped = [i for i in need if i in stored and i not in ref]
    ids = sorted((set(keep) - set(dropped)) | set(new))
    assert not any(S[i]["feasible"] for i in ids)
    rows = []
    for i in ids:
        s, r = S[i], recs[i]["source"]
        P[i]["reading0"] = s["reading0"]
        rows.append({"row_id": i, "topology": top[i], "goal_level": r["goal_level"], "start_class": r["start_class"], "admitted": True, "why": None, "wall": 0.0,
                     "proof": "published start" if i in ref else (first[i].get("proof") or "stored"),
                     "start": {"feasible": False, "failure": s["failure"], "not_counted": s["not_counted"], "values": s["values"], "out_of_range": s["out"],
                               "unmet": s["unmet"], "seconds": s["seconds"]}, "problem": P[i]})
    with open(out + "/tasks.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in ("row_id", "topology", "goal_level", "start_class", "problem")}) + "\n")
    with open(out + "/added.jsonl", "w") as f:
        for i in new:
            f.write(json.dumps({"row_id": i, "topology": top[i], "reference_row": ref[i]}) + "\n")
    s = A.summary(rows, n_std)
    C = collections.Counter
    s.update({"admitted_before": len(keep), "added": len(new), "added_by_topology_goal": {t: dict(c) for t, c in sorted(A._by([r for r in rows if r["row_id"] in set(new)], lambda r: r["goal_level"]).items())},
              "added_start_class": dict(C(recs[i]["source"]["start_class"] for i in new)),
              "no_design_op_amp_with_a_passing_start": sum(i not in stored for i in anyc), "of_these_only_starts_out_of_range": sum(i not in stored and not cand[i] for i in anyc),
              "passes_on_its_own_problem_but_not_on_the_task": sum(bool(cand[i]) and i not in ref for i in need), "dropped_from_before": {i: top[i] for i in dropped},
              "references_solved": tried, "op_amp_standard_tasks": len(op), "op_amp_tasks_by_topology": dict(C(top[i] for i in op)), "proof": dict(C(r["proof"] for r in rows))})
    s.pop("with_stored_design"), s.pop("wall_task_s")
    json.dump(s, open(out + "/summary.json", "w"), indent=1)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
