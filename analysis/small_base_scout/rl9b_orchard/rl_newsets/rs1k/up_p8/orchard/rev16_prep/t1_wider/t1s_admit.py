"""t1s_admit.py RECORDS.jsonl.gz OUT_DIR WORKERS (path stage 16, 12-24; REV16_ORDER.md "T1 wider pool", cell T1s): admission of SLIC's Standard
training tasks. A task enters when a feasible design stored in its record re-solves feasible through slic_worker under SLIC's own success rule
(dopt_rl/t1s_env.py verdict) and its published initial state, re-solved, is infeasible.

OUT_DIR/part_<k>.jsonl   one line per standard task with a stored design (resumable: finished tasks are skipped):
                         {row_id, topology, goal_level, start_class, admitted, why, start: {...}, wit: {name: feasible}, problem (admitted only,
                         with the re-solved start as reading0)}. The stored designs themselves are never written.
OUT_DIR/summary.json     counts."""
import collections
import gzip
import json
import multiprocessing as mp
import os
import sys
import time


def one(rec):
    from dopt.families import make_env
    from dopt_rl import t1s_env as T
    t0 = time.time()
    s = rec["source"]
    o = {"row_id": s["row_id"], "topology": rec["spec"]["source_design0"]["topology"], "goal_level": s["goal_level"], "start_class": s["start_class"]}
    try:
        p = T.problem_of(rec)
        env = make_env("T1s")
        env.load(p)

        def rng(d):
            return sum(1 for q, v in d["params"].items() if env.kinds[q] in env.bounds and not env.bounds[env.kinds[q]][0] <= v <= env.bounds[env.kinds[q]][1])
        o["wit"], o["wit_out_of_range"] = {}, {}
        for n, w in (rec.get("witnesses_private") or {}).items():
            if w and w.get("design"):
                d = T.full_design(p, w["design"])
                o["wit"][n], o["wit_out_of_range"][n] = bool(env.solve(d).feasible), rng(d)
        r = env.solve(p["design0"])
        nat = r.diagnostics.get("native") or {}
        o["start"] = {"feasible": r.feasible, "failure": r.failure, "not_counted": nat.get("not_counted"), "values": nat.get("values"), "out_of_range": rng(p["design0"]),
                      "unmet": [c.name for c in r.constraints if not c.satisfied], "seconds": r.solver_seconds}
        ok = [n for n, f in o["wit"].items() if f and not o["wit_out_of_range"][n]]
        o["why"] = ("stored design not feasible" if not any(o["wit"].values()) else "stored design outside SLIC's ranges" if not ok
                    else "start feasible" if r.feasible else None)
        o["admitted"] = o["why"] is None
        if o["admitted"]:
            p["reading0"] = {"result": r.to_json(), "text": env.render(r)}
            o["problem"] = p
    except Exception as e:                                        # noqa: BLE001
        o.update(admitted=False, why="error: %r" % (e,))
    o["wall"] = time.time() - t0
    return o


def main():
    src, out, nw = sys.argv[1], sys.argv[2], int(sys.argv[3])
    os.makedirs(out, exist_ok=True)
    done, rows = set(), []
    for f in sorted(os.listdir(out)):
        if f.startswith("part_"):
            for l in open(f"{out}/{f}"):
                if l.endswith("\n"):
                    r = json.loads(l)
                    done.add(r["row_id"])
                    rows.append(r)
    todo, n_std = [], 0
    for l in gzip.open(src, "rt"):
        r = json.loads(l)
        if r["source"]["cohort"] != "standard":
            continue
        n_std += 1
        assert r["split"] == "train" and r["source"]["file"] == "standard/train.parquet"
        if any((r.get("witnesses_private") or {}).get(k) for k in ("ordinary", "better")) and r["source"]["row_id"] not in done:
            for k in ("witness_pool", "prior_evals", "reading0"):
                r.pop(k, None)
            todo.append(r)
    with open(f"{out}/part_{int(time.time())}.jsonl", "w") as f, mp.get_context("spawn").Pool(nw) as pool:
        for o in pool.imap_unordered(one, todo, chunksize=2):
            f.write(json.dumps(o) + "\n")
            f.flush()
            rows.append(o)
    s = summary(rows, n_std)
    json.dump(s, open(f"{out}/summary.json", "w"), indent=1)
    print(json.dumps(s, indent=1))


def summary(rows, n_std):
    C = collections.Counter
    adm = [r for r in rows if r["admitted"]]
    return {"standard": n_std, "with_stored_design": len(rows), "admitted": len(adm), "left_out": dict(C(str(r["why"])[:120] for r in rows if not r["admitted"])),
         "left_out_by_topology": {t: dict(c) for t, c in sorted(_by(rows, lambda r: r["why"] if not r["admitted"] else None).items())},
         "admitted_by_topology_goal": {t: dict(c) for t, c in sorted(_by(adm, lambda r: r["goal_level"]).items())},
         "start_class": dict(C(r["start_class"] for r in adm)), "start_failure": sum(bool(r["start"]["failure"]) for r in adm),
         "start_gain_not_positive": sum("gain" in str(r["start"]["not_counted"]) for r in adm), "start_out_of_range": sum(r["start"]["out_of_range"] > 0 for r in adm),
         "start_unmet": dict(C(n for r in adm for n in r["start"]["unmet"])), "wall_task_s": sum(r["wall"] for r in rows)}


def _by(rows, f):
    d = collections.defaultdict(collections.Counter)
    for r in rows:
        k = f(r)
        if k is not None:
            d[r["topology"]][str(k)[:120]] += 1
    return d


if __name__ == "__main__":
    main()
