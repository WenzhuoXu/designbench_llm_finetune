"""rs16_t1s.py TASKS.jsonl OUT_DIR WORKERS: the T1s starts of stage 16 (REV16_ORDER.md "T1 wider pool").

One prefix log per admitted task (header with the problem, design #0 = the published initial state, no decision), the start solved again here on
the training node's own SLIC bundle; that reading is reading0. A task whose start meets the targets here is left out.
OUT_DIR/pool.jsonl, starts/<prefix_id>.jsonl, POOL_SHA1.txt (pool.jsonl and every start), report.json. Fields of an entry as in pool_pkb1's T1pub
repair starts plus topology and goal_level."""
import collections
import hashlib
import json
import multiprocessing as mp
import os
import sys


def one(a):
    r, out = a
    from dopt.episode import Episode
    from dopt.families import make_env
    from dopt_rl import t1s_env  # noqa: F401
    p = r["problem"]
    env = make_env("T1s")
    env.load(p)
    old = p["reading0"]["result"]
    s = env.solve(p["design0"])
    p["reading0"] = {"result": s.to_json(), "text": env.render(s)}
    pid = hashlib.sha256(p["problem_id"].encode()).hexdigest()[:16]
    rel = f"starts/{pid}.jsonl"
    drift = max([abs(x["value"] - y["value"]) / max(abs(x["value"]), 1e-12) for x, y in zip(old["constraints"], p["reading0"]["result"]["constraints"])] or [0.0])
    if s.feasible:
        return {"out": "start meets the targets", "row_id": r["row_id"]}
    ep = Episode(p, env, method="t1s_start", actor={"kind": "none", "actor_id": "published initial state"}, context_cfg={"k_recent": 3}, seed=0,
                 max_decisions=120, think_budget=int(p["think_budget_tokens"]), episode_id=f"{p['problem_id']}__start")
    assert len(ep.nodes) == 1 and ep.calls == 0 and not ep.done
    ep.write(f"{out}/{rel}")
    return {"entry": {"prefix_id": pid, "source": "slic_standard", "family": "T1s", "family_id": "T1s", "problem_id": p["problem_id"], "group_id": p["group_id"],
                      "topology": r["topology"], "goal_level": r["goal_level"], "start_class": r["start_class"], "split": "train", "log": rel, "upto": 0, "calls": 0,
                      "remaining": int(p["budget_B"]), "phase": "repair", "stratum": "T1s|repair|c0", "s_P": None, "k_used": None, "pool_source": "t1s"},
            "drift": drift, "failure": s.failure, "seconds": s.solver_seconds}


def main():
    src, out, nw = sys.argv[1], sys.argv[2], int(sys.argv[3])
    os.makedirs(out + "/starts", exist_ok=True)
    rows = [json.loads(l) for l in open(src)]
    assert all(r["problem"]["split"] == "train" for r in rows)
    with mp.get_context("spawn").Pool(nw) as pool:
        res = list(pool.imap_unordered(one, [(r, out) for r in rows], chunksize=4))
    E = sorted((r["entry"] for r in res if "entry" in r), key=lambda e: (e["topology"], e["prefix_id"]))
    assert len({e["prefix_id"] for e in E}) == len(E)
    with open(out + "/pool.jsonl", "w", newline="\n") as f:
        for e in E:
            f.write(json.dumps(e) + "\n")
    with open(out + "/POOL_SHA1.txt", "w", newline="\n") as f:
        for q in ["pool.jsonl"] + [e["log"] for e in E]:
            f.write(hashlib.sha1(open(f"{out}/{q}", "rb").read()).hexdigest() + "  " + q + "\n")
    C = collections.Counter
    d = [r["drift"] for r in res if "entry" in r]
    by = collections.defaultdict(C)
    for e in E:
        by[e["topology"]][str(e["goal_level"])] += 1
    s = {"tasks_in": len(rows), "entries": len(E), "left_out": [r for r in res if "entry" not in r], "topologies": len(by), "by_topology_goal": {t: dict(c) for t, c in sorted(by.items())},
         "start_class": dict(C(e["start_class"] for e in E)), "start_failures": sum(bool(r.get("failure")) for r in res),
         "reading_change_from_trace_max": max(d), "changed_over_1e-6": sum(x > 1e-6 for x in d), "solver_s": sorted(r["seconds"] for r in res if "entry" in r)[len(E) // 2]}
    json.dump(s, open(out + "/report.json", "w"), indent=1)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
