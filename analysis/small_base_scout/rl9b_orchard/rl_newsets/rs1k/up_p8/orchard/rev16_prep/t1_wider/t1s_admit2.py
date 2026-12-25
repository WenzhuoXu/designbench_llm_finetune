"""t1s_admit2.py RECORDS.jsonl.gz OUT_DIR WORKERS (after t1s_admit.py; REV16_ORDER.md "T1 wider pool", cell T1s): the op-amp topologies.

The stored SlicEnv read only the bias current (and the capacitor) of the 17 op-amp netlists, so the feasible design a record holds is a bias current
measured at the W and L of another row of the same group (scripts/fill_t1_records.py: readings are shared by the group's pool, keyed by the
parameters the environment knew). The full sizing is completed here from the rows it can come from:
  a  the published initial state of a row of the group whose bias current (and capacitor) equal the stored design's
  b  the W and L of the group's first row (the sweep's environment) with the stored values
completed = a full sizing whose re-solved power equals the stored one (relative 1e-6). A task enters when a completed design, or the published
initial state of another Standard training row of its topology, passes SLIC's rule for the task's targets (dopt_rl/t1s_env.py verdict).
OUT_DIR/part2.jsonl   the rows of t1s_admit.py that this pass changes, same fields plus proof (completed | published start)
OUT_DIR/summary.json  counts over both passes; OUT_DIR/tasks.jsonl  the admitted problems with their start readings."""
import collections
import gzip
import json
import multiprocessing as mp
import sys

import t1s_admit as A


def solve(a):
    key, prob, d = a
    from dopt.families import make_env
    from dopt_rl import t1s_env  # noqa: F401
    env = make_env("T1s")
    env.load(prob)
    r = env.solve(d)
    n = r.diagnostics.get("native") or {}
    return key, None if r.failure else {"values": n["values"], **n["eval"]}


def passes(T, prob, m):
    if m is None:
        return False
    cons, _ = T.verdict(prob["constraints"], m["values"], m["valid"], m["inband_flatness_db"], m["phase_margin_status"])
    return all(c.satisfied for c in cons)


def main():
    from dopt_rl import t1s_env as T
    src, out, nw = sys.argv[1], sys.argv[2], int(sys.argv[3])
    import glob
    first = {}
    for f in sorted(glob.glob(out + "/part_*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            first[r["row_id"]] = r
    recs, group = {}, collections.defaultdict(list)
    for l in gzip.open(src, "rt"):
        r = json.loads(l)
        for k in ("witness_pool", "prior_evals", "reading0"):
            r.pop(k, None)
        top = r["spec"]["source_design0"]["topology"]
        group[r["group_id"]].append(r["source"]["row_id"])
        recs[r["source"]["row_id"]] = r
    frag = {i for i, r in recs.items() if any(T.GROUP.match(p) for q in r["spec"]["source_design0"]["tunable"].values() for p in q)}
    std = [i for i in frag if recs[i]["source"]["cohort"] == "standard"]
    P = {i: T.problem_of(recs[i]) for i in std}
    jobs, cand = {}, {}
    for i in std:
        jobs[("start", i)] = (("start", i), P[i], P[i]["design0"])
    n_a = collections.Counter()
    for i in std:
        w = recs[i].get("witnesses_private") or {}
        for n in ("ordinary", "better"):
            s = (w.get(n) or {}).get("design")
            if not s:
                continue
            g = group[recs[i]["group_id"]]
            sib = [j for j in g if recs[j]["design0"]["params"] == s["params"]] + [g[0]]
            for j in dict.fromkeys(sib):
                k = ("full", recs[i]["group_id"], j, json.dumps(s["params"], sort_keys=True))
                if k not in jobs:
                    pj = P[j] if j in P else T.problem_of(recs[j])
                    jobs[k] = (k, pj, T.full_design(pj, s))
                cand.setdefault(i, []).append((k, float(w[n]["objective"])))
    print(len(std), "Standard op-amp tasks,", len(jobs), "sizings to solve", flush=True)
    with mp.get_context("spawn").Pool(nw) as pool:
        M = dict(pool.imap_unordered(solve, list(jobs.values()), chunksize=4))
    by_top = collections.defaultdict(list)
    for i in std:
        by_top[recs[i]["spec"]["source_design0"]["topology"]].append(i)
    cnt, add = collections.defaultdict(collections.Counter), []
    for i in std:
        top = recs[i]["spec"]["source_design0"]["topology"]
        comp = [k for k, o in cand.get(i, []) if M[k] and M[k]["values"]["power_uW"] and abs(M[k]["values"]["power_uW"] - o) <= 1e-6 * o]
        c_ok = any(passes(T, P[i], M[k]) for k in comp)
        other = [j for j in by_top[top] if j != i and passes(T, P[i], M[("start", j)])]
        own = passes(T, P[i], M[("start", i)])
        c = cnt[top]
        has = i in cand
        c["tasks"] += 1
        c["with stored design"] += has
        c["completed"] += has and bool(comp)
        c["completed passes"] += has and c_ok
        c["another start passes"] += has and bool(other)
        c["no stored design, another start passes"] += (not has) and bool(other)
        c["own start passes"] += own
        r = first.get(i)
        if has and (c_ok or other or r["admitted"]) and not own:
            c["admitted"] += 1
            c["admitted in pass 1"] += r["admitted"]
            if not r["admitted"]:
                p = P[i]
                r = dict(r, admitted=True, why=None, proof="completed" if c_ok else "published start")
                r["problem"] = p
                add.append(r)
    from dopt.families import make_env
    env = make_env("T1s")
    for r in add:
        env.load(r["problem"])
        s = env.solve(r["problem"]["design0"])
        assert not s.feasible
        r["problem"]["reading0"] = {"result": s.to_json(), "text": env.render(s)}
    with open(out + "/part2.jsonl", "w") as f:
        for r in add:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({t: dict(c) for t, c in sorted(cnt.items())}, indent=1))
    print("all op-amp tasks", dict(sum(cnt.values(), collections.Counter())))
    rows = list({**first, **{r["row_id"]: r for r in add}}.values())
    s = A.summary(rows, len([1 for r in recs.values() if r["source"]["cohort"] == "standard"]))
    s["op_amp"] = {t: dict(c) for t, c in sorted(cnt.items())}
    json.dump(s, open(out + "/summary.json", "w"), indent=1)
    with open(out + "/tasks.jsonl", "w") as f:
        for r in sorted((r for r in rows if r["admitted"]), key=lambda r: r["row_id"]):
            f.write(json.dumps({"row_id": r["row_id"], "topology": r["topology"], "goal_level": r["goal_level"], "start_class": r["start_class"], "problem": r["problem"]}) + "\n")
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
