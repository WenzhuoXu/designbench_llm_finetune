"""cs4_value.py SCAN OUT NW [CELL ...] (through cs4_env.sh): the earliest qualifying hand-off of every archived own session (cs4_coll.value, the same
rule and valuers as the fresh collection). Repair ends at its first raw-feasible design; improve: the prefixes up to each clean feasible turn.
At a chain state of the pool the later prefixes are looked at too, up to the stored return (bar = the largest stored G at a horizon that covers
the calls used). OUT: one line per session with a clean feasible turn; a rerun resumes.
"""
import collections
import json
import multiprocessing as mp
import os
import sys
import time

import cs4_coll as C

E = C.E
POOL = "/project/community/wxu2/dopt_b1_9b/cs4_chainpool"


def one(o):
    v = {"cell": f"{o['family_id']}|{o['phase']}", "upto": o["upto0"], "vid": "", "s_P": o["obj0"], "bar": o.get("bar")}
    r = {"vid": o["cs"], "g": o["run"], "s": o["step"], "n": o["n_own"], "why": o["why"], "log": o["log"]}
    return C.value((v, r))


def chain_states():
    """(episode, decision) -> (chain state id, {k: best stored G})."""
    ep = {}
    out = {}
    for l in open(POOL + "/pool.jsonl"):
        e = json.loads(l)
        p = e["log"] if os.path.isabs(e["log"]) else f"{POOL}/{e['log']}"
        if p not in ep:
            ep[p] = json.loads(open(p, encoding="utf-8").readline())["episode_id"]
        b = {}
        for t in e["targets"]:
            b[int(t["k"])] = max(b.get(int(t["k"]), 0.0), float(t["G"]))
        out[(ep[p], int(e["upto"]))] = (e["prefix_id"], b)
    return out


def main():
    scan, out, nw = sys.argv[1], sys.argv[2], int(sys.argv[3])
    cells = set(sys.argv[4:])
    cs = chain_states()
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["log"] for l in open(out) if l.endswith("\n")}
    jobs, n = [], collections.Counter()
    for l in open(scan):
        o = json.loads(l)
        if "error" in o or not o["plain"] or o["first_feas"] is None or o["split"] != "train" or o["log"] in done:
            continue
        c = f"{o['family_id']}|{o['phase']}"
        if cells and c not in cells:
            continue
        x = cs.get((o["state"][0], o["state"][1]))
        o["cs"] = None
        if x is not None:
            c0 = o["turns"][0][1] - 1
            k = o["turns"][o["first_feas"]][1] - c0
            kk = [g for h, g in x[1].items() if h >= k]
            o["cs"], o["bar"] = x[0], max(kk) if kk else None
            n[c + " at a chain state"] += 1
        n[c] += 1
        jobs.append(o)
    print("to value", json.dumps(n), flush=True)
    jobs.sort(key=lambda o: (o["run"] == "imp1", o["state"], o["log"]))      # imp1 has no stored operator runs: last
    E._init("/project/community/wxu2/dopt_b1_9b/merged_fcr1g17")
    st, t0 = collections.Counter(), time.time()
    with mp.get_context("fork").Pool(nw) as pool, open(out, "a") as f:
        for i, r in enumerate(pool.imap_unordered(one, jobs, chunksize=4)):
            f.write(json.dumps(r) + "\n")
            st["err" if r.get("verr") else "passed" if r.get("upto1") is not None else "not"] += 1
            st["bar"] += bool(r.get("bar"))
            f.flush()
            if r.get("verr") and st["err"] <= 10:
                print(r["log"], r["verr"][-300:].replace("\n", " | "), flush=True)
            if i % 200 == 0:
                f.flush()
                print(i, round(time.time() - t0), json.dumps(st), flush=True)
    print("END", round(time.time() - t0), json.dumps(st), flush=True)


if __name__ == "__main__":
    main()
