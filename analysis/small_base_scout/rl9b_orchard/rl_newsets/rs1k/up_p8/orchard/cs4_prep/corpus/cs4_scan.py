"""cs4_scan.py OUT NW RUN=DIR ... (bundle python through cs4_env.sh): the archived plain-prompt own sessions, one line each.

RUN=DIR: the rollout folder of a run (step*/<uid>__s<k>.jsonl, harness logs). Own turns = the decisions from the branch point on. A session
with a guided or chain reply in its own turns (ids not from the server) is counted and left out. Per session: state (episode branched from,
decision), problem, cell, own turns up to the first turn that cannot be a row (cs4_coll.clean's rule), per turn think tokens, call, node
feasible; first own feasible turn.
"""
import collections
import json
import multiprocessing as mp
import os
import sys


def clean(r):
    o, p = r["outcome"], r["reply"] or {}
    if p.get("think_end") != "closed":
        return "think " + str(p.get("think_end"))
    if p.get("finish_reason") != "stop":
        return "answer cut"
    return None if o["kind"] in ("solve", "archive") else o["kind"]


def scan(a):
    run, step, path = a
    try:
        H, feas0, own, obj0, plan = None, False, [], None, None
        with open(path, encoding="utf-8") as f:
            for l in f:
                r = json.loads(l)
                t = r["type"]
                if t == "header":
                    H, up = r, int((r.get("branch") or {}).get("at_decision") or 0)
                elif t == "supplied":
                    x = r["node"]["result"]
                    feas0 = feas0 or bool(x["feasible"])
                    obj0 = x["objective"] if obj0 is None else obj0
                elif t == "decision":
                    n = r.get("node")
                    if r["t"] < up:
                        feas0 = feas0 or bool(n and n["result"]["feasible"])
                    else:
                        own.append(r)
        p = H["problem"]
        fam = {"T1pub": "T1pub", "T2pub": "T2pub"}.get(p["family"], p["family"].split("_")[0].split(".")[0])
        ids = {str((r["reply"] or {}).get("ids_method")) for r in own}
        o = {"run": run, "step": step, "log": path, "problem_id": p["problem_id"], "family_id": fam, "split": p.get("split"), "phase": "improve" if feas0 else "repair",
             "state": [(H.get("branch") or {}).get("from_episode") or H["episode_id"], up], "upto0": up, "obj0": obj0, "n_own": len(own),
             "ckpt": sorted({str((r["actor"] or {}).get("checkpoint")) for r in own}), "k_recent": (H.get("context_cfg") or {}).get("k_recent"),
             "think_budget": H.get("think_budget_tokens"), "plain": ids <= {"['server', 'server']"}, "ids": sorted(ids)}
        turns, why = [], None
        for r in own:
            why = clean(r)
            if why:
                break
            n = r.get("node")
            turns.append([int(r["reply"]["think_tokens"]), int(r["outcome"]["call"]), bool(n and n["result"]["feasible"]), None if n is None else n["result"]["objective"]])
        o.update(turns=turns, why=why, first_feas=next((i for i, x in enumerate(turns) if x[2]), None))
        return o
    except Exception as e:                                          # noqa: BLE001
        return {"run": run, "step": step, "log": path, "error": repr(e)[:200]}


def main():
    out, nw = sys.argv[1], int(sys.argv[2])
    jobs = []
    for s in sys.argv[3:]:
        run, d = s.split("=", 1)
        for st in sorted(x for x in os.listdir(d) if x.startswith("step")):
            jobs += [(run, st, f"{d}/{st}/{x}") for x in os.listdir(f"{d}/{st}") if x.endswith(".jsonl")]
    print("sessions", len(jobs), flush=True)
    c = collections.Counter()
    with mp.Pool(nw) as pool, open(out + ".tmp", "w") as f:
        for i, o in enumerate(pool.imap_unordered(scan, jobs, chunksize=16)):
            f.write(json.dumps(o) + "\n")
            if "error" in o:
                c[(o["run"], "error")] += 1
                continue
            k = f"{o['family_id']}|{o['phase']}"
            c[(o["run"], k, "sessions")] += 1
            c[(o["run"], k, "not plain")] += not o["plain"]
            c[(o["run"], k, "first turn clean")] += bool(o["turns"])
            c[(o["run"], k, "feasible turn on a clean path")] += o["first_feas"] is not None
            if i % 5000 == 0:
                print(i, flush=True)
    os.replace(out + ".tmp", out)
    for k, n in sorted(c.items(), key=str):
        if n:
            print(*k, n)


if __name__ == "__main__":
    main()
