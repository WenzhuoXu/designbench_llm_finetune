"""scan_t1pub.py OUT WORKERS: every evaluated design of the nine T1pub training circuits in the stored training episodes, one line per distinct design
(circuit, key): params, objective, feasible, the decision's actor, first source; and one line per accepted edit (circuit, stage, actor, action text,
feasibility of parent and child). Reads rollouts only of split "train" problems of family T1pub."""
import collections
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

R9 = "/project/community/wxu2/dopt_b1_9b"
OUT, NW = sys.argv[1], int(sys.argv[2])
STAGES = {"path": ["rs1k", "rs1k2", "t4d1p", "rs1k3", "imp1", "pkb1", "fcr1"], "tlc": ["tlc17", "tlc17b"],
          "side": ["txr1", "exr1", "cbr1", "mfr1", "sgo1", "sgo1L", "gpk1", "gpk1c2", "gpk1g", "mpr1", "cbd1e"]}


def one(d):
    des, ed, nf = {}, [], 0
    st = d[len(R9) + 1:].split("/")[0]
    for e in os.scandir(d):
        if not e.name.endswith(".jsonl"):
            continue
        with open(e.path, encoding="utf-8") as f:
            h = f.readline()
            if '"family": "T1pub"' not in h[:3000] or '"split": "train"' not in h[:3000]:
                continue
            nf += 1
            H = json.loads(h)
            c = H["problem_id"][6:]
            feas = {}
            for l in f:
                try:
                    r = json.loads(l)
                except ValueError:
                    continue
                if r.get("type") not in ("supplied", "decision"):
                    continue
                n = r.get("node") or {}
                res = n.get("result") or {}
                if not n.get("key") or not res:
                    continue
                ok = bool(res.get("feasible"))
                feas[n["id"]] = (ok, n["key"])
                a = (r.get("actor") or {}).get("actor_id") if r["type"] == "decision" else "supplied"
                k = c + "|" + n["key"]
                src = (st, a, os.path.relpath(e.path, R9), n["id"])
                if k not in des or (des[k]["actor"] != "b1_learner" and a == "b1_learner"):
                    des[k] = {"c": c, "key": n["key"], "feasible": ok, "objective": res.get("objective"), "params": (n.get("design") or {}).get("params"),
                              "stage": st, "actor": a, "log": src[2], "node": n["id"], "n": 1}
                else:
                    des[k]["n"] += 1
                if r["type"] == "decision" and n.get("action_text"):
                    ed.append((c, st, a, n["action_text"], feas.get(n.get("parent"), (None, None))[1], n["key"], feas.get(n.get("parent"), (None,))[0], ok))
    return d, nf, des, sorted(set(ed), key=str)


def main():
    dirs = []
    for g, ss in STAGES.items():
        for s in ss:
            for sub in ("rollouts_gpg", "rollouts_tlc", "rollouts_gpk", "rollouts_mpr", "rollouts_sgo", "rollouts_cbd"):
                p = os.path.join(R9, s, sub)
                if os.path.isdir(p):
                    dirs += [e.path for e in os.scandir(p) if e.is_dir()]
    dirs.append(R9 + "/pool_pkb1/episodes")
    D, E, files = {}, set(), collections.Counter()
    with ProcessPoolExecutor(NW) as ex:
        for d, nf, des, ed in ex.map(one, sorted(dirs), chunksize=1):
            st = d[len(R9) + 1:].split("/")[0]
            files[st] += nf
            for k, v in des.items():
                v["stages"] = [st]
                if k not in D:
                    D[k] = v
                else:
                    o = D[k]
                    n, ss = o["n"] + v["n"], sorted(set(o["stages"]) | {st})
                    if o["actor"] != "b1_learner" and v["actor"] == "b1_learner":
                        D[k] = v
                    D[k]["n"], D[k]["stages"] = n, ss
            E |= set(map(tuple, ed))
    with open(OUT + "_designs.jsonl", "w") as f:
        for v in D.values():
            f.write(json.dumps(v) + "\n")
    with open(OUT + "_edits.jsonl", "w") as f:
        for v in sorted(E, key=str):
            f.write(json.dumps(v) + "\n")
    print("T1pub episode files per stage", dict(files))
    grp = {s: g for g, ss in STAGES.items() for s in ss}
    grp["pool_pkb1"] = "pool"
    T = collections.defaultdict(collections.Counter)
    for v in D.values():
        T[v["c"]]["designs"] += 1
        if v["feasible"]:
            T[v["c"]]["feasible"] += 1
            T[v["c"]]["feasible, actor " + str(v["actor"])] += 1
            for g in {grp[s] for s in v["stages"]}:
                T[v["c"]]["feasible, seen in " + g] += 1
            if v["actor"] == "b1_learner":
                T[v["c"]]["learner feasible, first in " + grp[v["stage"]]] += 1
    for c in sorted(T):
        print(c, dict(sorted(T[c].items())))
    print("edits", len(E), dict(collections.Counter((e[0]) for e in E)))


if __name__ == "__main__":
    main()
