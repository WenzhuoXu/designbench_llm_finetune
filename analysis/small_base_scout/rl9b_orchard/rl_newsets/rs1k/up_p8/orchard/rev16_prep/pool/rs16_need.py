"""rs16_need.py IN OUT_T4 OUT_T1 WORKERS (through rs16_env.sh): the T4 finishes and T1pub operator runs the value pass of the windows in IN
still misses, without making them. T4 line {rel, problem_id, design, key, raw}; T1pub line as mpr1_req.py. need_problems.json holds the
T4 problem records once."""
import json
import os
import sys
from multiprocessing import Pool

import mpr1_env as E
from dopt_rl import t1tree, t4val

NEED, PROB = [], {}
_real = t1tree.value


def _t1(env, problem, design, start, design_key=None):
    key = design_key or env.key(design)
    p = t1tree.lookup(env, problem, key)
    if p is None:
        return _real(env, problem, design, start, design_key=key)
    NEED.append(("T1", os.path.relpath(p, os.environ["DOPT_T1P_CACHE"]), {"problem": problem, "family": problem["family"], "design": design, "design_key": key,
                                                                         "start": start.to_json()}))
    return {"best_obj": start.objective, "best_design": design, "calls": 0, "start_obj": start.objective, "start_feasible": True}


def _t4(problem, n):
    p = t4val._path(problem["problem_id"], n.key)
    o = t4val._read(p)
    if o is not None:
        return o
    PROB[problem["problem_id"]] = problem
    NEED.append(("T4", os.path.relpath(p, os.environ["DOPT_T4D1_FIN_CACHE"]), {"problem_id": problem["problem_id"], "design": n.design, "key": n.key,
                                                                              "raw": float(n.result.objective)}))
    return {"objective": 1.0, "residual": 0.0}


t1tree.value, t4val.finished = _t1, _t4


def one(q):
    NEED.clear()
    PROB.clear()
    try:
        E._value(q)
        err = None
    except Exception as e:                                       # noqa: BLE001
        err = repr(e)[:300]
    return {"id": q["id"], "need": list(NEED), "prob": dict(PROB), "error": err}


def main():
    fin, o4, o1, nw = sys.argv[1:5]
    qs = [json.loads(l) for l in open(fin, encoding="utf-8")]
    N, P, w, bad = {"T4": {}, "T1": {}}, {}, 0, []
    with Pool(int(nw), initializer=E._init, initargs=(os.environ["MPR1_TOK"],)) as p:
        for r in p.imap_unordered(one, qs, chunksize=8):
            w += bool(r["need"])
            if r["error"]:
                bad.append(r["error"])
            P.update(r["prob"])
            for k, rel, x in r["need"]:
                N[k][rel] = {"rel": rel, **x}
    for f, k in ((o4, "T4"), (o1, "T1")):
        with open(f + ".tmp", "w") as h:
            for rel in sorted(N[k]):
                h.write(json.dumps(N[k][rel]) + "\n")
        os.replace(f + ".tmp", f)
    json.dump(P, open(os.path.dirname(os.path.abspath(o4)) + "/need_problems.json", "w"))
    print(f"{len(qs)} windows, {w} miss a value; T4 finishes {len(N['T4'])}, T1pub operator runs {len(N['T1'])}; errors {len(bad)} {bad[:2]}")


if __name__ == "__main__":
    main()
