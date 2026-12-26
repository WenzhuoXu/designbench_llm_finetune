"""cs4_need.py SCAN VALUES OUT_T1 NW (through cs4_env.sh, rs16_need.py's folder on PYTHONPATH): the T1pub operator runs that the archived improve sessions
not yet in VALUES still miss, for a trace CPU job (rs16_run.py's list). No operator run is made here."""
import json
import os
import sys
from multiprocessing import Pool

import mpr1_env as E
import rs16_need as N


def one(o):
    with open(o["log"], encoding="utf-8") as f:
        D = [r for r in map(json.loads, f) if r["type"] == "decision"]
    act = D[o["upto0"]]["outcome"].get("action_text")
    out, err = [], None
    for i, t in enumerate(o["turns"]):
        if t[2]:
            r = N.one({"id": 0, "log": o["log"], "upto0": o["upto0"], "upto1": o["upto0"] + i + 1, "action": act})
            out += [(i, k, rel, x) for k, rel, x in r["need"]]
            err = err or r["error"]
    return o["run"], out, err


def main():
    scan, vals, fout, nw = sys.argv[1:5]
    done = {json.loads(l)["log"] for l in open(vals) if l.endswith("\n")} if os.path.exists(vals) else set()
    J = [o for o in map(json.loads, open(scan)) if "error" not in o and o["plain"] and o["first_feas"] is not None and o["split"] == "train"
         and o["family_id"] == "T1pub" and o["phase"] == "improve" and o["log"] not in done]
    L, by, bad, S = {}, {}, [], 0
    with Pool(int(nw), initializer=E._init, initargs=(os.environ["MPR1_TOK"],)) as p:
        for run, need, err in p.imap_unordered(one, J, chunksize=8):
            if err:
                bad.append(err)
            S += bool(need)
            for i, k, rel, x in need:
                assert k == "T1", k
                if rel not in L or i < L[rel][0]:
                    L[rel] = (i, {"rel": rel, **x})
                by.setdefault(run, set()).add(rel)
    with open(fout + ".tmp", "w") as h:
        for rel, (i, x) in sorted(L.items(), key=lambda a: (a[1][0], a[0])):     # the runs of first turns first
            h.write(json.dumps(x) + "\n")
    os.replace(fout + ".tmp", fout)
    print(f"{len(J)} sessions, {S} miss a value; operator runs {len(L)}, by first turn index { {i: sum(v[0] == i for v in L.values()) for i in range(6)} }; "
          f"by run { {r: len(v) for r, v in by.items()} }; errors {len(bad)} {bad[:2]}")


if __name__ == "__main__":
    main()
