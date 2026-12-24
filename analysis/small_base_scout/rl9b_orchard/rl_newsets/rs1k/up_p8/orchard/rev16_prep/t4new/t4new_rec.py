"""t4new_rec.py GEN_DIR V42_TRAIN CHK_0011 OUT.jsonl (PYTHONPATH = harness_v42): member records of the new T4 boards (REV16_ORDER.md, T4 board
pool), from t4new_gen.py's index files up to the first index that has none.

Membership on the current solver
  (a) the start reads as specified: a repair start is infeasible, a headroom start feasible;
  (b) `ordinary` exists and is feasible;
  (c) the start without hardware is infeasible and the generator's no-hardware layout misses the limit by at least the miss of 0011,
      the closest board admitted when the pool grew from 50 to 88 (stored -5.1393 K, written 5.14);
  (d) is read on the board's 27B episode by t4new_val.py.
Record = build_t4new.py's: the generator's record with solver, reading0, solve_seconds_design0 of the current solver, set "v4.2",
`ordinary` = the generator's uniform-sheet witness re-made on the current solver; `better` is added by t4new_val.py.
"""
import collections
import copy
import glob
import json
import os
import sys


def main():
    gen, v42, c11, out = sys.argv[1:5]
    from dopt.families.common import reading
    from dopt.families.t4_thermal_r2 import load_env_r2
    lim = json.load(open(c11))["nohw_layout"]["margin_K"]
    ref = json.loads(open(v42).readline())
    env = load_env_r2(ref, strict=False)
    have = {int(os.path.basename(f)[:5]) for f in glob.glob(gen + "/idx/*.json")}
    old = {}
    if os.path.exists(out):
        old = {r["problem_id"]: r for r in map(json.loads, open(out))}
    N, rows, i, secs, rsec = collections.Counter(), [], min(have), [], []
    first = i
    while i in have:
        o = json.load(open(f"{gen}/idx/{i:05d}.json"))
        i += 1
        secs.append(o["gen_s"])
        N["indices"] += 1
        if o.get("error"):
            N["generator gave no board" if "no acceptable problem" in o["error"] else "error: " + o["error"][:80]] += 1
            continue
        if o.get("heldout_group"):
            N["held-out group"] += 1
            continue
        rsec.append(o["read_s"])
        c, r = o["chk"], o["record"]
        n = "n" + r["group_id"].rsplit("/n", 1)[1]
        why = None
        if bool(c["design0"]["feasible"]) != (o["start"] == "headroom"):
            why = "(a) start reading"
        elif not c["ordinary"] or not c["ordinary"].get("feasible"):
            why = "(b) no ordinary"
        elif c["nohw_start"]["feasible"] or c["nohw_layout"]["feasible"]:
            why = "(c) feasible without hardware"
        elif c["nohw_layout"]["margin_K"] > lim:
            why = "(c) miss below 5.14 K"
        N[f"{n} {'member (a)-(c)' if why is None else why}"] += 1
        if why:
            continue
        if r["problem_id"] in old:
            rows.append(old[r["problem_id"]])
            continue
        x = copy.deepcopy(r)
        w0, r0 = r.get("witnesses_private") or {}, (r.get("reading0") or {}).get("result") or {}
        x.pop("reading0", None)
        env = load_env_r2(x, strict=False)
        x["solver"] = copy.deepcopy(env.solver)
        res = env.solve(x["design0"])
        x["set"], x["reading0"], x["solve_seconds_design0"] = "v4.2", reading(env, res), float(res.solver_seconds or 0.0)
        od = c["ordinary"]
        x["witnesses_private"] = {"ordinary": {k: od[k] for k in ("objective", "design", "feasible", "worst", "construction", "key")}}
        x["relabel"] = {"set": "v4.2", "from": "t4_thermal.make_problem v1, calibrated on the superseded solver", "solver_revision": x["solver"]["revision"],
                        "replaces": [], "old_reading0": {"feasible": r0.get("feasible"), "objective": r0.get("objective")},
                        "old_witnesses": {k: (w0.get(k) or {}).get("objective") for k in ("ordinary", "better")},
                        "nohw_layout_margin_K": c["nohw_layout"]["margin_K"], "built": "rev16 board pool (12-24)"}
        rows.append(x)
    assert all(set(ref["solver"]) == set(x["solver"]) and ref["solver"]["revision"] == x["solver"]["revision"] for x in rows)
    with open(out + ".tmp", "w") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")
    os.replace(out + ".tmp", out)
    s = sorted(secs)
    print(f"indices {first}-{i - 1}; generation s a board: median {s[len(s) // 2]}, mean {sum(s) / len(s):.0f}, max {s[-1]}; reading s median {sorted(rsec)[len(rsec) // 2]}")
    for k, v in sorted(N.items()):
        print(f"  {k}: {v}")
    print("members (a)-(c):", len(rows), dict(sorted(collections.Counter(x["group_id"][3:] for x in rows).items())))


if __name__ == "__main__":
    main()
