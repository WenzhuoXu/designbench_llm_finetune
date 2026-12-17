"""pkb1 (coordinator 12-17 00:30, STAGE6_GEMINI.md 2.1 item 1 with PATH.md amendment 1): v4.2-format train records for the
40 unused v4 train-group boards admitted to stage 6.

Scope: method and data only.

Boards: the 42 of T4D1_ITEMS_20261214.md section 4 whose verdict is "passes" (chk_verdict.json on rev2), minus 0087 and
0040, which the same section names as sitting in the range of the two boards plan A8 drops (0048 -0.70 K, 0070 -3.06 K).
No other threshold is applied. 0001 (no ordinary) and 0008 (left v4.2 on 12-13) are not in the list.
Record = the board's T4_snapshot_116 record with the fields a v4.2 relabel changes (v42_final/train.jsonl against the
snapshot: reading0, relabel, set, solve_seconds_design0, solver, witnesses_private), each set here:
  solver                 the v4.2 train file's solver field (rev2)
  set                    "v4.2"
  reading0               {"result", "text"} of the rev2 solve of design0 (dopt.families.common.reading)
  solve_seconds_design0  that solve's solver seconds
  witnesses_private      ordinary: the snapshot's ordinary design with its rev2 objective from T4D1_ITEMS section 4; no
                         `better` label (no rev2 label search ran on these boards; RL never reads witnesses_private)
  relabel                as v4.2 (old reading0 / old witnesses of the snapshot) plus "built" naming this build.
The rule is first applied to every v4.2 train board of the train file (snapshot -> rebuilt reading0) and the rebuilt
reading0 result must equal the stored one (objective, feasibility, constraint values to 1e-9 relative): the build
writes nothing otherwise.
usage: python build_t4new.py SNAPSHOT V42_TRAIN OUT.jsonl     (PYTHONPATH = harness_rs1)
"""
import copy
import json
import sys

from dopt.families import load_env
from dopt.families.common import reading

ORD_R2 = {"0003": 68.39, "0007": 6.314, "0009": 5.101, "0011": 9.353, "0013": 101.4, "0019": 7.465, "0021": 53.59,
          "0023": 5.369, "0027": 5.81, "0028": 3.401, "0029": 53.63, "0033": 5.02, "0041": 7.517, "0043": 36.21,
          "0045": 75.57, "0047": 6.395, "0049": 7.18, "0052": 45.77, "0053": 3.833, "0054": 6.771, "0055": 7.231,
          "0061": 14.68, "0063": 9.665, "0067": 9.327, "0073": 10.7, "0074": 69.09, "0077": 10.04, "0079": 32.08,
          "0081": 6.676, "0083": 4.583, "0085": 88.06, "0093": 12.94, "0096": 5.632, "0099": 77.2, "0103": 44.98,
          "0105": 12.95, "0107": 5.758, "0113": 43.33, "0115": 76.17, "0119": 5.248}
REPAIR = {"0028", "0052", "0054", "0074", "0096"}       # bare starts (T4D1_ITEMS section 4); the other 35 are headroom


def rebuild(snap, solver=None):
    """solver: the rev2 solver field = the snapshot's, with the settings and revision ThermalEnvR2.load sets (the
    board's own mesh size kept); the stored v4.2 records carry exactly that field (checked below)."""
    r = copy.deepcopy(snap)
    r.pop("reading0", None)
    env = load_env(r)
    r["solver"] = copy.deepcopy(env.solver)
    res = env.solve(r["design0"])
    return r, env, res


def close(a, b):
    return a is None and b is None or (a is not None and b is not None and abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(b))))


def main():
    snap_p, v42_p, out_p = sys.argv[1:4]
    snap = {}
    for line in open(snap_p):
        r = json.loads(line)
        snap[r["problem_id"]] = r
    v42 = [json.loads(line) for line in open(v42_p) if line.strip()]
    for x in v42:                                       # the rule reproduces every stored v4.2 train reading0
        _r, _env, res = rebuild(snap[x["problem_id"]])
        if json.dumps(_r["solver"], sort_keys=True) != json.dumps(x["solver"], sort_keys=True):
            sys.exit("rebuilt solver field of %s differs from the stored v4.2 record" % x["problem_id"])
        st = x["reading0"]["result"]
        j = res.to_json()
        ok = (close(j["objective"], st["objective"]) and bool(j["feasible"]) == bool(st["feasible"])
              and len(j["constraints"]) == len(st["constraints"])
              and all(close(c["value"], s["value"]) for c, s in zip(j["constraints"], st["constraints"])))
        if not ok:
            sys.exit("rebuilt reading0 of %s differs from the stored v4.2 record" % x["problem_id"])
    print("rule reproduces the stored reading0 of %d v4.2 train boards" % len(v42), flush=True)
    taken = {x["problem_id"] for x in v42}
    out = []
    for b in sorted(ORD_R2):
        pid = "T4_board_" + b
        s = snap[pid]
        assert s["split"] == "train" and pid not in taken, pid
        assert (s.get("start") == "repair") == (b in REPAIR), (pid, s.get("start"))
        r, env, res = rebuild(s)
        assert bool(res.feasible) == (b not in REPAIR), (pid, res.feasible)
        r["set"] = "v4.2"
        r["reading0"] = reading(env, res)
        r["solve_seconds_design0"] = float(res.solver_seconds or 0.0)
        so = (s.get("witnesses_private") or {}).get("ordinary") or {}
        sb = (s.get("witnesses_private") or {}).get("better") or {}
        r["witnesses_private"] = {"ordinary": {"objective": ORD_R2[b], "design": so.get("design"),
                                               "source": "T4D1_ITEMS_20261214.md section 4 (rev2 chk reading)"}}
        r0 = (s.get("reading0") or {}).get("result") or {}
        r["relabel"] = {"set": "v4.2", "from": "v4 pool record (t4_thermal.make_problem v1, calibrated on the superseded solver)",
                        "solver_revision": r["solver"]["revision"], "replaces": [],
                        "old_reading0": {"feasible": r0.get("feasible"), "objective": r0.get("objective")},
                        "old_witnesses": {"ordinary": so.get("objective"), "better": sb.get("objective")},
                        "built": "pkb1 stage 6 (12-17): reading0 solved on rev2; no better label"}
        out.append(r)
    with open(out_p + ".tmp", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    import os
    os.replace(out_p + ".tmp", out_p)
    print("wrote %d records (%d headroom, %d repair) to %s" % (len(out), sum(1 for r in out if r["start"] != "repair"),
                                                                sum(1 for r in out if r["start"] == "repair"), out_p))


if __name__ == "__main__":
    main()
