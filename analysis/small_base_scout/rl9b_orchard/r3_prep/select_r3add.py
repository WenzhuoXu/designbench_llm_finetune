"""r3 item 4: the already generated, unused, eligible v4 problems as extra train problems (coordinator 12-07 13:25).

Rule (the eligibility and output transformation of dopt/scripts/build_v4.py cmd_select, commit 55159df):
  pool       every generated v4 pool file of the family (v4/pool/<F>_*.jsonl and the snapshot / pool files in v4/<F>/),
             de-duplicated by problem_id (first file wins; a duplicate with a different design0_key is reported)
  eligible   witnesses_ok (both witnesses feasible, better strictly better) and start in (repair, headroom)
  unused     problem_id in none of v4 train / v4 heldout / the held-out files of record (v4.1 T1/T3/T4 heldout,
             v4.1 T4 heldout_rev2, v4 T2 heldout), and group_id in none of their groups
  written    every unused eligible problem, with split "train", prior_evals [], set "v4" (cmd_select's own fields),
             to <out>/<F>/train_r3add.jsonl, in sha256(problem_id) order
Reported per family: counts by start, groups, and how many new problems sit in groups the 200 train problems
(the SFT / pool_v1_9b problems) never used, also against pilot1's groups.

  python3 select_r3add.py OUT_DIR
CPU, reads only."""
import glob
import hashlib
import json
import os
import sys
from collections import Counter

V4 = "/trace/scratch/biosimmlab/wxu2/dopt/data/families/v4"
FAMS = ("T1", "T2", "T3", "T4")
# held-out files of record (drc /home/wxu/dopt_9b/meas/data/v4.1, read 12-07 14:50): groups and problem ids
HELD_RECORD = {
    "T1": (["T1/Peng_ACBC_Pin_3", "T1/Tan_CLIA_Pin_3", "T1/ldo_simple"],
           "T1_Tan_CLIA_Pin_3_0177 T1_ldo_simple_0181 T1_Peng_ACBC_Pin_3_0153 T1_ldo_simple_0201 T1_Peng_ACBC_Pin_3_0173 "
           "T1_Tan_CLIA_Pin_3_0097 T1_ldo_simple_0041 T1_Tan_CLIA_Pin_3_0077 T1_ldo_simple_0161 T1_Tan_CLIA_Pin_3_0117"),
    "T2": (["T2/naca4/NACA 0417", "T2/naca4/NACA 1214", "T2/naca4/NACA 1510", "T2/naca4/NACA 2415", "T2/naca4/NACA 2515",
            "T2/naca4/NACA 2518", "T2/naca4/NACA 4313", "T2/naca4/NACA 4518", "T2/naca4/NACA 5509", "T2/naca4/NACA 5517"],
           "T2_naca_0012 T2_naca_0200 T2_naca_0192 T2_naca_0038 T2_naca_0086 T2_naca_0078 T2_naca_0246 T2_naca_0053 "
           "T2_naca_0080 T2_naca_0160"),
    "T3": (["T3/bridge/nbay5", "T3/bridge/nbay6", "T3/cantilever/nbay4", "T3/cantilever/nbay5", "T3/tower/nbay5"],
           "T3_bridge_0227 T3_cantilever_0118 T3_tower_0243 T3_bridge_0155 T3_cantilever_0244 T3_bridge_0011 "
           "T3_cantilever_0316 T3_tower_0333 T3_bridge_0086 T3_cantilever_0259"),
    "T4": (["T4/zone0/n5", "T4/zone0/n7", "T4/zone1/n7", "T4/zone3/n7"],      # heldout.jsonl and heldout_rev2.jsonl alike
           "T4_board_0044 T4_board_0018 T4_board_0024 T4_board_0014 T4_board_0084 T4_board_0091 T4_board_0025 "
           "T4_board_0051 T4_board_0057 T4_board_0031"),
}


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def start_of(r):
    return r.get("start") or (r.get("generator") or {}).get("start")


def witnesses_ok(r):
    w = r.get("witnesses_private") or {}
    o, b = w.get("ordinary"), w.get("better")
    if not (o and b and o.get("feasible") and b.get("feasible")):
        return False
    if o.get("objective") is None or b.get("objective") is None:
        return False
    if r["objective"]["direction"] == "min":
        return b["objective"] < o["objective"]
    return b["objective"] > o["objective"]


def rows(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


out = sys.argv[1]
report = {}
for F in FAMS:
    files = sorted(glob.glob(f"{V4}/pool/{F}_*.jsonl")) + sorted(
        p for p in glob.glob(f"{V4}/{F}/*.jsonl") if os.path.basename(p) not in ("train.jsonl", "heldout.jsonl"))
    pool, key0, dup_diff, per_file = {}, {}, [], {}
    for p in files:
        n_new = 0
        for r in rows(p):
            pid = r["problem_id"]
            if pid in pool:
                if r.get("design0_key") != key0[pid]:
                    dup_diff.append([pid, os.path.basename(p)])
                continue
            pool[pid], key0[pid] = r, r.get("design0_key")
            n_new += 1
        per_file[os.path.basename(p)] = n_new
    train, held = rows(f"{V4}/{F}/train.jsonl"), rows(f"{V4}/{F}/heldout.jsonl")
    rec_groups, rec_ids = HELD_RECORD[F]
    taken = {r["problem_id"] for r in train + held} | set(rec_ids.split())
    held_groups = {r["group_id"] for r in held} | set(rec_groups)
    train_groups = {r["group_id"] for r in train}
    ready = json.load(open(f"{V4}/{F}/READY"))
    pilot_groups = set(ready.get("pilot1_groups") or [])
    elig = [r for r in pool.values() if witnesses_ok(r) and start_of(r) in ("repair", "headroom")]
    new = [r for r in elig if r["problem_id"] not in taken and r["group_id"] not in held_groups]
    in_held_group = [r["problem_id"] for r in elig if r["problem_id"] not in taken and r["group_id"] in held_groups]
    new.sort(key=lambda r: sha(r["problem_id"]))
    os.makedirs(f"{out}/{F}", exist_ok=True)
    with open(f"{out}/{F}/train_r3add.jsonl", "w") as fo:
        for r in new:
            r = dict(r)
            r["split"] = "train"
            r["prior_evals"] = []
            r["set"] = "v4"
            fo.write(json.dumps(r) + "\n")
    g_new = Counter(r["group_id"] for r in new)
    unseen = {g: n for g, n in g_new.items() if g not in train_groups}
    report[F] = {
        "pool_files": per_file, "pool_unique": len(pool), "dup_with_other_design0": dup_diff[:5],
        "eligible": len(elig), "train_in_pool": sum(1 for r in train if r["problem_id"] in pool),
        "heldout_record_in_pool": sum(1 for i in rec_ids.split() if i in pool),
        "excluded_held_group": len(in_held_group),
        "new": len(new), "new_by_start": dict(Counter(start_of(r) for r in new)),
        "new_groups": len(g_new), "train_groups": len(train_groups), "heldout_groups": sorted(held_groups),
        "new_in_groups_unseen_by_train": sum(unseen.values()), "unseen_groups": dict(sorted(unseen.items())),
        "new_in_groups_unseen_by_train_or_pilot1": sum(n for g, n in unseen.items() if g not in pilot_groups),
        "new_by_group": dict(sorted(g_new.items())),
    }
    assert not ({r["group_id"] for r in new} & held_groups)
json.dump(report, open(f"{out}/select_report.json", "w"), indent=1)
for F, r in report.items():
    print(F, {k: r[k] for k in ("pool_unique", "eligible", "train_in_pool", "heldout_record_in_pool", "excluded_held_group",
                                "new", "new_by_start", "new_groups", "train_groups", "new_in_groups_unseen_by_train",
                                "new_in_groups_unseen_by_train_or_pilot1", "dup_with_other_design0")})
    print("   unseen groups:", r["unseen_groups"])
    print("   files:", r["pool_files"])
