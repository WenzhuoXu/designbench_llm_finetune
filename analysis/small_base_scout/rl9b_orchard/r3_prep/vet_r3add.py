"""Data vetting of r3 item 4 (coordinator 12-07 15:05): the unused eligible v4 train problems against the 200 train
problems of the SFT teacher episodes / pool_v1_9b and the 40 held-out problems of record. CPU, reads only.

  python3 vet_r3add.py R3ADD_DIR POOL_V1_DIR OUT_JSON

Per family:
  (a) groups of the selected problems and problems per group (selected = select_r3add.py; admitted = in pool_r3_9b)
  (b) each group: seen (holds one of the 200 train problems) or new
  (c) held-out: the 40 problems' groups, overlap with the selected problems' groups and with the 200's groups
  (d) defects, from each record's own reading0 / witnesses / design0_key and the add-on pool entry:
      start label vs reading0 (repair must be infeasible, headroom feasible), non-finite reading0 values,
      headroom start already at or past the better witness (no headroom against the reference), gap of design #0
      to the better witness in units of s_P, design0_key repeated inside the set or shared with a train / held-out
      problem, add-on entry phase vs start, s_P and prompt length."""
import glob
import json
import math
import os
import sys
from collections import Counter, defaultdict

V4 = "/trace/scratch/biosimmlab/wxu2/dopt/data/families/v4"
ADD, V1, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
FAMS = ("T1", "T2", "T3", "T4")
import ast  # noqa: E402

_src = ast.parse(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "select_r3add.py")).read())
HELD_RECORD = next(ast.literal_eval(n.value) for n in _src.body                 # the held-out files of record
                   if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "HELD_RECORD")


def rows(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def feasible_of(res):
    cs = res.get("constraints") or []
    if res.get("feasible") is not None:
        return bool(res["feasible"])
    return bool(cs) and all(finite(c.get("margin")) and c["margin"] >= 0.0 for c in cs)


def all_v4(F):
    """Every v4 record of the family by problem_id (pool files, family dir files), first file wins."""
    out = {}
    for p in sorted(glob.glob(f"{V4}/pool/{F}_*.jsonl")) + sorted(glob.glob(f"{V4}/{F}/*.jsonl")):
        for r in rows(p):
            out.setdefault(r["problem_id"], r)
    return out


v1 = rows(f"{V1}/pool.jsonl")
v1_init = [e for e in v1 if e.get("source") == "initial"]
add_pool = {e["problem_id"]: e for e in rows(f"{ADD}/pool_add/pool.jsonl")}
admitted = {e["problem_id"] for e in rows(f"{V1.rsplit('/', 1)[0]}/pool_r3_9b/pool.jsonl") if e.get("source") == "initial"}
rep = {}
for F in FAMS:
    recs = all_v4(F)
    sel = rows(f"{ADD}/problems/{F}/train_r3add.jsonl")
    train_ids = sorted({e["problem_id"] for e in v1_init if e["family_id"] == F})
    v4_train = {r["problem_id"] for r in rows(f"{V4}/{F}/train.jsonl")}
    held_groups_rec, held_ids = HELD_RECORD[F][0], HELD_RECORD[F][1].split()
    tr_groups = Counter(recs[i]["group_id"] if i in recs else "?" for i in train_ids)
    held_g = Counter(recs[i]["group_id"] if i in recs else "?" for i in held_ids)
    sel_g = Counter(r["group_id"] for r in sel)
    adm_g = Counter(r["group_id"] for r in sel if r["problem_id"] in admitted)
    groups = {g: {"selected": n, "admitted": adm_g.get(g, 0), "seen": g in tr_groups, "train_problems": tr_groups.get(g, 0)}
              for g, n in sorted(sel_g.items())}
    # duplicates of design #0
    k_train = {recs[i].get("design0_key"): i for i in train_ids if i in recs}
    k_held = {recs[i].get("design0_key"): i for i in held_ids if i in recs}
    k_sel = Counter(r.get("design0_key") for r in sel)
    dup_in_set = [[r["problem_id"], r.get("design0_key")] for r in sel if k_sel[r.get("design0_key")] > 1]
    dup_train = [[r["problem_id"], k_train[r["design0_key"]]] for r in sel if r.get("design0_key") in k_train]
    dup_held = [[r["problem_id"], k_held[r["design0_key"]]] for r in sel if r.get("design0_key") in k_held]
    # starts
    label_mismatch, nonfinite, at_ref, gaps, phase_mismatch, sP, plen, no_entry = [], [], [], [], [], [], [], []
    ord_gaps = []
    for r in sel:
        pid, st = r["problem_id"], r.get("start")
        res = (r.get("reading0") or {}).get("result") or {}
        f0 = res.get("objective")
        cs = res.get("constraints") or []
        vals = [f0] + [c.get("value") for c in cs] + [c.get("margin") for c in cs]
        if not all(finite(v) for v in vals if v is not None) or not cs:
            nonfinite.append(pid)
        feas = feasible_of(res)
        if (st == "repair" and feas) or (st == "headroom" and not feas):
            label_mismatch.append([pid, st, feas])
        e = add_pool.get(pid)
        if e is None:
            no_entry.append(pid)
        else:
            if (e["phase"] == "repair") != (st == "repair"):
                phase_mismatch.append([pid, st, e["phase"]])
            sP.append(e["s_P"])
            plen.append(e["prompt_len"])
        w = r.get("witnesses_private") or {}
        b, o = (w.get("better") or {}).get("objective"), (w.get("ordinary") or {}).get("objective")
        sgn = -1.0 if r["objective"]["direction"] == "min" else 1.0
        if st == "headroom" and finite(f0) and finite(b) and e is not None:
            g = sgn * (b - f0) / e["s_P"]                       # gain still available to the better witness
            gaps.append(g)
            if g <= 0.0:
                at_ref.append([pid, f0, b])
            if finite(o):
                ord_gaps.append(sgn * (o - f0) / e["s_P"])

    def q(xs, p):
        xs = sorted(xs)
        return round(xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))], 4) if xs else None

    rep[F] = {
        "selected": len(sel), "admitted": sum(1 for r in sel if r["problem_id"] in admitted),
        "by_start": dict(Counter(r.get("start") for r in sel)),
        "train200_problems": len(train_ids), "train200_equals_v4_train": set(train_ids) == v4_train,
        "train_groups": dict(sorted(tr_groups.items())),
        "groups": groups,
        "selected_in_seen_groups": sum(v["selected"] for v in groups.values() if v["seen"]),
        "selected_in_new_groups": sum(v["selected"] for v in groups.values() if not v["seen"]),
        "admitted_in_new_groups": sum(v["admitted"] for v in groups.values() if not v["seen"]),
        "new_groups": sorted(g for g, v in groups.items() if not v["seen"]),
        "heldout_ids_found": sum(1 for i in held_ids if i in recs),
        "heldout_groups": dict(sorted(held_g.items())), "heldout_groups_record": held_groups_rec,
        "heldout_groups_x_selected": sorted(set(held_g) & set(sel_g)),
        "heldout_groups_x_train": sorted(set(held_g) & set(tr_groups)),
        "heldout_problems_in_train_groups": sum(n for g, n in held_g.items() if g in tr_groups),
        "defects": {
            "start_label_vs_reading0": label_mismatch, "nonfinite_reading0": nonfinite,
            "headroom_at_or_past_better_witness": at_ref,
            "headroom_gap_to_better_p0_p10_p50": [q(gaps, 0), q(gaps, .1), q(gaps, .5)],
            "headroom_gap_below_0.01_sP": sum(1 for g in gaps if g < 0.01),
            "headroom_past_ordinary_witness": sum(1 for g in ord_gaps if g <= 0.0),
            "design0_dup_in_set": dup_in_set, "design0_shared_with_train200": dup_train,
            "design0_shared_with_heldout": dup_held, "pool_phase_vs_start": phase_mismatch, "no_addon_entry": no_entry,
            "s_P_min_p50_max": [q(sP, 0), q(sP, .5), q(sP, 1)], "prompt_len_min_p50_max": [q(plen, 0), q(plen, .5), q(plen, 1)],
        },
    }
json.dump(rep, open(OUT, "w"), indent=1)
for F, r in rep.items():
    print(F, {k: r[k] for k in ("selected", "admitted", "by_start", "train200_problems", "train200_equals_v4_train",
                                "selected_in_seen_groups", "selected_in_new_groups", "admitted_in_new_groups",
                                "heldout_ids_found", "heldout_groups_x_selected", "heldout_groups_x_train",
                                "heldout_problems_in_train_groups")})
    print("  train groups", r["train_groups"])
    print("  heldout groups", r["heldout_groups"])
    print("  selected groups", {g: (v["selected"], v["admitted"], "seen" if v["seen"] else "NEW") for g, v in r["groups"].items()})
    print("  defects", json.dumps(r["defects"])[:1500])
