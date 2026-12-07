"""9B same-state pair mode (coordinator 12-07 15:35, second method; not installed): the per-cell floor on the return
difference that forms a pair, proposed from run2's cached rollouts. CPU, read only.

  python pair_floor_9b.py IMPL_DIR OUT_JSON [FLOOR_JSON]   (verl env python: torch for the .pt blobs)
FLOOR_JSON ({"floor": {cell: value}}): also report, per cell, the formed pairs' dR list and the draws kept at that floor.

Rows (j = 0 only: pairs are formed and trained on branch decisions only, dopt_rl/pairs.py):
  u1   run2/fallback/update1_branch_rows.pt   the 512 j = 0 rows of run2's first rollout; policy = merged_run3 + B = 0
                                              LoRA = the pair run's start. This is the pair run's round 1, row for row.
  u29  r3_prep/gpg_step29.pt                  run2's last cached rollout (all j; j = 0 kept here).
Pair rule = dopt_rl.pairs.choose_pairs (at most one pair per prefix draw: the largest strictly positive R difference
between siblings whose branch decisions differ, the chosen one valid). Cell = family_id|phase0 (as estimator c4).

Per cell: prefix draws, draws that form a pair, quantiles of the formed pairs' dR, two "median positive gain" readings
  pos_diff   median of dR over every eligible ordered sibling pair (chosen valid, decisions differ, dR > EPS)
  pos_R      median of R over the cell's j = 0 rows with R > EPS
and the draws whose pair survives a floor F (a draw keeps its pair iff its largest eligible dR >= F; the pair itself is
unchanged, since choose_pairs already takes the largest)."""
import json
import sys
from collections import defaultdict

import numpy as np
import torch

IMPL, OUT = sys.argv[1], sys.argv[2]
FLOOR = json.load(open(sys.argv[3]))["floor"] if len(sys.argv) > 3 else None   # proposed floors: kept counts + lists
sys.path.insert(0, IMPL)
from dopt_rl.adv import EPS  # noqa: E402
from dopt_rl import pairs as PR  # noqa: E402

R9 = "/project/community/wxu2/dopt_b1_9b"
SRC = {"u1": f"{R9}/run2/fallback/update1_branch_rows.pt", "u29": f"{R9}/r3_prep/gpg_step29.pt"}


def unwrap(v):
    v = getattr(v, "data", v)
    return v if isinstance(v, dict) else {}


def load_branch_rows(path):
    blob = torch.load(path, weights_only=False, map_location="cpu")
    out = []
    for k, row in zip(blob["keys"], blob["rows"]):
        uid, s, jj = k.rsplit("_", 2)
        if uid.startswith("pad"):
            continue
        e = unwrap(row.get("extra_fields"))
        d = e.get("dopt") or {}
        rei = e.get("reward_extra_info") or {}
        if int(d.get("j", jj)) != 0:
            continue
        parent, action = PR.branch_decision(d)
        out.append({"key": k, "uid": uid, "sess": int(s), "R": float(rei.get("R", 0.0)), "u": float(d.get("u", 0.0)),
                    "parent": parent, "action": action, "cell": f"{d.get('family_id')}|{d.get('phase0')}"})
    return out, blob.get("global_steps")


def q(xs, p):
    return float(np.percentile(xs, p)) if len(xs) else None


def analyse(rows):
    by_uid = defaultdict(list)
    for r in rows:
        by_uid[r["uid"]].append(r)
    cell_of = {u: v[0]["cell"] for u, v in by_uid.items()}
    assert all(len({r["cell"] for r in v}) == 1 for v in by_uid.values()), "a draw spans two cells"
    pairs = PR.choose_pairs(rows)
    best = {p["uid"]: p["dR"] for p in pairs}
    pos_diff, pos_R, draws = defaultdict(list), defaultdict(list), defaultdict(int)
    n_valid, n_distinct = defaultdict(int), defaultdict(int)
    for u, sibs in by_uid.items():
        c = cell_of[u]
        draws[c] += 1
        n_valid[c] += int(any(float(a["u"]) == 0.0 for a in sibs))
        n_distinct[c] += int(len({(a["parent"], a["action"]) for a in sibs}) >= 2)
        for a in sibs:
            if a["R"] > EPS:
                pos_R[c].append(a["R"])
            if float(a["u"]) != 0.0:
                continue
            for b in sibs:
                if b is a or (a["parent"], a["action"]) == (b["parent"], b["action"]):
                    continue
                d = a["R"] - b["R"]
                if d > EPS:
                    pos_diff[c].append(d)
    res = {}
    for c in sorted(draws):
        dr = sorted(best[u] for u in best if cell_of[u] == c)
        med_pd, med_pr = q(pos_diff[c], 50), q(pos_R[c], 50)
        cand = {"pos_diff_median": med_pd, "pos_R_median": med_pr, "formed_p25": q(dr, 25), "formed_median": q(dr, 50)}
        res[c] = {"draws": draws[c], "draws_with_valid_sibling": n_valid[c], "draws_with_2plus_decisions": n_distinct[c],
                  "pairs": len(dr),
                  "formed_dR": {"min": q(dr, 0), "p10": q(dr, 10), "p25": q(dr, 25), "p50": q(dr, 50), "p75": q(dr, 75),
                                "max": q(dr, 100)},
                  "pos_diff": {"n": len(pos_diff[c]), "p25": q(pos_diff[c], 25), "p50": med_pd, "p75": q(pos_diff[c], 75)},
                  "pos_R": {"n": len(pos_R[c]), "p25": q(pos_R[c], 25), "p50": med_pr, "p75": q(pos_R[c], 75)},
                  "kept_at": {k: (None if v is None else int(sum(x >= v for x in dr))) for k, v in cand.items()}}
        if FLOOR is not None:
            res[c]["formed_dR_list"] = [round(x, 5) for x in dr]
            res[c]["proposed_floor"] = FLOOR.get(c)
            res[c]["kept_at_proposed"] = int(sum(x >= FLOOR.get(c, 0.0) for x in dr))
    return res, len(pairs), len(by_uid)


def main():
    out = {}
    for tag, path in SRC.items():
        rows, gs = load_branch_rows(path)
        res, npairs, ndraws = analyse(rows)
        out[tag] = {"path": path, "global_steps": gs, "j0_rows": len(rows), "draws": ndraws, "pairs": npairs, "cells": res}
        print(f"== {tag} ({path}, step {gs}): {len(rows)} j=0 rows, {ndraws} draws, {npairs} pairs")
        for c, v in res.items():
            f, pd, pr, k = v["formed_dR"], v["pos_diff"], v["pos_R"], v["kept_at"]
            fmt = lambda x: "  -  " if x is None else f"{x:.4f}"  # noqa: E731
            print(f"{c:28s} draws {v['draws']:3d} pairs {v['pairs']:3d} | formed dR p10 {fmt(f['p10'])} p25 {fmt(f['p25'])} "
                  f"p50 {fmt(f['p50'])} p75 {fmt(f['p75'])} | pos_diff p50 {fmt(pd['p50'])} (n {pd['n']}) | "
                  f"pos_R p50 {fmt(pr['p50'])} (n {pr['n']}) | kept: pos_diff {k['pos_diff_median']} "
                  f"pos_R {k['pos_R_median']} formed_p25 {k['formed_p25']} formed_p50 {k['formed_median']}")
            if FLOOR is not None:
                print(f"    proposed floor {v['proposed_floor']}: kept {v['kept_at_proposed']} / {v['pairs']}; dR {v['formed_dR_list']}")
    # the u1 floors applied to u29 (frozen values carried to a later policy)
    if "u1" in out and "u29" in out:
        cross = {}
        rows29, _ = load_branch_rows(SRC["u29"])
        best29 = defaultdict(list)
        cell29 = {}
        for p in PR.choose_pairs(rows29):
            cell29[p["uid"]] = None
        for r in rows29:
            if r["uid"] in cell29:
                cell29[r["uid"]] = r["cell"]
        for p in PR.choose_pairs(rows29):
            best29[cell29[p["uid"]]].append(p["dR"])
        for c, v in out["u1"]["cells"].items():
            for name in ("pos_diff", "pos_R"):
                F = v[name]["p50"]
                xs = best29.get(c, [])
                cross.setdefault(c, {})[name] = {"floor": F, "u29_pairs": len(xs),
                                                 "u29_kept": None if F is None else int(sum(x >= F for x in xs))}
        out["u1_floors_on_u29"] = cross
        print("== u1 floors on u29:", json.dumps(cross))
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
