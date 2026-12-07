"""r3 item-2 numbers (coordinator 12-07 15:35) on run2's cached rollouts: estimator c4 (impl_r3/dopt_rl/adv.py) against
run2's estimator c as trained. CPU, read only.

  python r3_shares_c4.py IMPL_R3_DIR OUT_JSON           (verl env python: torch for the .pt blobs)

Rows:
  update 1   run2/fallback/update1_branch_rows.pt: the 512 j = 0 rows of run2's first rollout (policy = merged_run3,
             r3's start). Only j = 0 is stored, with the session's discounted return R as rtg (c = 0), which is c4's
             j = 0 return. c4 with S = this update's own j = 0 ranges is exactly what r3's first update computes on
             this rollout (the trainer's self-seed); run2's reward = r3's reward.
  update 29  r3_prep/gpg_step29.pt: every row of run2's last cached update. c4 with S = (i) its own j = 0 ranges,
             (ii) update 1's j = 0 ranges (the S r3 starts from).
  run2 (c)   update 1 with S = adv_scale_seed_9b_u1.json, update 29 with the S that update divided by (the EMA with
             step 29 taken out), gain 1.0.
Reported per setting: trained rows, mean |A|, S_ref, per-cell shrink divisor and multiplier, shares of sum |A| and
sum A^2 by phase / family / cell / j, and per cell the fraction of contrast rows at the clip."""
import json
import sys
from collections import defaultdict

import numpy as np
import torch

IMPL, OUT = sys.argv[1], sys.argv[2]
sys.path.insert(0, IMPL)
from dopt_rl.adv import (ADV_TOL, GAMMA, OMEGA, S_FLOOR, SCALE_BETA, SCALE_MIN_ROWS, SCALE_MIN_ROWS_BRANCH,  # noqa: E402
                         UP_CAP, cell_weights, dopt_b1c_advantages, scale_divisors, scale_ref)

R9 = "/project/community/wxu2/dopt_b1_9b"


def unwrap(v):
    v = getattr(v, "data", v)
    return v if isinstance(v, dict) else {}


def load_rows(path):
    blob = torch.load(path, weights_only=False, map_location="cpu")
    out = []
    for k, row in zip(blob["keys"], blob["rows"]):
        e = unwrap(row.get("extra_fields"))
        d = e.get("dopt") or {}
        rei = e.get("reward_extra_info") or {}
        uid, s, jj = k.rsplit("_", 2)
        if uid.startswith("pad"):
            continue
        out.append({"uid": uid, "sess": int(s), "j": int(d.get("j", jj)), "c": int(d.get("c", 0)),
                    "r": float(d.get("r", 0.0)), "u": float(d.get("u", 0.0)), "R": float(rei.get("R", 0.0)),
                    "fam": d.get("family_id"), "phase": d.get("phase0")})
    return out, blob.get("global_steps")


def run(rows, S, est, branch_R=False, gain=1.0):
    r = [x["R"] if branch_R else x["r"] for x in rows]
    c = [0 if branch_R else x["c"] for x in rows]
    cells = [f"{x['fam']}|{x['phase']}" for x in rows]
    c4 = est == "c4"
    st = {}
    a, ranges, counts = dopt_b1c_advantages(
        [x["uid"] for x in rows], [x["sess"] for x in rows], [x["j"] for x in rows], c, r, [x["u"] for x in rows],
        cells, S, gamma=GAMMA, omega=OMEGA, gain=gain, branch_only=c4, up_cap=UP_CAP if c4 else None,
        floor=S_FLOOR, min_rows=SCALE_MIN_ROWS_BRANCH if c4 else SCALE_MIN_ROWS, stats=st)
    return np.asarray(a), ranges, counts, cells, st


def own_ranges(rows, est, branch_R=False):
    return run(rows, {}, est, branch_R)[1]


def report(rows, S, est, branch_R=False, gain=1.0):
    a, ranges, counts, cells, st = run(rows, S, est, branch_R, gain)
    keep = [i for i in range(len(rows)) if abs(a[i]) > ADV_TOL]
    ab = np.abs(a)
    t1, t2 = float(ab[keep].sum()) or 1.0, float((a[keep] ** 2).sum()) or 1.0
    by = defaultdict(lambda: [0, 0.0, 0.0])
    for i in keep:
        for key in ("phase:" + rows[i]["phase"], "fam:" + rows[i]["fam"], "cell:" + cells[i], f"j:{min(rows[i]['j'], 1)}"):
            by[key][0] += 1
            by[key][1] += ab[i]
            by[key][2] += a[i] ** 2
    if est == "c4":
        div, mult, ref = cell_weights(S)
    else:
        div, mult, ref = scale_divisors(S), {}, scale_ref(S)
    return {"trained_rows": len(keep), "rows": len(rows), "mean_abs_A": round(float(ab[keep].mean()), 4) if keep else 0.0,
            "sum_abs_A": round(t1, 3), "S_ref": ref, "S": {k: round(v, 4) for k, v in S.items()},
            "div": {k: round(v, 3) for k, v in div.items()}, "mult": {k: round(v, 3) for k, v in mult.items()},
            "by": {k: {"rows": v[0], "abs": round(v[1] / t1, 3), "sq": round(v[2] / t2, 3)} for k, v in sorted(by.items())},
            "clip_frac": {k: [v["clip_rows"], v["contrast_rows"], round(v["clip_rows"] / max(1, v["contrast_rows"]), 3)]
                          for k, v in sorted(st.items())},
            "ranges_this_batch": {k: round(v, 4) for k, v in ranges.items()}, "contrast_rows": counts}


u1, _ = load_rows(f"{R9}/run2/fallback/update1_branch_rows.pt")
u29, gs = load_rows(f"{R9}/r3_prep/gpg_step29.pt")
st = json.load(open(f"{R9}/run2/adv_scale.json"))
gain2, b = float(st.get("gain", 1.0)), float(st.get("beta", SCALE_BETA))
rng29_c = own_ranges(u29, "c")
S29 = {k: ((v - b * rng29_c[k]) / (1.0 - b) if (29 in st.get("steps", []) and k in rng29_c) else v)
       for k, v in st["S"].items()}
S_u1 = json.load(open(f"{R9}/impl_r2/configs/adv_scale_seed_9b_u1.json"))["S"]
S1_c4 = own_ranges(u1, "c4", branch_R=True)
S29_c4 = own_ranges(u29, "c4")
rep = {"constants": {"UP_CAP": UP_CAP, "S_FLOOR": S_FLOOR, "SCALE_MIN_ROWS_BRANCH": SCALE_MIN_ROWS_BRANCH},
       "update29_global_steps": gs,
       "u1_run2_c": report(u1, S_u1, "c", branch_R=True),
       "u1_r3_c4_ownS": report(u1, S1_c4, "c4", branch_R=True),
       "u29_run2_c": report(u29, S29, "c", gain=gain2),
       "u29_r3_c4_ownS": report(u29, S29_c4, "c4"),
       "u29_r3_c4_u1S": report(u29, S1_c4, "c4")}
json.dump(rep, open(OUT, "w"), indent=1)
for k, v in rep.items():
    if not isinstance(v, dict) or "by" not in v:
        continue
    ph = {x: v["by"].get("phase:" + x, {}) for x in ("repair", "improve")}
    print(f"{k}: trained {v['trained_rows']}/{v['rows']} mean|A| {v['mean_abs_A']} S_ref {v['S_ref'] and round(v['S_ref'], 4)}"
          f" | repair abs {ph['repair'].get('abs')} sq {ph['repair'].get('sq')} | improve abs {ph['improve'].get('abs')}"
          f" sq {ph['improve'].get('sq')}")
    print("   fam", {x[4:]: (y["rows"], y["abs"], y["sq"]) for x, y in v["by"].items() if x.startswith("fam:")})
    print("   cell", {x[5:]: (y["rows"], y["abs"], y["sq"]) for x, y in v["by"].items() if x.startswith("cell:")})
    print("   div", v["div"], "mult", v["mult"])
    print("   clip", v["clip_frac"])
print("S1_c4 (update 1 own j=0 ranges):", {k: round(x, 4) for k, x in S1_c4.items()})
print("S29_c4:", {k: round(x, 4) for k, x in S29_c4.items()})
