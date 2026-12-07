"""Estimator c on stored rows: how far the clip moves each sibling group's return term off zero sum, and what a
re-centring within the present siblings after the clip would change. Mirrors dopt_rl/adv.py dopt_b1c_advantages
(checked against it row by row). CPU, existing data only.

  python clip_balance.py ROWS.jsonl S_JSON GAIN [branch_only]
S_JSON: a JSON file holding {"S": {cell: range}}. branch_only: the rows are update 1's kept j = 0 rows (all four
siblings present), whose rtg is the session's discounted return R (c = 0 at j = 0)."""
import json
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, "/project/community/wxu2/dopt_b1_9b/impl")
from dopt_rl.adv import ADV_TOL, GAMMA, OMEGA, dopt_b1c_advantages, scale_divisors, scale_ref  # noqa: E402

rows = [json.loads(l) for l in open(sys.argv[1])]
S = json.load(open(sys.argv[2]))["S"]
gain = float(sys.argv[3])
branch_only = len(sys.argv) > 4 and sys.argv[4] == "branch_only"
n = len(rows)
cell = [f"{r['family_id']}|{r['phase0']}" for r in rows]
div, ref = scale_divisors(S), scale_ref(S)

g_rows = defaultdict(dict)
for i, r in enumerate(rows):
    g_rows[(r["uid"], r["sess"])][r["j"]] = i
by_uid = defaultdict(list)
for (uu, s) in g_rows:
    by_uid[uu].append(s)

a_ret = np.zeros(n); xu = np.zeros(n); xc = np.zeros(n); val = np.zeros(n); xr = np.zeros(n)
for uu, sibs in by_uid.items():
    if len(sibs) < 2:
        continue
    rtg = {}
    for s in sibs:
        d = g_rows[(uu, s)]
        js = sorted(d)
        for a, t in enumerate(js):
            i = d[t]
            if rows[i]["u"] < 0.0:
                rtg[i] = 0.0
            elif branch_only:
                rtg[i] = rows[i]["R"]
            else:
                c0 = rows[i]["c"]
                rtg[i] = float(sum(GAMMA ** max(0, rows[d[t2]]["c"] - c0) * rows[d[t2]]["r"] for t2 in js[a:]))
    T = max(max(g_rows[(uu, s)]) + 1 for s in sibs)
    for t in range(T):
        pres = [s for s in sibs if t in g_rows[(uu, s)]]
        if len(pres) >= 2:
            bU = float(np.mean([rows[g_rows[(uu, s)][t]]["u"] for s in pres]))
            m = float(np.mean([rtg[g_rows[(uu, s)][t]] for s in pres]))
        idx = []
        for s in pres:
            i = g_rows[(uu, s)][t]
            idx.append(i)
            if len(pres) >= 2:
                b = bU
                a_ret[i] = ((1.0 + OMEGA) if t == 0 else 1.0) * (rtg[i] - m)
            else:
                other = [rows[x]["u"] for s2 in sibs if s2 != s for x in g_rows[(uu, s2)].values()]
                b = float(np.mean(other)) if other else rows[i]["u"]
            xu[i] = a_ret[i] / div.get(cell[i], 1.0)
            xc[i] = min(max(xu[i], -ref), ref) if ref is not None else xu[i]
            val[i] = rows[i]["u"] - b
        xr_ = [xc[i] for i in idx]
        mu = float(np.mean(xr_)) if len(idx) >= 2 else 0.0
        for i in idx:
            xr[i] = xc[i] - mu
A = gain * xc + val
A_rc = gain * xr + val

# exactness: the same advantages as dopt_rl/adv.py (non branch-only rows)
if not branch_only:
    ref_adv, _, _ = dopt_b1c_advantages([r["uid"] for r in rows], [r["sess"] for r in rows], [r["j"] for r in rows],
                                        [r["c"] for r in rows], [r["r"] for r in rows], [r["u"] for r in rows], cell, S,
                                        gamma=GAMMA, omega=OMEGA, gain=gain)
    assert np.allclose(ref_adv, A, atol=1e-12), float(np.abs(ref_adv - A).max())

tr = np.abs(A) > ADV_TOL
tr_rc = np.abs(A_rc) > ADV_TOL
clipped = np.abs(xu - xc) > 1e-12
pos_rm = float(np.sum(np.clip(xu - xc, 0, None)))      # positive mass taken off by the upper bound
neg_rm = float(np.sum(np.clip(xc - xu, 0, None)))      # negative mass taken off by the lower bound
pos_tot = float(np.sum(np.clip(xu, 0, None)))
neg_tot = float(np.sum(np.clip(-xu, 0, None)))
# groups: (uid, t) with >= 2 present siblings, and whole sibling groups (uid)
gt_sum = defaultdict(float); gt_n = defaultdict(int); gu_sum = defaultdict(float); gu_sumA = defaultdict(float)
for i, r in enumerate(rows):
    gt_sum[(r["uid"], r["j"])] += xc[i]; gt_n[(r["uid"], r["j"])] += 1
    gu_sum[r["uid"]] += xc[i]; gu_sumA[r["uid"]] += A[i]
gt = [k for k in gt_sum if gt_n[k] >= 2]
gt_off = [k for k in gt if abs(gt_sum[k]) > 1e-9]
gu = [k for k in gu_sum if len(by_uid[k]) >= 2]
gu_off = [k for k in gu if abs(gu_sum[k]) > 1e-9]
fam = defaultdict(lambda: [0, 0.0, 0.0, 0])
for i in range(n):
    if tr[i]:
        f = fam[cell[i]]; f[0] += 1; f[1] += A[i]; f[2] += abs(A[i]); f[3] += int(clipped[i])
out = {
    "rows": n, "trained_rows": int(tr.sum()), "trained_rows_recentred": int(tr_rc.sum()),
    "S_ref": ref, "divisors": {k: round(v, 3) for k, v in sorted(div.items())}, "gain": gain,
    "rows_clipped": int(clipped.sum()), "rows_clipped_upper": int(np.sum(xu - xc > 1e-12)),
    "rows_clipped_lower": int(np.sum(xc - xu > 1e-12)),
    "pos_mass_removed": pos_rm, "pos_mass_total": pos_tot, "neg_mass_removed": neg_rm, "neg_mass_total": neg_tot,
    "net_return_term_sum_after_clip": float(np.sum(xc)) * gain,
    "mean_A_trained": float(np.mean(A[tr])), "mean_absA_trained": float(np.mean(np.abs(A[tr]))),
    "mean_return_term_trained": float(np.mean(gain * xc[tr])), "mean_validity_trained": float(np.mean(val[tr])),
    "signed_over_abs": float(np.mean(A[tr]) / np.mean(np.abs(A[tr]))),
    "step_groups": len(gt), "step_groups_off_zero": len(gt_off),
    "step_groups_off_zero_net": float(sum(gt_sum[k] for k in gt_off)) * gain,
    "sibling_groups": len(gu), "sibling_groups_off_zero": len(gu_off),
    "recentred_mean_A_trained": float(np.mean(A_rc[tr_rc])), "recentred_mean_absA_trained": float(np.mean(np.abs(A_rc[tr_rc]))),
    "recentred_max_abs_return_term": float(np.max(np.abs(gain * xr))) if n else 0.0,
    "by_cell_trained": {k: {"n": v[0], "mean_A": round(v[1] / v[0], 5), "mean_absA": round(v[2] / v[0], 5),
                            "clipped": v[3]} for k, v in sorted(fam.items())},
}
print(json.dumps(out, indent=1))
