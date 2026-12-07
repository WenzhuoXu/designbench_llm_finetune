"""r3 prep numbers from run2's stored data (CPU, read only; coordinator 12-07 12:55 items 1-3).

  python r3_measure.py IMPL_R3_DIR OUT_DIR [STEPS]        (verl env python: torch for the .pt blobs)

A. item 1 + 2: advantage shares on run2's stored rows
   - update 29 (r3_prep/gpg_step29.pt, every row of the update)
   - update 1 (run2/fallback/update1_branch_rows.pt: its kept j = 0 rows only; rtg = the session's R)
   under (i) run2 as trained: estimator c, S = the S that update divided by, gain from adv_scale.json; and
   (ii) r3: estimator c3 (branch rows only, two-sided scaling) with S = the r3 seed (C below) and with S = the
   batch's own j = 0 ranges. Rewards are run2's (item 3 is not in these rows).
B. item 3 on run2's session logs (rollouts_gpg/stepNNNNN/<uid>__s<k>.jsonl): repair-origin sessions, the objective
   of their first feasible design against f_ref, and what each level rule does between siblings.
C. r3 adv_scale seed: c3 ranges (j = 0 contrast rows) of run2 update 1's branch rows, with each repair session's R
   moved by the item-3 credit of its first feasible design (the second call after feasibility that r3 adds is not
   in run2's data and is not added)."""
import glob
import json
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import torch

IMPL, OUT = sys.argv[1], sys.argv[2]
STEPS = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else list(range(1, 30))
sys.path.insert(0, IMPL)
from dopt_rl import reward as RW                                         # noqa: E402
from dopt_rl.adv import (ADV_TOL, GAMMA, OMEGA, SCALE_BETA, dopt_b1c_advantages, scale_divisors,  # noqa: E402
                         scale_ref)

R9 = "/project/community/wxu2/dopt_b1_9b"
os.makedirs(OUT, exist_ok=True)
UNITS = json.load(open(f"{R9}/pool_v1_9b/family_units.json"))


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


def adv_of(rows, S, gain, c3, branch_R=False):
    r = [x["R"] if branch_R else x["r"] for x in rows]          # branch rows alone: rtg at j = 0 is R (c = 0)
    c = [0 if branch_R else x["c"] for x in rows]
    cells = [f"{x['fam']}|{x['phase']}" for x in rows]
    a, ranges, counts = dopt_b1c_advantages([x["uid"] for x in rows], [x["sess"] for x in rows],
                                            [x["j"] for x in rows], c, r, [x["u"] for x in rows], cells, S,
                                            gamma=GAMMA, omega=OMEGA, gain=gain, branch_only=c3, two_sided=c3)
    return np.asarray(a), ranges, counts, cells


def shares(rows, a, cells, S, c3):
    keep = [i for i in range(len(rows)) if abs(a[i]) > ADV_TOL]
    ab = np.abs(a)
    tot1, tot2 = float(ab[keep].sum()) or 1.0, float((a[keep] ** 2).sum()) or 1.0
    by = defaultdict(lambda: [0, 0.0, 0.0])
    for i in keep:
        for key in (rows[i]["phase"], cells[i], f"j{min(rows[i]['j'], 1)}"):
            by[key][0] += 1
            by[key][1] += ab[i]
            by[key][2] += a[i] ** 2
    ref = scale_ref(S)
    return {"trained_rows": len(keep), "rows": len(rows), "mean_abs_A_trained": float(ab[keep].mean()) if keep else 0.0,
            "S_ref": ref, "divisors": {k: round(v, 4) for k, v in scale_divisors(S, two_sided=c3).items()},
            "by": {k: {"rows": v[0], "share_abs": round(v[1] / tot1, 4), "share_sq": round(v[2] / tot2, 4)}
                   for k, v in sorted(by.items())}}


# ── B: session logs ───────────────────────────────────────────────────────────────────────────────────────
def fam_of(pid):
    return pid.split("_", 1)[0]


def v_of(res, n_c):
    cons = res.get("constraints") or []
    if not cons:
        return 0.0 if res.get("feasible") else n_c * math.log1p(RW.M_CAP)
    v = 0.0
    for c in cons:
        x = -float(c.get("margin", float("nan")))
        x = RW.M_CAP if not math.isfinite(x) else min(max(0.0, x), RW.M_CAP)
        v += math.log1p(x)
    return v


def better(a, b, mn):
    return a < b if mn else a > b


def session_info(path):
    recs = [json.loads(l) for l in open(path)]
    h = recs[0]
    p = h["problem"]
    mn = p["objective"]["direction"] == "min"
    n_c = len(p.get("constraints") or [])
    at = int((h.get("branch") or {}).get("at_decision", 0))
    nodes = []                                            # (t_created, result) ; supplied = -1
    for r in recs:
        if r.get("type") == "supplied":
            nodes.append((-1, (r.get("node") or {}).get("result") or {}))
        elif r.get("type") == "decision":
            res = (r.get("node") or {}).get("result") if r.get("node") else None
            if res is not None:
                nodes.append((int(r["t"]), res))
    dec = [r for r in recs if r.get("type") == "decision" and int(r["t"]) >= at]

    def held(upto_t):                                     # held state after decisions t < upto_t
        hs = [res for t, res in nodes if t < upto_t]
        fe = [float(x["objective"]) for x in hs if x.get("feasible") and x.get("objective") is not None
              and math.isfinite(float(x["objective"]))]
        if fe:
            return True, (min(fe) if mn else max(fe))
        return False, min(v_of(x, n_c) for x in hs) if hs else float("inf")

    f0, v0 = held(at)
    charged = [int(bool((d.get("outcome") or {}).get("charged"))) for d in dec]
    out = {"pid": p["problem_id"], "fam": fam_of(p["problem_id"]), "phase0": "improve" if f0 else "repair",
           "n_dec": len(dec), "calls": sum(charged), "mn": mn}
    if f0:
        return out
    s_P = RW.objective_scale(p, UNITS.get(out["fam"]))
    ref = RW.objective_ref(p)
    out.update({"s_P": s_P, "ref": ref, "V0": v0, "feasible": False})
    for k, d in enumerate(dec):
        fb, vb = held(int(d["t"]))
        fa, va = held(int(d["t"]) + 1)
        if fa and not fb:
            out.update({"feasible": True, "f": va, "V_before": vb, "dec_index": k, "c_before": sum(charged[:k]),
                        "delta": (-1.0 if mn else 1.0) * (va - ref) / s_P,
                        "raw_noref": (-1.0 if mn else 1.0) * va / s_P})
            break
    fe, ve = held(int(dec[-1]["t"]) + 1) if dec else (False, v0)
    out["V_end"] = None if fe else ve
    return out


def level_end(si, rule):
    if not si["feasible"]:
        return -RW.C_P * si["V_end"]
    if rule == "run2":
        return RW.C_F
    if rule == "noref":
        return RW.C_F + RW.C_O * si["raw_noref"]
    if rule == "ref":
        return RW.C_F + RW.C_O * si["delta"]
    return max(0.0, RW.C_F + RW.C_O * si["delta"])        # ref + floor 0 (impl_r3)


def pctl(xs, q):
    return float(np.percentile(np.asarray(xs), q)) if xs else None


rep = {"steps": STEPS}
sess = {}
for st in STEPS:
    for f in sorted(glob.glob(f"{R9}/run2/rollouts_gpg/step{st:05d}/*.jsonl")):
        try:
            si = session_info(f)
        except Exception as e:                            # noqa: BLE001
            rep.setdefault("errors", []).append([f, repr(e)[:200]])
            continue
        base = os.path.basename(f)[:-6]
        uid, s = base.rsplit("__s", 1)
        si["uid"], si["sess"], si["step"] = uid, int(s), st
        sess[(st, uid, int(s))] = si
B = {}
for fam in ("T1", "T2", "T3", "T4"):
    rs = [x for x in sess.values() if x["fam"] == fam and x["phase0"] == "repair"]
    fs = [x for x in rs if x["feasible"]]
    d = [x["delta"] for x in fs]
    raw = [x["raw_noref"] for x in fs]
    pairs = Counter()
    groups = defaultdict(list)
    for x in rs:
        groups[(x["step"], x["uid"])].append(x)
    for g in groups.values():
        F = [x for x in g if x["feasible"]]
        I = [x for x in g if not x["feasible"]]
        for a in F:
            for b in I:
                pairs["pairs"] += 1
                for rule in ("run2", "noref", "ref", "ref_floor0"):
                    if level_end(a, rule) < level_end(b, rule):
                        pairs[f"inverted_{rule}"] += 1
    B[fam] = {"repair_sessions": len(rs), "reached_feasible": len(fs),
              "first_feasible_at_branch_decision": sum(1 for x in fs if x["dec_index"] == 0),
              "ended_at_feasible_before_k_calls": sum(1 for x in fs if x["calls"] < 2),
              "delta_p10_p50_p90": [pctl(d, 10), pctl(d, 50), pctl(d, 90)],
              "frac_delta_below_minus_CF": (sum(1 for v in d if RW.C_F + RW.C_O * v < 0) / len(d)) if d else None,
              "frac_delta_positive": (sum(1 for v in d if v > 0) / len(d)) if d else None,
              "raw_noref_p10_p50_p90": [pctl(raw, 10), pctl(raw, 50), pctl(raw, 90)],
              "frac_noref_level_below_0": (sum(1 for v in raw if RW.C_F + RW.C_O * v < 0) / len(raw)) if raw else None,
              "sP_median": pctl([x["s_P"] for x in rs], 50), "ref_zero": sum(1 for x in rs if x["ref"] == 0.0),
              "feasible_vs_infeasible_sibling_pairs": dict(pairs)}
n_upd = len(STEPS)
B["all"] = {"sessions": len(sess), "repair_origin": sum(1 for x in sess.values() if x["phase0"] == "repair"),
            "repair_sessions_with_calls_left_at_feasible_per_update":
                sum(1 for x in sess.values() if x["phase0"] == "repair" and x.get("feasible") and x["calls"] < 2) / max(1, n_upd)}
rep["B_item3"] = B

# ── C: r3 seed from run2 update 1's branch rows ───────────────────────────────────────────────────────────
u1, _ = load_rows(f"{R9}/run2/fallback/update1_branch_rows.pt")
adj = 0
for x in u1:
    si = sess.get((1, x["uid"], x["sess"]))
    if si and si["phase0"] == "repair" and si.get("feasible") and x["u"] >= 0.0:
        # r at the feasible call was C_P * V + C_F; r3: C_P * V + max(0, C_F + C_O * delta); its discount = gamma^c
        # at that call (the calls the session made before it); run2 sessions reach it at call 1 or 2
        x["R3"] = x["R"] + GAMMA ** si["c_before"] * (max(0.0, RW.C_F + RW.C_O * si["delta"]) - RW.C_F)
        adj += 1
    else:
        x["R3"] = x["R"]
seedS = {}
for key in ("R", "R3"):
    rows = [dict(x, R=x[key]) for x in u1]
    _a, ranges, counts, _c = adv_of(rows, {}, 1.0, True, branch_R=True)
    seedS[key] = {"ranges_min20": ranges, "counts": counts}
# the seed: c3's j = 0 return term a_ret = (1 + omega) (rtg - mean over the siblings), rtg = 0 for an invalid reply,
# p95 - p5 over each cell's rows in contrast groups, from 8 rows up (SCALE_MIN_ROWS 20 is the per-update rule)
contrast_cells = defaultdict(list)
groups = defaultdict(list)
for x in u1:
    groups[x["uid"]].append(x)
for uu, g in groups.items():
    if len(g) < 2:
        continue
    rtg = [0.0 if x["u"] < 0.0 else x["R3"] for x in g]
    m = float(np.mean(rtg))
    ar = [(1.0 + OMEGA) * (v - m) for v in rtg]
    if max(abs(v) for v in ar) > 1e-9:
        for x, v in zip(g, ar):
            contrast_cells[f"{x['fam']}|{x['phase']}"].append(v)
seed = {k: float(np.percentile(v, 95) - np.percentile(v, 5)) for k, v in contrast_cells.items() if len(v) >= 8}
rep["C_seed"] = {"S": seed, "contrast_rows": {k: len(v) for k, v in contrast_cells.items()}, "repair_R_adjusted": adj,
                 "ranges_c3_min20_runR": seedS["R"]["ranges_min20"], "ranges_c3_min20_R3": seedS["R3"]["ranges_min20"]}
json.dump({"S": seed, "steps": [], "beta": SCALE_BETA, "gain": 1.0,
           "seeded_from": "run2 update 1 branch rows (fallback/update1_branch_rows.pt), estimator c3 j = 0 ranges from 8 "
                          "contrast rows, repair R moved by the r3 first-feasible credit (r3_measure.py)"},
          open(f"{OUT}/adv_scale_seed_9b_r3.json", "w"), indent=1)

# ── A: shares ─────────────────────────────────────────────────────────────────────────────────────────────
st29, gs = load_rows(f"{R9}/r3_prep/gpg_step29.pt")
adv_state = json.load(open(f"{R9}/run2/adv_scale.json"))
gain2 = float(adv_state.get("gain", 1.0))
_a, rng29, _cnt, _c = adv_of(st29, {}, gain2, False)
S_after = dict(adv_state["S"])
b = float(adv_state.get("beta", SCALE_BETA))
if 29 in adv_state.get("steps", []):
    S29 = {k: ((v - b * rng29[k]) / (1.0 - b) if k in rng29 else v) for k, v in S_after.items()}
else:
    S29 = S_after
S_u1 = json.load(open(f"{R9}/impl_r2/configs/adv_scale_seed_9b_u1.json"))["S"]
A = {"update29_global_steps": gs, "update29_in_adv_scale_steps": 29 in adv_state.get("steps", []),
     "S_run2_at_29": S29, "S_run2_u1": S_u1}
a, _r, _n, cells = adv_of(st29, S29, gain2, False)
A["u29_run2_c"] = shares(st29, a, cells, S29, False)
a, _r, _n, cells = adv_of(st29, seed, 1.0, True)
A["u29_r3_c3_seedS"] = shares(st29, a, cells, seed, True)
_a, own, _n, _c = adv_of(st29, {}, 1.0, True)
a, _r, _n, cells = adv_of(st29, own, 1.0, True)
A["u29_r3_c3_ownS"] = shares(st29, a, cells, own, True)
A["u29_own_j0_ranges"] = own
a, _r, _n, cells = adv_of(u1, S_u1, 1.0, False, branch_R=True)
A["u1_branch_run2_c"] = shares(u1, a, cells, S_u1, False)
a, _r, _n, cells = adv_of(u1, seed, 1.0, True, branch_R=True)
A["u1_branch_r3_c3_seedS"] = shares(u1, a, cells, seed, True)
rep["A_shares"] = A
json.dump(rep, open(f"{OUT}/r3_measure.json", "w"), indent=1, default=str)


def line(name, s):
    by = s["by"]
    return (f"{name}: trained {s['trained_rows']}/{s['rows']}, mean|A| {s['mean_abs_A_trained']:.4f}; "
            f"|A| share repair {by.get('repair', {}).get('share_abs', 0):.3f} improve {by.get('improve', {}).get('share_abs', 0):.3f}; "
            f"A^2 share repair {by.get('repair', {}).get('share_sq', 0):.3f} improve {by.get('improve', {}).get('share_sq', 0):.3f}; "
            f"j0 |A| share {by.get('j0', {}).get('share_abs', 0):.3f}")


for k in ("u29_run2_c", "u29_r3_c3_seedS", "u29_r3_c3_ownS", "u1_branch_run2_c", "u1_branch_r3_c3_seedS"):
    print(line(k, A[k]))
print("seed S", {k: round(v, 4) for k, v in seed.items()}, "contrast rows", rep["C_seed"]["contrast_rows"])
for fam, v in B.items():
    print(fam, json.dumps(v))
print("errors", len(rep.get("errors", [])))
