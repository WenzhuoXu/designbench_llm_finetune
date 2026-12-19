"""Coordinator 12-19 11:45, part C3: rows per start and mean |advantage| by turn index, from one update's rollout
cache (<run>/rollout_cache/gpg_stepN.pt: every row of the update before any row is dropped). Reads only.
Rows: the cache's extra_fields with the deferred values patched in from the update's defer files (trainer
_patch_deferred, without the wait); the advantage = the stage's estimator (IMPL's dopt_rl.adv.dopt_txr1_advantages)
with the stage's K table and the scale S the update divided by (S_FILE; for a run that has since folded this update's
ranges in, S before = (S after - beta * range) / (1 - beta) with the update's logged dopt/adv_range). Rows the
trainer adds after the cache (exr1's injected tau* rows) are not in it. Trained = |A| > ADV_TOL.
Turn index: trunk / solo / leaf segment and j + 1 within it; flat starts: j + 1.
usage: python turn_adv_readout.py IMPL RUN STEP OUT.json K_JSON [S_BEFORE_JSON]
"""
import json
import os
import sys
from collections import defaultdict

impl, run, step, out_path, k_json = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
sys.path.insert(0, impl)
import torch  # noqa: E402
from dopt_rl import adv as A  # noqa: E402

blob = torch.load(os.path.join(run, "rollout_cache", "gpg_step%d.pt" % step), weights_only=False, map_location="cpu")
keys = list(blob["keys"])
efs = [r.get("extra_fields") or {} for r in blob["rows"]]
del blob
got = {}
for e in efs:
    p = (e.get("dopt") or {}).get("defer")
    if p and p not in got:
        try:
            got[p] = json.load(open(p))
        except Exception as x:                              # noqa: BLE001
            got[p] = {"error": repr(x)}
for e in efs:
    d = e.get("dopt") or {}
    p = d.get("defer")
    if not p:
        continue
    res = got[p]
    first = bool((d.get("tree") or {}).get("first")) if d.get("tree") else int(d.get("j", 0)) == 0
    if "d0" not in res:
        if first:
            d.update({"Gp": 0.0, "D": 0.0, "pv": False})
    else:
        if first:
            d.update(res["d0"])
        r_upd = res.get("r") or {}
        if not d.get("tree") and str(int(d.get("j", 0))) in r_upd:
            d["r"] = float(r_upd[str(int(d.get("j", 0)))])
rows = []
for k, e in zip(keys, efs):
    uu, s, jj = A.parse_key(k)
    d = e.get("dopt") or {}
    rows.append({"key": k, "uid": uu, "sess": s, "j": int(d.get("j", jj)), "c": int(d.get("c", 0)),
                 "r": float(d.get("r", 0.0)), "u": float(d.get("u", 0.0)), "kind": d.get("kind"),
                 "family_id": d.get("family_id"), "phase0": d.get("phase0"), "think_end": d.get("think_end"),
                 "Gp": d.get("Gp"), "D": d.get("D"), "pv": d.get("pv"), "tree": d.get("tree"),
                 "think_tokens": d.get("think_tokens"), "rep": d.get("rep"), "replay_row": bool(d.get("replay_row"))})
K = {str(k): int(v) for k, v in json.load(open(k_json)).items()}
S = json.load(open(sys.argv[6]))["S"] if len(sys.argv) > 6 else {}
gain = float(json.load(open(sys.argv[6])).get("gain") or 1.0) if len(sys.argv) > 6 else 1.0
kw = dict(gain=gain, min_rows=A.SCALE_MIN_ROWS_BRANCH)
if len(sys.argv) > 6 and step in (json.load(open(sys.argv[6])).get("self_unfold") or []):
    bb = float(json.load(open(sys.argv[6])).get("beta", 0.2))
    _x, rng0, _y = A.dopt_txr1_advantages(rows, K, dict(S) or {"_": 1.0}, **kw)
    for c, v in rng0.items():
        if c in S:
            S[c] = (S[c] - bb * float(v)) / (1.0 - bb)
_a, own, _v = A.dopt_txr1_advantages(rows, K, {}, **kw)
for k, v in own.items():
    if k not in S and v > 0.0:
        S[k] = float(v)
stats = {}
adv, ranges, _vh = A.dopt_txr1_advantages(rows, K, S, stats=stats, **kw)
tab = defaultdict(lambda: {"rows": 0, "trained": 0, "abs_a": 0.0})
starts = defaultdict(set)
for r, a in zip(rows, adv):
    cell = f"{r['family_id']}|{r['phase0']}"
    t = r.get("tree")
    pos = (f"{t.get('seg')}" + ("" if t.get("seg") != "leaf" else "") if t else "flat") + " turn %d" % (r["j"] + 1)
    key = (cell + ("#replay" if r.get("rep") or r.get("replay_row") else ""), pos)
    tab[key]["rows"] += 1
    tab[key]["trained"] += int(abs(a) > A.ADV_TOL)
    tab[key]["abs_a"] += abs(float(a))
    starts[key[0]].add(r["uid"])
out = {"step": step, "rows": len(rows), "trained": int(sum(1 for a in adv if abs(a) > A.ADV_TOL)),
       "S": S, "gain": gain, "K": K,
       "check_g_abs_a_ret": {c: v["abs_ret"] / max(1, v["rows"]) for c, v in stats.items()},
       "check_g_rows": {c: v["rows"] for c, v in stats.items()}, "ranges": ranges,
       "starts": {c: len(v) for c, v in starts.items()}, "table": {}}
for (c, pos), v in sorted(tab.items()):
    n = len(starts[c]) or 1
    out["table"].setdefault(c, {})[pos] = {"rows_per_start": round(v["rows"] / n, 3),
                                           "trained_per_start": round(v["trained"] / n, 3),
                                           "mean_abs_A": round(v["abs_a"] / v["rows"], 5) if v["rows"] else None,
                                           "rows": v["rows"]}
json.dump(out, open(out_path, "w"), indent=1)
print(json.dumps({k: out[k] for k in ("step", "rows", "trained", "starts", "check_g_abs_a_ret", "check_g_rows")}))
for c, t in out["table"].items():
    print(c, json.dumps(t))
