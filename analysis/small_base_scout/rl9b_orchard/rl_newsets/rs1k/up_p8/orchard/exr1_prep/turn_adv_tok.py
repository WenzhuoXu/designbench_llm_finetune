"""Coordinator 12-20 08:35 (exr1 cause readout, Q1 token share): for one update's rollout cache, per cell, the share of
rows and of response tokens whose advantage is nonzero (|A| > ADV_TOL) and whose return part alone is nonzero (the same
estimator with the own-row u term set to 0). Built from turn_adv_readout.py (same row assembly, K and S). Reads only.
usage: python turn_adv_tok.py IMPL RUN STEP OUT.json K_JSON [S_BEFORE_JSON]
"""
import json
import os
import sys
from collections import Counter, defaultdict

impl, run, step, out_path, k_json = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
sys.path.insert(0, impl)
import torch  # noqa: E402
from dopt_rl import adv as A  # noqa: E402

blob = torch.load(os.path.join(run, "rollout_cache", "gpg_step%d.pt" % step), weights_only=False, map_location="cpu")
keys = list(blob["keys"])
efs = [r.get("extra_fields") or {} for r in blob["rows"]]
def _ntok(r):
    for f in ("response_mask", "loss_mask"):
        v = r.get(f)
        if hasattr(v, "sum"):
            return float(v.sum()), f
    return None, None
NT = [_ntok(r) for r in blob["rows"]]
print("token field", Counter(f for _n, f in NT), "row fields", sorted(blob["rows"][0].keys()))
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
_u0 = A.txr1_u
A.txr1_u = lambda *a, **k: 0.0
adv_ret, _r2, _v2 = A.dopt_txr1_advantages(rows, K, S, **kw)
A.txr1_u = _u0
tab = defaultdict(Counter)
for r, a, ar, (nt, _f) in zip(rows, adv, adv_ret, NT):
    if str(r["uid"]).startswith("pad"):
        continue
    cell = f"{r['family_id']}|{r['phase0']}" + ("#replay" if r.get("rep") or r.get("replay_row") else "")
    nt = nt if nt is not None else float(r.get("think_tokens") or 0.0)
    T = tab[cell]
    T["rows"] += 1
    T["tok"] += nt
    T["rows_nz"] += int(abs(a) > A.ADV_TOL)
    T["tok_nz"] += nt * int(abs(a) > A.ADV_TOL)
    T["rows_ret_nz"] += int(abs(ar) > A.ADV_TOL)
    T["tok_ret_nz"] += nt * int(abs(ar) > A.ADV_TOL)
    T["abs_a"] += abs(float(a))
    T["abs_a_ret"] += abs(float(ar))
out = {"step": step, "S": S, "K": K, "cells": {}}
for c, T in sorted(tab.items()):
    out["cells"][c] = dict(T, row_nz_share=round(T["rows_nz"] / T["rows"], 3), tok_nz_share=round(T["tok_nz"] / max(1.0, T["tok"]), 3),
                           row_ret_nz_share=round(T["rows_ret_nz"] / T["rows"], 3),
                           tok_ret_nz_share=round(T["tok_ret_nz"] / max(1.0, T["tok"]), 3),
                           mean_abs_A=round(T["abs_a"] / T["rows"], 5), mean_abs_A_ret=round(T["abs_a_ret"] / T["rows"], 5))
    print(c, json.dumps(out["cells"][c]))
json.dump(out, open(out_path, "w"), indent=1)
print("written", out_path)
