"""Parent's order 11-29 (S0b label search): same-family and cross-family rho of candidate turn labels, each minus its
state-group mean, on the stored S0b per-reply sketches (clipped to 3x the median norm, as S0b). Two estimators:
  A = api1_s0b.rho_stats (Gram matrix, delete-one-state jackknife),
  B = written here apart: pair sums by |sum G|^2 - sum |G_u|^2, its own jackknife.
Labels (per turn sample; 'no commit' = no readable commit, over budget or a reply cap, counted with refused):
  r        V - 0.1 k                                  (the current training reward)
  V        V                                          (S0b's second row)
  a_ref    -1 refused or no commit, else 0
  b_feas   1 the commit makes the design feasible, else 0
  c_sign   sign of the commit's dPhi (+1 / 0 / -1), refused or no commit -1; photonics: sign of the fall in
           fabrication-rule pixels when that count changes (Phi is flat on invalid designs), else sign dPhi
  d_z      dPhi / sigma_s unclipped for every applied commit (feasible ones too), refused or no commit -2;
           photonics: +-2 when the pixel count changes, else dPhi / sigma_s
  e_callimp 1 the turn had a readable call AND the commit improved (c_sign = +1), else 0
  X-0.1k   for every label X: X - 0.1 k (k: the turn's simulator charges)
usage: python labels_rho.py REPO RAW.jsonl SKETCH_DIR
"""
import collections
import glob
import json
import math
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
from llm_finetune.rl_dataxp.api1_s0b import rho_stats   # noqa: E402  (estimator A)

raw, sk = sys.argv[2], sys.argv[3]
recs = {}
for l in open(raw):
    r = json.loads(l)
    recs[r["key"]] = r


def labels(r):
    ep = r["episode"]
    t = (ep.get("turns") or [None])[0]
    if ep.get("crashed") or t is None or t.get("V") is None:
        return None
    com = t.get("commit") or {}
    applied = bool(com.get("applied"))
    k = float(t.get("charged") or 0)
    s0 = t["state0"]
    sigma = (ep.get("api_state") or {}).get("sigma")
    dphi = float(t["phi_after"]) - float(s0["phi"]) if applied else None
    sign, z = -1.0, -2.0
    if applied:
        if r["variant"] == "photonics" and s0.get("bad0") is not None:
            b1 = float((t.get("metrics_after") or {}).get("min_feature_violations") or 0.0)
            db = int(round(b1)) - int(round(float(s0["bad0"])))
        else:
            db = 0
        if db != 0:
            sign, z = (1.0 if db < 0 else -1.0), (2.0 if db < 0 else -2.0)
        else:
            sign = 0.0 if abs(dphi) <= 1e-12 else math.copysign(1.0, dphi)
            z = dphi / sigma if sigma else (0.0 if abs(dphi) <= 1e-12 else math.copysign(2.0, dphi))
    called = any(not c.get("parse") for c in t.get("calls") or [])
    L = {"r": float(t["V"]) - 0.1 * k, "V": float(t["V"]), "a_ref": 0.0 if applied else -1.0,
         "b_feas": 1.0 if t.get("feasible_after") else 0.0, "c_sign": sign, "d_z": z,
         "e_callimp": 1.0 if (called and applied and sign > 0) else 0.0}
    for x in ("a_ref", "b_feas", "c_sign", "d_z", "e_callimp", "V"):
        L[x + "-0.1k"] = L[x] - 0.1 * k
    return L


lab = {k: labels(r) for k, r in recs.items()}
rows, G = [], []
for mp in sorted(glob.glob(sk + "/s00000_k*.meta.jsonl")):
    meta = [json.loads(l) for l in open(mp)]
    R = np.load(mp.replace(".meta.jsonl", ".r.npy"))
    for i, m in enumerate(meta):
        if not m.get("error") and lab.get(m["key"]) is not None:
            rows.append(m["key"])
            G.append(R[i])
G = np.asarray(G, dtype=np.float64)
nr = np.linalg.norm(G, axis=1)
G *= np.minimum(1.0, 3 * np.median(nr[nr > 0]) / np.maximum(nr, 1e-30))[:, None]
grp = [recs[k]["group"] for k in rows]
fam_of = {recs[k]["group"]: recs[k]["variant"] for k in rows}


def state_grads(name):
    vals = collections.defaultdict(dict)
    for k in set(rows):
        vals[recs[k]["group"]][k] = lab[k][name]
    S = {}
    for j, k in enumerate(rows):
        g = recs[k]["group"]
        v = vals[g]
        if len(v) < 2:
            continue
        mu = sum(v.values()) / len(v)
        if g not in S:
            S[g] = np.zeros(G.shape[1])
        S[g] += (v[k] - mu) * G[j]
    keep = sorted(g for g in S if np.any(S[g]))
    return np.stack([S[g] for g in keep]) if keep else np.zeros((0, G.shape[1])), [fam_of[g] for g in keep]


def est_b(X, F, which):
    """Estimator B: pair sums by |T|^2 - sum |X_i|^2 (T: family or overall totals), delete-one jackknife in closed form
    (removing state i from its family f: |T_f - X_i|^2 = |T_f|^2 - 2 T_f.X_i + |X_i|^2)."""
    F = np.array(F)
    n = len(X)
    sq = (X ** 2).sum(1)
    T = X.sum(0)
    fams = sorted(set(F))
    Tf = {f: X[F == f].sum(0) for f in fams}
    nf = {f: int((F == f).sum()) for f in fams}
    allp = T @ T - sq.sum()
    same = sum(Tf[f] @ Tf[f] - sq[F == f].sum() for f in fams)
    ns = sum(nf[f] * (nf[f] - 1) for f in fams)
    na = n * (n - 1)

    def ratio(sm, al, nsv, nav, msq):
        num, den = (sm, nsv) if which == "same" else (al - sm, nav - nsv)
        return num / max(den, 1) / msq
    r = ratio(same, allp, ns, na, sq.mean())
    dT = X @ T                                  # T . X_i
    dTf = np.array([Tf[F[i]] @ X[i] for i in range(n)])
    jk = []
    for i in range(n):
        f = F[i]
        sm = same - 2 * dTf[i] + 2 * sq[i]
        al = allp - 2 * dT[i] + 2 * sq[i]
        jk.append(ratio(sm, al, ns - 2 * (nf[f] - 1), na - 2 * (n - 1), (sq.sum() - sq[i]) / (n - 1)))
    jk = np.array(jk)
    se = float(np.sqrt((n - 1) / n * ((jk - jk.mean()) ** 2).sum()))
    return r, se


names = ["r", "V", "a_ref", "b_feas", "c_sign", "d_z", "e_callimp", "a_ref-0.1k", "b_feas-0.1k", "c_sign-0.1k",
         "d_z-0.1k", "e_callimp-0.1k", "V-0.1k"]
print("# labels_rho: %d replies, clipped gradients; A = api1_s0b.rho_stats, B = pair-sum identity" % len(rows))
print("%-15s %6s | %-22s %-22s | %-22s %-22s | lower2se(same,A)" % ("label", "states", "same A", "same B", "cross A", "cross B"))
out = {}
for nm in names:
    X, F = state_grads(nm)
    sa = rho_stats(X, F, "same")
    ca = rho_stats(X, F, "cross")
    sb = est_b(X, F, "same")
    cb = est_b(X, F, "cross")
    fams = {}
    for f in sorted(set(F)):
        Xf = X[np.array(F) == f]
        if len(Xf) > 2:
            fams[f] = rho_stats(Xf, [f] * len(Xf), "same")[:2]
    out[nm] = {"states": len(X), "same_A": sa[:2], "same_B": sb, "cross_A": ca[:2], "cross_B": cb, "per_family": fams}
    print("%-15s %6d | %+.5f (%.5f)      %+.5f (%.5f)      | %+.5f (%.5f)      %+.5f (%.5f)      | %+.5f" % (
        nm, len(X), sa[0], sa[1], sb[0], sb[1], ca[0], ca[1], cb[0], cb[1], sa[0] - 2 * sa[1]))
print("\nper family, same-family rho (se), estimator A:")
for nm in names:
    print("%-15s " % nm + "  ".join("%s %+.4f(%.4f)" % (f[:5], v[0], v[1]) for f, v in out[nm]["per_family"].items()))
json.dump(out, open(sk + "/labels_rho.json", "w"), indent=1)
print("LABELS_RHO_DONE")
