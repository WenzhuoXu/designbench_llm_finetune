"""api1 S0s (coordinator's order 11-30): labels_rho.py's table, per gradient segment, on S0s sketches.

Segments (grad_probe without --whole: per reply a sketch of the think tokens, .r.npy = tokens before the forced close
or through the last </think>, and of the tokens after it, .a.npy; forced-close tokens carry no gradient):
  think   .r only        action  .a only        total   .r + .a (the whole reply's gradient)
Each segment's per-reply gradients are clipped to 3x that segment's median norm (S0b's clip, per segment).
Per label (labels_rho.py's 13, from s0s_labels.py) and segment: state gradients G_u = sum over the state's samples of
(L_i - mean_u L) * sum of the sample's reply gradients; same-family and cross-family rho by estimator A
(api1_s0b.rho_stats, Gram matrix, delete-one-state jackknife) and B (pair-sum identity, labels_rho.est_b); per-family
same-family rho (A); lower2se = same A - 2 se.
Same-state split-half control (new here; S0b had none): each state's samples split by member parity (even / odd), each
half centred on its own mean: rho_half = mean_u <G_u^even, G_u^odd> / mean_u (|G_u^even|^2 + |G_u^odd|^2) / 2, delete-
one-state jackknife se. It asks whether a label's direction within ONE state replicates across independent samples.
Go line (coordinator): same-family lower2se (A) >= .005 for r or any label, on any segment.
Also: reply lengths (think / after-think tokens from the sketch meta), forced-close share.

usage: python s0s_rho.py REPO OUT_PREFIX LABELS.jsonl SKETCH_DIR [LABELS.jsonl SKETCH_DIR ...]
  (pairs: each sketch dir with the labels of the samples it holds; S0b check: LABELS SKETCH2 with --whole sketches,
   only the total segment exists there)
"""
import collections
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
from llm_finetune.rl_dataxp.api1_s0b import rho_stats   # noqa: E402  (estimator A)

out_prefix = sys.argv[2]
pairs = list(zip(sys.argv[3::2], sys.argv[4::2]))
NAMES = ["r", "V", "a_ref", "b_feas", "c_sign", "d_z", "e_callimp", "a_ref-0.1k", "b_feas-0.1k", "c_sign-0.1k",
         "d_z-0.1k", "e_callimp-0.1k", "V-0.1k"]
GO = 0.005

lab, info = {}, {}
for lf, _ in pairs:
    for l in open(lf):
        x = json.loads(l)
        info[x["key"]] = x
        if x.get("labels") is not None:
            lab[x["key"]] = x["labels"]

rows, R, A, meta_all = [], [], [], []
for lf, sk in pairs:
    for mp in sorted(glob.glob(os.path.join(sk, "s00000_k*.meta.jsonl"))):
        meta = [json.loads(l) for l in open(mp)]
        base = mp[:-len(".meta.jsonl")]
        r_ = np.load(base + ".r.npy")
        a_ = np.load(base + ".a.npy") if os.path.exists(base + ".a.npy") else None
        for i, m in enumerate(meta):
            meta_all.append(m)
            if m.get("error") or m["key"] not in lab:
                continue
            rows.append(m["key"])
            R.append(r_[i])
            A.append(a_[i] if a_ is not None else np.zeros_like(r_[i]))
R = np.asarray(R, dtype=np.float64)
A = np.asarray(A, dtype=np.float64)
has_a = bool(np.any(A))
grp = [info[k]["group"] for k in rows]
fam_of = {info[k]["group"]: info[k]["variant"] for k in rows}
member = {k: int(k.rsplit("/m", 1)[1]) for k in rows}


def clip(G):
    n = np.linalg.norm(G, axis=1)
    nz = n[n > 0]
    if not len(nz):
        return G
    return G * np.minimum(1.0, 3 * np.median(nz) / np.maximum(n, 1e-30))[:, None]


def state_grads(G, name, half=None):
    """state -> G_u for label name (half: 0 / 1 = even / odd members only, centred on that half's mean)."""
    vals = collections.defaultdict(dict)
    for k in set(rows):
        if half is None or member[k] % 2 == half:
            vals[info[k]["group"]][k] = lab[k][name]
    S = {}
    for j, k in enumerate(rows):
        g = info[k]["group"]
        v = vals[g]
        if k not in v or len(v) < 2:
            continue
        mu = sum(v.values()) / len(v)
        if g not in S:
            S[g] = np.zeros(G.shape[1])
        S[g] += (v[k] - mu) * G[j]
    return S


def est_b(X, F, which):
    """labels_rho.est_b, verbatim."""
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
    dT = X @ T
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


def split_half(G, name):
    S0, S1 = state_grads(G, name, 0), state_grads(G, name, 1)
    keep = sorted(g for g in S0 if g in S1 and np.any(S0[g]) and np.any(S1[g]))
    if len(keep) < 3:
        return float("nan"), float("nan"), len(keep)
    dots = np.array([S0[g] @ S1[g] for g in keep])
    en = np.array([(S0[g] @ S0[g] + S1[g] @ S1[g]) / 2 for g in keep])
    r = dots.mean() / en.mean()
    n = len(keep)
    jk = np.array([(dots.sum() - dots[i]) / (en.sum() - en[i]) for i in range(n)])
    return float(r), float(np.sqrt((n - 1) / n * ((jk - jk.mean()) ** 2).sum())), n


# reply lengths and the forced-close share (all sketched replies, errors included)
nr = np.array([m.get("n_r", 0) for m in meta_all if not m.get("error")])
na_ = np.array([m.get("n_a", 0) for m in meta_all if not m.get("error")])
forced = np.array([bool(m.get("forced")) for m in meta_all if not m.get("error")])
q = lambda v: "p10 %d  p50 %d  p90 %d  max %d  mean %.0f" % (np.percentile(v, 10), np.percentile(v, 50),
                                                           np.percentile(v, 90), v.max(), v.mean()) if len(v) else "-"
fams_n = collections.Counter(info[k]["variant"] for k in rows)
print("# s0s_rho: %d replies of %d samples (%d states); per family %s; errors %d" % (
    len(rows), len(set(rows)), len(set(grp)), dict(sorted(fams_n.items())), sum(1 for m in meta_all if m.get("error"))))
print("# reply think tokens (n_r): %s" % q(nr))
print("# reply after-think tokens (n_a): %s" % q(na_))
print("# forced think close: %d of %d replies (%.1f%%)" % (forced.sum(), len(forced), 100 * forced.mean() if len(forced) else 0))
eff = collections.Counter(str(info[k].get("effort")) + "/" + str(info[k].get("think_cap")) for k in set(rows))
print("# effort/think_cap in the records: %s" % dict(eff))

segs = [("think", R), ("action", A), ("total", R + A)] if has_a else [("total", R)]
out = {"n_replies": len(rows), "lengths": {"n_r": q(nr), "n_a": q(na_), "forced_share": float(forced.mean()) if len(forced) else None},
       "segments": {}}
go = []
for sname, Graw in segs:
    G = clip(Graw)
    print("\n## segment %s (clipped to 3x median norm %.4g)" % (sname, float(np.median(np.linalg.norm(Graw, axis=1)))))
    print("%-15s %6s | %-22s %-22s | %-22s %-22s | %-9s | %-26s" % ("label", "states", "same A", "same B", "cross A",
                                                                    "cross B", "lower2se", "split-half (se, states)"))
    res = {}
    for nm in NAMES:
        S = state_grads(G, nm)
        keep = sorted(g for g in S if np.any(S[g]))
        X = np.stack([S[g] for g in keep]) if keep else np.zeros((0, G.shape[1]))
        F = [fam_of[g] for g in keep]
        if len(X) < 4:
            print("%-15s %6d | too few states" % (nm, len(X)))
            continue
        sa, ca = rho_stats(X, F, "same"), rho_stats(X, F, "cross")
        sb, cb = est_b(X, F, "same"), est_b(X, F, "cross")
        sh = split_half(G, nm)
        fams = {}
        for f in sorted(set(F)):
            Xf = X[np.array(F) == f]
            if len(Xf) > 2:
                fams[f] = rho_stats(Xf, [f] * len(Xf), "same")[:2]
        low = sa[0] - 2 * sa[1]
        res[nm] = {"states": len(X), "same_A": sa[:2], "same_B": sb, "cross_A": ca[:2], "cross_B": cb,
                   "lower2se": low, "split_half": sh, "per_family": fams}
        if low >= GO:
            go.append((sname, nm, low))
        print("%-15s %6d | %+.5f (%.5f)      %+.5f (%.5f)      | %+.5f (%.5f)      %+.5f (%.5f)      | %+.5f | %+.4f (%.4f, %d)" % (
            nm, len(X), sa[0], sa[1], sb[0], sb[1], ca[0], ca[1], cb[0], cb[1], low, sh[0], sh[1], sh[2]))
    print("\nper family, same-family rho (se), estimator A, segment %s:" % sname)
    for nm in NAMES:
        if nm in res:
            print("%-15s " % nm + "  ".join("%s %+.4f(%.4f)" % (f[:6], v[0], v[1]) for f, v in res[nm]["per_family"].items()))
    out["segments"][sname] = res
print("\nGO LINE (same-family lower2se >= %.3f on any label, any segment): %s" % (
    GO, "MET by " + ", ".join("%s/%s %+.4f" % x for x in go) if go else "not met"))
out["go"] = go
json.dump(out, open(out_prefix + ".json", "w"), indent=1)
print("S0S_RHO_DONE")
