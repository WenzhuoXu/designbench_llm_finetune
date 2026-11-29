"""Second computation of S0b rho, written apart from api1_s0b.rho: state gradients G_u = sum over replies of
(r_i - mean_u r) * clip(g_reply); pairwise sums by the identity sum_{u != v} <G_u, G_v> = |sum G|^2 - sum |G_u|^2
(no Gram matrix), per family (same-family rho within each family) and pooled cross-family; se by delete-one-state
jackknife.  usage: python rho_family.py RAW.jsonl SKETCH_DIR [k_cost]"""
import collections
import glob
import json
import sys

import numpy as np

raw, sk = sys.argv[1], sys.argv[2]
kc = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1
lab = {}
for l in open(raw):
    r = json.loads(l)
    t = (r["episode"].get("turns") or [None])[0]
    if t is not None and t.get("V") is not None and not r["episode"].get("crashed"):
        lab[r["key"]] = (r["group"], r["variant"], float(t["V"]) - kc * float(t.get("charged") or 0))
rows, G = [], []
for mp in sorted(glob.glob(sk + "/s00000_k*.meta.jsonl")):
    meta = [json.loads(l) for l in open(mp)]
    R = np.load(mp.replace(".meta.jsonl", ".r.npy"))
    for i, m in enumerate(meta):
        if not m.get("error") and m["key"] in lab:
            rows.append(m["key"])
            G.append(R[i])
G = np.asarray(G, dtype=np.float64)
nr = np.linalg.norm(G, axis=1)
G *= np.minimum(1.0, 3 * np.median(nr[nr > 0]) / np.maximum(nr, 1e-30))[:, None]
mean_r = collections.defaultdict(list)
for k in set(rows):
    mean_r[lab[k][0]].append(lab[k][2])
mu = {g: sum(v) / len(v) for g, v in mean_r.items()}
S = collections.defaultdict(lambda: np.zeros(G.shape[1]))
fam = {}
for j, k in enumerate(rows):
    g, v, r = lab[k]
    S[g] += (r - mu[g]) * G[j]
    fam[g] = v
states = sorted(g for g in S if np.any(S[g]))
X = np.stack([S[g] for g in states])
F = np.array([fam[g] for g in states])


def rho_pairs(Xs):
    tot = Xs.sum(0)
    sq = (Xs ** 2).sum(1)
    n = len(Xs)
    return ((tot @ tot - sq.sum()) / (n * (n - 1))) / sq.mean()


def jk(Xs):
    n = len(Xs)
    tot = Xs.sum(0)
    sq = (Xs ** 2).sum(1)
    vals = []
    for i in range(n):
        t = tot - Xs[i]
        s = sq.sum() - sq[i]
        vals.append(((t @ t - s) / ((n - 1) * (n - 2))) / (s / (n - 1)))
    vals = np.array(vals)
    return float(np.sqrt((n - 1) / n * ((vals - vals.mean()) ** 2).sum()))


print("states %d, replies %d" % (len(states), len(rows)))
for f in sorted(set(F)):
    Xf = X[F == f]
    print("  %-10s states %3d  same-family rho %+.5f (se %.5f)" % (f, len(Xf), rho_pairs(Xf), jk(Xf)))
# pooled: all pairs, same-family pairs, cross-family pairs (cross = all - same, from the identity per family)
n = len(X)
sq = (X ** 2).sum(1)
tot = X.sum(0)
allp = tot @ tot - sq.sum()
same = sum((X[F == f].sum(0) @ X[F == f].sum(0) - sq[F == f].sum()) for f in set(F))
npairs_same = sum(int((F == f).sum()) * (int((F == f).sum()) - 1) for f in set(F))
npairs_all = n * (n - 1)
print("pooled same-family rho %+.5f, cross-family rho %+.5f, all %+.5f (mean |G|^2 %.4g)" % (
    same / npairs_same / sq.mean(), (allp - same) / (npairs_all - npairs_same) / sq.mean(), allp / npairs_all / sq.mean(),
    sq.mean()))
