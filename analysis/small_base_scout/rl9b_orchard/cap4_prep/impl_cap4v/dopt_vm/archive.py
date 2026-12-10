"""Per-problem design archive of V_F v4 (roundtable 20261209-162936-8b24, adopted P7, (3) "per-problem archive pass").
numpy only (bundle python and torch python both import it).

An archive holds every evaluated design of one training problem attributed to the log that evaluated it: stored
teacher / cs3 / base episodes (all their designs; the supplied designs once per problem), hzn1 / hzn2 continuations
(the sibling's call-1 designs once per sibling, then each continuation's own), RL session logs (their own designs after
the restored prefix). Per design: encoded vector (state.Tracker.vrec), level (U if feasible with an objective, else
NaN), kind (stored / hzn / rl), trajectory id, hzn sibling-group id, log write time.

Distance between two designs of one problem: Gower over VectorSpace kinds = root-mean-square of the bound-scaled
differences on cont / int coordinates (log coordinates in log space) averaged with the mismatch share on cat / bool
coordinates, over the coordinates both designs have; in T3, r<m> and mat<m> count only where installed<m> = 1 in both.

Visible to a row: stored and hzn designs minus the row's own trajectory and, for hzn rows, minus its own sibling group;
rl rows in addition see the rl designs of logs written before the first log of their own update.
Features per row (spec.ARCH_GLOBALS): any visible feasible design; slog(Lmax_obs); headroom h = max(0, Lmax_obs - L);
[U(current design) - L] and a flag when the current design has no objective; around the incumbent (repair: the leader)
and around the current (latest evaluated) design: best visible feasible level minus L within rho in ARCH_RHO
(0 when none), log(1 + count within rho), the same among the k in ARCH_K nearest, mean distance to those k (1 when the
archive is empty), and the distance to the design holding Lmax_obs (1 when none).
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Sequence

import numpy as np

from dopt_vm.spec import ARCH_GLOBALS, ARCH_K, ARCH_RHO, KIND_RL

NUM_KINDS = ("cont", "int")
CAT_KINDS = ("cat", "bool")
_T3 = re.compile(r"^(installed|r|mat)(\d+)$")


def slog(x: float) -> float:
    return math.copysign(math.log1p(abs(x)), x)


class Cols:
    """Union of coordinate names of one problem, in first-seen order, with their kinds."""

    def __init__(self, names: Sequence[str] = (), kinds: Sequence[str] = ()):
        self.names: List[str] = []
        self.kinds: List[str] = []
        self.idx: Dict[str, int] = {}
        for n, k in zip(names, kinds):
            self.add(n, k)

    def add(self, n, k):
        if n not in self.idx:
            self.idx[n] = len(self.names)
            self.names.append(n)
            self.kinds.append(k)

    def add_rec(self, rec):
        for n, k in zip(rec[0], rec[2]):
            self.add(n, k)

    def encode(self, rec, D: Optional[int] = None) -> np.ndarray:
        D = len(self.names) if D is None else D
        x = np.full(D, np.nan, np.float32)
        if rec is not None:
            ii = np.fromiter((self.idx[n] for n in rec[0]), np.int64, len(rec[0]))
            x[ii] = rec[1]
        return x

    def masks(self):
        isnum = np.array([k in NUM_KINDS for k in self.kinds], bool)
        iscat = np.array([k in CAT_KINDS for k in self.kinds], bool)
        t3 = None
        grp: Dict[str, Dict[int, int]] = {"installed": {}, "r": {}, "mat": {}}
        for j, n in enumerate(self.names):
            m = _T3.match(n)
            if m:
                grp[m.group(1)][int(m.group(2))] = j
        ms = sorted(set(grp["installed"]) & (set(grp["r"]) | set(grp["mat"])))
        if ms:
            ic = np.array([grp["installed"][m] for m in ms])
            rc = np.array([grp["r"].get(m, -1) for m in ms])
            mc = np.array([grp["mat"].get(m, -1) for m in ms])
            t3 = (ic, rc, mc)
        return isnum, iscat, t3


def gower(C: np.ndarray, X: np.ndarray, isnum: np.ndarray, iscat: np.ndarray, t3=None, budget: float = 4e6) -> np.ndarray:
    """Distances (len(C), len(X)) between centre rows C and archive rows X (NaN = coordinate absent)."""
    U, D = C.shape
    A = X.shape[0]
    out = np.ones((U, A), np.float32)
    if A == 0 or U == 0:
        return out
    step = max(1, int(budget // max(1, A * D)))
    Xi = (np.nan_to_num(X[:, t3[0]]) > 0.5) if t3 is not None else None
    for s in range(0, U, step):
        c = C[s:s + step]
        diff = c[:, None, :] - X[None, :, :]
        P = ~np.isnan(diff)
        if t3 is not None:
            ci = np.nan_to_num(c[:, t3[0]]) > 0.5
            V = ci[:, None, :] & Xi[None, :, :]
            for cols in (t3[1], t3[2]):
                ok = cols >= 0
                if ok.any():
                    P[:, :, cols[ok]] &= V[:, :, ok]
        Pn, Pc = P & isnum, P & iscat
        nn, nc = Pn.sum(-1), Pc.sum(-1)
        dz = np.where(Pn, diff, 0.0)
        num = np.sqrt((dz * dz).sum(-1) / np.maximum(nn, 1))
        cat = (Pc & (np.abs(np.nan_to_num(diff)) > 1e-6)).sum(-1) / np.maximum(nc, 1)
        out[s:s + step] = np.where((nn > 0) & (nc > 0), 0.5 * (num + cat),
                                   np.where(nn > 0, num, np.where(nc > 0, cat, 1.0)))
    return out


def row_features(d_inc: np.ndarray, d_cur: np.ndarray, vis: np.ndarray, lev: np.ndarray, L: float,
                 ucur: Optional[float]) -> List[float]:
    feas = vis & ~np.isnan(lev)
    has = bool(feas.any())
    if has:
        lv = np.where(feas, lev, -np.inf)
        ib = int(np.argmax(lv))
        lmax = float(lev[ib])
    out = [float(has), slog(lmax) if has else 0.0, max(0.0, lmax - L) if has else 0.0,
           (float(ucur) - L) if ucur is not None else 0.0, float(ucur is None)]
    lvv = lev[vis]
    for d in (d_inc, d_cur):
        dv = d[vis]
        ex_r, lc_r, ex_k, md_k = [], [], [], []
        for r in ARCH_RHO:
            w = dv <= r
            f = w & ~np.isnan(lvv)
            ex_r.append(float(lvv[f].max()) - L if f.any() else 0.0)
            lc_r.append(math.log1p(int(w.sum())))
        K = max(ARCH_K)
        if len(dv) > K:
            part = np.argpartition(dv, K - 1)[:K]
            order = part[np.argsort(dv[part])]
        else:
            order = np.argsort(dv)
        for k in ARCH_K:
            ii = order[:k]
            lk = lvv[ii]
            f = ~np.isnan(lk)
            ex_k.append(float(lk[f].max()) - L if f.any() else 0.0)
            md_k.append(float(dv[ii].mean()) if len(ii) else 1.0)
        out += ex_r + lc_r + ex_k + md_k + [float(d[ib]) if has else 1.0]
    assert len(out) == len(ARCH_GLOBALS)
    return out


def problem_features(task) -> np.ndarray:
    """task = dict(X, lev, kind, traj, hgrp, time, names, kinds, C, states) for one problem; states = list of
    (c_inc, c_cur, L, ucur, own_traj, own_hgrp, is_rl, thr) with c_* rows of C, own_* integer codes (-1 = none).
    Returns (len(states), len(ARCH_GLOBALS)) float32."""
    cols = Cols(task["names"], task["kinds"])
    isnum, iscat, t3 = cols.masks()
    X = task["X"]
    Dm = gower(task["C"], X, isnum, iscat, t3)
    kind, traj, hgrp, tm, lev = task["kind"], task["traj"], task["hgrp"], task["time"], task["lev"]
    nonrl = kind != KIND_RL
    out = np.zeros((len(task["states"]), len(ARCH_GLOBALS)), np.float32)
    for n, (ci, cc, L, ucur, own_t, own_h, is_rl, thr) in enumerate(task["states"]):
        vis = nonrl & (traj != own_t)
        if own_h >= 0:
            vis &= hgrp != own_h
        if is_rl:
            vis |= (~nonrl) & (tm < thr)
        out[n] = row_features(Dm[ci], Dm[cc], vis, lev, L, ucur)
    return out
