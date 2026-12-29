"""diag2 (review 12-29, JOB1_SPEC_final.md 4.2, Round 8a rulings 1-4): the advantage of the paid T4 rows, one row per session (its j = 0 row).

  infrastructure     the session has no value (pv false, no Gp) or a class without a finish (pk.fin_missing > 0): A = 0; the row leaves the group's return and
                     its mean of u; the other siblings keep theirs
  hard failure       refused, malformed, unfinished, think_end budget or >= 8,000 think tokens at j = 0 (adv.txr1_valid): outside the return, x = 0
  return             over the group's valid rows, at least 2: max@K leave-one-out on G+ plus RLOO on D (adv._ret_terms), K = min(K_cell, n - 1)
  scale              x = clip(A_ret / max(1, S_cell / S_ref), +-S_ref), re-centred over the valid rows (estimator g, scale-down only)
  u                  adv.txr1_u with its floor at -u_bad: a hard failure -u_bad, else a ramp from 0 at 6,400 to -u_bad at 8,000 think tokens; minus the group mean
  A                  x + u - mean u
Equal to adv.dopt_txr1_advantages (flat starts) at u_bad .1 on groups without an infrastructure failure (walk_diag2.py checks it on random groups).
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

import numpy as np

from dopt_rl.adv import EPS, SCALE_BETA, SCALE_MIN_ROWS_BRANCH, U_BAD, _pctl, _ret_terms, txr1_u, txr1_valid


def is_infra(r: dict) -> bool:
    return (not r.get("pv")) or r.get("Gp") is None or int((r.get("pk") or {}).get("fin_missing") or 0) > 0


def scale_of(S_prev: Dict[str, float], ranges: Dict[str, float]) -> dict:
    """The scale used by this update (state of the earlier updates; a cell without one takes this update's range) and the state after it."""
    S_used = {**{c: float(v) for c, v in ranges.items() if v > 0.0}, **S_prev}
    pos = {c: float(v) for c, v in S_used.items() if float(v) > 0.0}
    ref = float(np.median(list(pos.values()))) if pos else None
    after = dict(S_prev)
    for c, v in ranges.items():
        after[c] = float(v) if c not in S_prev else (1.0 - SCALE_BETA) * float(S_prev[c]) + SCALE_BETA * float(v)
    return {"S_prev": dict(S_prev), "S_used": S_used, "S_after": after, "ref": ref, "div": {c: max(1.0, v / ref) for c, v in pos.items()} if ref else {},
            "ranges": dict(ranges), "seeded": sorted(c for c in ranges if c not in S_prev)}


def diag2_advantages(rows: List[dict], K_of: Dict[str, int], S_prev: Dict[str, float], u_bad: float) -> dict:
    """rows: {uid, cell, kind, think_end, think_tokens, Gp, D, pv, pk}, one per session. Lists of the rows' length: A, x, u (centred), a_ret, vhat, infra, valid;
    scale (scale_of); groups; n_contrast, clip per cell."""
    n = len(rows)
    infra = [is_infra(r) for r in rows]
    valid = [txr1_valid(r.get("kind"), r.get("think_end"), r.get("think_tokens")) for r in rows]
    raw_u = [txr1_u(r.get("kind"), r.get("think_end"), r.get("think_tokens")) / abs(U_BAD) * float(u_bad) for r in rows]
    by_uid: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_uid[str(r["uid"])].append(i)
    a_ret, vhat, contrast, by_cell = [None] * n, [None] * n, {}, defaultdict(list)
    for uid, ids in by_uid.items():
        mem = [i for i in ids if not infra[i] and valid[i]]
        contrast[uid] = False
        if len(mem) < 2:
            continue
        cell = str(rows[mem[0]]["cell"])
        a, v = _ret_terms([float(rows[i]["Gp"]) for i in mem], [float(rows[i].get("D") or 0.0) for i in mem], int(K_of[cell]))
        for i, ai, vi in zip(mem, a, v):
            a_ret[i], vhat[i] = float(ai), float(vi)
        contrast[uid] = max(abs(z) for z in a) > EPS
        if contrast[uid]:
            by_cell[cell].extend(float(z) for z in a)
    ranges = {c: _pctl(v, 95) - _pctl(v, 5) for c, v in by_cell.items() if len(v) >= SCALE_MIN_ROWS_BRANCH}
    sc = scale_of(S_prev, ranges)
    A, x, u = [0.0] * n, [0.0] * n, [0.0] * n
    clip = defaultdict(lambda: [0, 0])
    groups = []
    for uid, ids in by_uid.items():
        cell = str(rows[ids[0]]["cell"])
        live = [i for i in ids if not infra[i]]
        mem = [i for i in live if a_ret[i] is not None]
        for i in mem:
            z = a_ret[i] / sc["div"].get(cell, 1.0)
            if sc["ref"] is not None:
                clip[cell][0] += int(abs(z) > sc["ref"])
                z = min(max(z, -sc["ref"]), sc["ref"])
            clip[cell][1] += 1
            x[i] = z
        mx = float(np.mean([x[i] for i in mem])) if mem else 0.0
        for i in mem:
            x[i] -= mx
        mu = float(np.mean([raw_u[i] for i in live])) if live else 0.0
        for i in live:
            u[i] = raw_u[i] - mu
            A[i] = x[i] + u[i]
        failed = [i for i in live if not valid[i]]
        lo = min((A[i] for i in mem), default=None)
        groups.append({"uid": uid, "cell": cell, "n": len(ids), "infra": len(ids) - len(live), "failed": len(failed), "valid": len(mem), "contrast": contrast[uid],
                       "failed_above_min_valid": bool(contrast[uid] and lo is not None and any(A[i] > lo for i in failed))})
    return {"A": A, "x": x, "u": u, "a_ret": a_ret, "vhat": vhat, "infra": infra, "valid": valid, "scale": sc, "groups": groups,
            "n_contrast": {c: len(v) for c, v in by_cell.items()}, "clip": {c: {"clipped": k, "rows": m} for c, (k, m) in clip.items()}}
