"""B1 advantage estimator (design_v2.md section 5): GiGPO (arXiv 2505.10978) with the replayed
prefix as the only recurring anchor.

Scope: method and data only.

Rows are keyed (uid, k, j): uid = one replayed prefix (veRL gives every dataset row a fresh
uuid4, verl/trainer/ppo/v1/trainer_base.py:1477); k = sibling session 0..N-1
(verl/trainer/ppo/v1/agent_loop_tq.py:127-133); j = decision index in the continuation (key
"{uid}_{k}_{j}", agent_loop_tq.py:198). j = 0 is the branch decision. c_{k,j} = counted calls
sibling k made before decision j (0 at j = 0; a free revisit does not advance it).

    G_k     = sum_j r_{k,j}                       total continuation return (GiGPO Eq. 3, undiscounted)
    R_k     = sum_j gamma^{c_{k,j}} r_{k,j}       discounted branch return (Eq. 5), discounted per counted
                                                  call, because S counts calls and a revisit is free
                                                  (spec_v1 section 4)
    A_{k,j} = (G_k - mean_k' G_k')                          episode level, on every row of sibling k
                                                            (Eq. 3, F_norm = 1; spec_v1 section 10:
                                                            "continuation calls get episode-level credit")
            + omega * 1[j = 0] * (R_k - mean_k' R_k')       step level at the shared anchor (Eq. 7-8);
                                                            continuation decisions are singleton anchors,
                                                            A_S = 0 (verl-agent core_gigpo.py:367-369)
            + (u_{k,j} - b^u_{k,j})                         validity, own row only (verl-agent
                                                            ray_trainer.py:219-220)
    b^u_{k,j} = mean u over the siblings present at index j when there are at least two; otherwise
                the mean u over all rows of the other siblings, which do not depend on sibling k's
                decisions.

No std scaling (spec_v1 section 7; GiGPO App. C: F_norm = 1 equals RLOO up to (N-1)/N). Each term
has the form ((N-1)/N) * (X_k - mean over the other siblings of X). A uid with fewer than 2
sessions gets 0. Padding rows (uid "pad<hex>", verl/trainer/ppo/padding_utils.py) never reach this
function in the B1 trainer (they are added after it); they are skipped if present.

The estimator reproduces design_v2 section 5's two worked examples to the digit (the skeleton's
estimator, unchanged).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

GAMMA = 0.95     # GiGPO App. E.1; S's own weight of one call's delay is about 1 - 0.7/B = 0.98 at B = 40
OMEGA = 1.0      # GiGPO Eq. 8, untuned in the paper
EPS = 1e-9       # siblings' returns "differ" (a contrast group) above this
ADV_TOL = 1e-12  # rows with |A| <= ADV_TOL are removed before any model pass (P7 item 3): an exactly
                 # zero row contributes zero gradient under gpg; the tolerance only drops float64
                 # cancellation residues (~1e-17)


def parse_key(key: str) -> Tuple[str, int, int]:
    uid, sess, j = key.rsplit("_", 2)       # same split as verl/trainer/ppo/v1/utils.py:182-185
    return uid, int(sess), int(j)


def dopt_b1_advantages(uid: Sequence[str], sess: Sequence[int], j: Sequence[int], c: Sequence[int],
                       r: Sequence[float], u: Sequence[float],
                       gamma: float = GAMMA, omega: float = OMEGA) -> Tuple[np.ndarray, Dict[str, dict]]:
    """Scalar advantage per row, plus per-uid group statistics for the prefix sampler.

    stats[uid]["signal"] is True when the siblings' returns differ (G or R): a contrast group in
    the sense of spec_v1 section 10. Validity differences alone do not count."""
    n = len(uid)
    adv = np.zeros(n, dtype=np.float64)
    rows: Dict[Tuple[str, int], Dict[int, int]] = defaultdict(dict)
    for i in range(n):
        if str(uid[i]).startswith("pad"):
            continue
        rows[(str(uid[i]), int(sess[i]))][int(j[i])] = i
    G: Dict[Tuple[str, int], float] = {}
    R: Dict[Tuple[str, int], float] = {}
    for key, d in rows.items():
        G[key] = float(sum(float(r[i]) for i in d.values()))
        R[key] = float(sum(gamma ** int(c[i]) * float(r[i]) for i in d.values()))
    by_uid: Dict[str, List[int]] = defaultdict(list)
    for (uu, s) in rows:
        by_uid[uu].append(s)
    stats: Dict[str, dict] = {}
    for uu, sibs in by_uid.items():
        g = np.array([G[(uu, s)] for s in sibs])
        rr = np.array([R[(uu, s)] for s in sibs])
        st = {"n_sib": len(sibs), "G_mean": float(g.mean()), "G_std": float(g.std()),
              "R_mean": float(rr.mean()), "R_std": float(rr.std()), "signal": False}
        stats[uu] = st
        if len(sibs) < 2:
            continue
        aE = {s: G[(uu, s)] - float(g.mean()) for s in sibs}
        aS = {s: R[(uu, s)] - float(rr.mean()) for s in sibs}
        st["signal"] = bool(max(abs(v) for v in aE.values()) > EPS or max(abs(v) for v in aS.values()) > EPS)
        T = max(max(rows[(uu, s)]) + 1 for s in sibs)
        for t in range(T):
            pres = [s for s in sibs if t in rows[(uu, s)]]
            if len(pres) >= 2:
                bU_all = float(np.mean([float(u[rows[(uu, s)][t]]) for s in pres]))
            for s in pres:
                i = rows[(uu, s)][t]
                if len(pres) >= 2:
                    bU = bU_all
                else:
                    other = [float(u[x]) for s2 in sibs if s2 != s for x in rows[(uu, s2)].values()]
                    bU = float(np.mean(other)) if other else float(u[i])
                a = aE[s] + (float(u[i]) - bU)
                if t == 0:
                    a += omega * aS[s]
                adv[i] = a
    return adv, stats


# ── estimator "c" (12-04 audit, analysis/dopt_b1/supervise/readout_20261204) ─────────────────────────
# Measured on updates 7-9 with the estimator above: repair rows were 25% of rows and 72% of sum|A| (T4 repair
# 4.4% of rows, 54% of sum A^2); the top 5% of rows held 83% of sum A^2; j = 0 carried the same return twice
# (episode + step term, correlation .9996); rows at j >= 1 were credited with reward earned before them; a
# refused branch reply received up to +1.47 when a later decision of its session repaired the design; the
# baseline at j >= 1 of a repair group included siblings that had already ended at feasibility.
#
#   rtg_{k,j} = 1[u_{k,j} = 0] * sum_{t >= j} gamma^(c_{k,t} - c_{k,j}) r_{k,t}
#               reward following the decision (GAE, arXiv 1506.02438 section 2, Psi_t "reward following
#               action a_t"); an invalid reply changes no state, so it is credited with none of it
#   A^ret_{k,j} = w_j * (rtg_{k,j} - mean over the siblings present at index j of rtg), w_0 = 1 + omega (the
#               branch decision keeps the weight it had: GiGPO's episode + step term at the shared anchor),
#               w_j = 1 for j >= 1; 0 when fewer than two siblings are present at j (GiGPO's singleton rule)
#   A_{k,j}   = A^ret_{k,j} / max(1, S_cell / S_ref) + (u_{k,j} - b^u_{k,j})
#               cell = family | phase of the prefix. S_cell = running p95 - p5 range of A^ret over the cell's
#               rows in contrast groups, S_ref = median of S over cells. Large-scale cells are shrunk, small
#               ones are left as they are (DreamerV3, arXiv 2301.04104, return normalisation by
#               max(1, range): dividing small returns by a small scale amplifies noise; PopArt multi-task,
#               arXiv 1809.04474: per-task scale). No per-group std (Dr. GRPO arXiv 2503.20783; GiGPO
#               App. C). The validity term stays outside the scaling.
#   clip      the scaled return term is clipped to +-S_ref: after the cell scaling, the top 5% of rows still
#               held 67-85% of sum A^2 on updates 7-9 (single sessions with a 0.3-0.4 objective gain next to a
#               cell median near 0.001). The clip bounds one row's weight at the typical cell's range; order
#               inside a group is kept.
#   gain      one constant on the return term, fixed when the estimator was installed so that mean |A| equals
#               the first estimator's on updates 7-9: the resumed AdamW second moments were accumulated at
#               that scale. It changes no row's relative weight.
SCALE_BETA = 0.2         # EMA weight of one update's range
SCALE_MIN_ROWS = 20      # a cell's range is updated only from this many contrast rows in the update
SCALE_MIN_ROWS_BRANCH = 12   # estimator g: j = 0 contrast rows a cell's range needs (impl_cap5fv adv.py)


def _pctl(xs: List[float], q: float) -> float:
    return float(np.percentile(np.asarray(xs, dtype=np.float64), q))


def scale_ref(S: Dict[str, float]):
    vals = [v for v in S.values() if v > 0.0]
    return float(np.median(vals)) if vals else None


def scale_divisors(S: Dict[str, float]) -> Dict[str, float]:
    vals = [v for v in S.values() if v > 0.0]
    if not vals:
        return {}
    ref = float(np.median(vals))
    return {k: max(1.0, v / ref) for k, v in S.items() if v > 0.0}


def dopt_b1c_advantages(uid: Sequence[str], sess: Sequence[int], j: Sequence[int], c: Sequence[int],
                        r: Sequence[float], u: Sequence[float], cell: Sequence[str],
                        S: Dict[str, float], gamma: float = GAMMA, omega: float = OMEGA, gain: float = 1.0,
                        clip: bool = True) -> Tuple[np.ndarray, Dict[str, float], Dict[str, int]]:
    """Advantage per row, plus this batch's p95 - p5 range of the unscaled return term per cell (cells with
    at least SCALE_MIN_ROWS rows in contrast groups) and the row count behind each range."""
    n = len(uid)
    adv = np.zeros(n, dtype=np.float64)
    a_ret = np.zeros(n, dtype=np.float64)
    contrast = np.zeros(n, dtype=bool)
    rows: Dict[Tuple[str, int], Dict[int, int]] = defaultdict(dict)
    for i in range(n):
        if str(uid[i]).startswith("pad"):
            continue
        rows[(str(uid[i]), int(sess[i]))][int(j[i])] = i
    by_uid: Dict[str, List[int]] = defaultdict(list)
    for (uu, s) in rows:
        by_uid[uu].append(s)
    div = scale_divisors(S)
    ref = scale_ref(S) if clip else None
    for uu, sibs in by_uid.items():
        if len(sibs) < 2:
            continue
        rtg: Dict[int, float] = {}
        for s in sibs:
            d = rows[(uu, s)]
            js = sorted(d)
            for a, t in enumerate(js):
                i = d[t]
                if float(u[i]) < 0.0:
                    rtg[i] = 0.0
                    continue
                c0 = int(c[i])
                rtg[i] = float(sum(gamma ** max(0, int(c[d[t2]]) - c0) * float(r[d[t2]]) for t2 in js[a:]))
        T = max(max(rows[(uu, s)]) + 1 for s in sibs)
        idx: List[int] = []
        for t in range(T):
            pres = [s for s in sibs if t in rows[(uu, s)]]
            if len(pres) >= 2:
                bU_all = float(np.mean([float(u[rows[(uu, s)][t]]) for s in pres]))
                m = float(np.mean([rtg[rows[(uu, s)][t]] for s in pres]))
            for s in pres:
                i = rows[(uu, s)][t]
                idx.append(i)
                if len(pres) >= 2:
                    bU = bU_all
                    a_ret[i] = ((1.0 + omega) if t == 0 else 1.0) * (rtg[i] - m)
                else:
                    other = [float(u[x]) for s2 in sibs if s2 != s for x in rows[(uu, s2)].values()]
                    bU = float(np.mean(other)) if other else float(u[i])
                x = a_ret[i] / div.get(str(cell[i]), 1.0)
                if ref is not None:
                    x = min(max(x, -ref), ref)
                adv[i] = gain * x + (float(u[i]) - bU)
        if max(abs(a_ret[i]) for i in idx) > EPS:
            for i in idx:
                contrast[i] = True
    by_cell: Dict[str, List[float]] = defaultdict(list)
    for i in range(n):
        if contrast[i]:
            by_cell[str(cell[i])].append(float(a_ret[i]))
    ranges = {k: _pctl(v, 95) - _pctl(v, 5) for k, v in by_cell.items() if len(v) >= SCALE_MIN_ROWS}
    counts = {k: len(v) for k, v in by_cell.items()}
    return adv, ranges, counts


# t4d1 (12-14): the block below is impl_cap5fv/dopt_rl/adv.py's estimator g, unchanged. The t4d1 trainer passes one row per
# session (j = 0) with delta = the session's R0, lam 1, so A_raw = R0 (0 for an invalid first reply).
# ── estimator "g" (stage 64 cap4v, coordinator 12-09 build order; roundtable 20261209-152850-77db P3 (B) with the order's edits) ──
#   delta       per decision t of sibling k (head = phase0 of the session, cell = family | phase0), formed by the trainer in S_fit
#               units of the head:  delta_t = w(c_abs) r_raw,t / S_fit + alpha_F (V_F(s_{t+1}) - V_F(s_t))  [+ the prover term
#               alpha_mu (V_mu(s_end) - sibling mean) / S_fit on the session's last decision]; V_F = 0 at a terminal state
#   return      A_raw_{k,j} = 1[u_{k,j} = 0] sum_{l >= 0} lam^l delta_{k,j+l} over the session's later decisions (GAE, gamma 1,
#               lam .5); an invalid reply has A_raw = 0 (its delta still enters the earlier decisions' sums)
#   centring    A_ret = A_raw - mean over the siblings present at index j when n_j >= 2; A_ret = A_raw when n_j = 1 (V_F(s_j) is
#               then the baseline); every decision j >= 0 is trained, weight 1
#   scaling     x = clip(A_ret / max(1, S_cell / S_ref), +-S_ref), S_ref = median of S over the cells with S > 0; re-centred on the
#               present siblings' mean where n_j >= 2
#   validity    A = gain x + (u - b^u) (u = -KAPPA for a refused / malformed / unfinished reply; b^u as h)
#   ranges      p95 - p5 of A_ret over j = 0 contrast rows (min_rows 12) per cell; S starts empty (update 1 self-seeds), EMA .2
#   6-call amendment (coordinator 12-10): lam 1 (every reply on its own reward-to-go); zero_cells = cells with alpha_F = 0: a
#               lone sibling at index j (n_j = 1) in such a cell gets physical contrast 0 (A_ret 0, x 0), its validity term kept
#   cap5fv (stage 66, coordinator 12-11; attack A5, A6, A11; lam 1 in every cell, r3 section 5 item 4), all optional (absent =
#   cap4v exactly):
#     phys_valid   per row; False (an unvalued finisher-cell session or group) -> left out of the sibling mean m, the re-centring
#                  mx, the contrast flag and the ranges, A_ret 0, x 0; its validity term u - b^u is kept
#     u_excl_cells cells (the finisher improve cells) where a row with u < 0 is treated the same way (A5)
#     a sibling left alone among the valid ones at index j while others are present gets A_ret 0, x 0 (no valid peer)
#     uid_contrast set, filled with the uids whose j = 0 rows have contrast among valid rows (the sampler's signal, A6)
def dopt_b1g_advantages(uid: Sequence[str], sess: Sequence[int], j: Sequence[int], delta: Sequence[float],
                        u: Sequence[float], cell: Sequence[str], S: Dict[str, float], lam: float = 0.5,
                        gain: float = 1.0, min_rows: int = SCALE_MIN_ROWS_BRANCH, stats: dict = None,
                        zero_cells: Sequence[str] = (),
                        phys_valid: Optional[Sequence[bool]] = None, u_excl_cells: Sequence[str] = (),
                        uid_contrast: Optional[set] = None) -> Tuple[np.ndarray, Dict[str, float], Dict[str, int]]:
    zero_cells = frozenset(str(c) for c in zero_cells)
    u_excl = frozenset(str(c) for c in u_excl_cells)
    n = len(uid)
    pv = np.ones(n, dtype=bool) if phys_valid is None else np.asarray(phys_valid, dtype=bool)
    for i in range(n):
        if str(cell[i]) in u_excl and float(u[i]) < 0.0:
            pv[i] = False
    adv = np.zeros(n, dtype=np.float64)
    a_raw = np.zeros(n, dtype=np.float64)
    a_ret = np.zeros(n, dtype=np.float64)
    contrast = np.zeros(n, dtype=bool)
    clipped = np.zeros(n, dtype=bool)
    Sa = {k: float(v) for k, v in S.items() if float(v) > 0.0}
    ref = float(np.median(list(Sa.values()))) if Sa else None
    div = {k: max(1.0, v / ref) for k, v in Sa.items()} if ref else {}
    rows: Dict[Tuple[str, int], Dict[int, int]] = defaultdict(dict)
    for i in range(n):
        if str(uid[i]).startswith("pad"):
            continue
        rows[(str(uid[i]), int(sess[i]))][int(j[i])] = i
    for key, d in rows.items():                    # GAE within the session (decisions in j order)
        js = sorted(d)
        acc = 0.0
        for t in reversed(js):
            i = d[t]
            acc = float(delta[i]) + lam * acc
            a_raw[i] = acc if float(u[i]) >= 0.0 else 0.0
    by_uid: Dict[str, List[int]] = defaultdict(list)
    for (uu, s) in rows:
        by_uid[uu].append(s)
    for uu, sibs in by_uid.items():
        T = max(max(rows[(uu, s)]) + 1 for s in sibs)
        for t in range(T):
            pres = [s for s in sibs if t in rows[(uu, s)]]
            if not pres:
                continue
            ids = [rows[(uu, s)][t] for s in pres]
            vids = [i for i in ids if pv[i]]
            m = float(np.mean([a_raw[i] for i in vids])) if len(vids) >= 2 else 0.0
            x = {}
            for i in ids:
                if not pv[i] or (len(vids) == 1 and (str(cell[i]) in zero_cells or len(ids) >= 2)):
                    a_ret[i] = 0.0                          # unvalued / invalid in a finisher cell, or no valid peer
                    x[i] = 0.0                              # (lone sibling with alpha_F = 0): validity term below
                    continue
                a_ret[i] = a_raw[i] - m
                v = a_ret[i] / div.get(str(cell[i]), 1.0)
                if ref is not None:
                    clipped[i] = abs(v) > ref
                    v = min(max(v, -ref), ref)
                x[i] = v
            if len(vids) >= 2:
                mx = float(np.mean([x[i] for i in vids]))
                x = {i: (v - mx if pv[i] else v) for i, v in x.items()}
            if len(ids) >= 2:
                bU_all = float(np.mean([float(u[i]) for i in ids]))
            for s, i in zip(pres, ids):
                if len(ids) >= 2:
                    bU = bU_all
                else:
                    other = [float(u[q]) for s2 in sibs if s2 != s for q in rows[(uu, s2)].values()]
                    bU = float(np.mean(other)) if other else float(u[i])
                adv[i] = gain * x[i] + (float(u[i]) - bU)
            if t == 0 and len(vids) >= 2 and max(abs(a_ret[i]) for i in vids) > EPS:
                for i in vids:
                    contrast[i] = True
                if uid_contrast is not None:
                    uid_contrast.add(uu)
    by_cell: Dict[str, List[float]] = defaultdict(list)
    for i in range(n):
        if contrast[i]:
            by_cell[str(cell[i])].append(float(a_ret[i]))
    ranges = {k: _pctl(v, 95) - _pctl(v, 5) for k, v in by_cell.items() if len(v) >= min_rows}
    counts = {k: len(v) for k, v in by_cell.items()}
    if stats is not None:
        for i in range(n):
            if str(uid[i]).startswith("pad"):
                continue
            st = stats.setdefault(str(cell[i]), {"contrast_rows": 0, "clip_rows": 0, "ret_vals": [], "rows": 0,
                                                 "clip_all": 0, "abs_raw": 0.0})
            st["rows"] += 1
            st["clip_all"] += int(clipped[i])
            st["abs_raw"] += abs(float(a_raw[i]))
            if contrast[i]:
                st["contrast_rows"] += 1
                st["clip_rows"] += int(clipped[i])
                st["ret_vals"].append(float(a_ret[i]))
    return adv, ranges, counts


class AdvScale:
    """Running per-cell range of the return term, kept in <run>/adv_scale.json. `S` is what the current
    update divides by (ranges of earlier updates only); `update` folds one update's ranges in, once per
    step (a cached-rollout replay of the same step does not count twice)."""

    def __init__(self, path: str):
        import json
        import os
        self.path = path
        self.state = {"S": {}, "steps": [], "beta": SCALE_BETA}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.state = json.load(f)

    @property
    def S(self) -> Dict[str, float]:
        return dict(self.state["S"])

    @property
    def gain(self) -> float:
        return float(self.state.get("gain", 1.0))

    def update(self, step: int, ranges: Dict[str, float]) -> None:
        import json
        import os
        if int(step) in self.state["steps"]:
            return
        b = float(self.state.get("beta", SCALE_BETA))
        for k, v in ranges.items():
            old = self.state["S"].get(k)
            self.state["S"][k] = float(v) if old is None else (1.0 - b) * float(old) + b * float(v)
        self.state["steps"] = (self.state["steps"] + [int(step)])[-200:]
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.state, f, indent=1)
        os.replace(tmp, self.path)


def learning_potential(stat: dict) -> float:
    """Edge-of-competence value of one finished group: 1 if its siblings' returns differ, else 0.
    Scale-free, so arms of different reward scale (repair vs improve, T4 dollars vs T3 mass) compete
    on the chance of producing a contrast, not on the size of their rewards. Paprika
    (arXiv 2502.17543, section 3.4, Eq. 4) also uses a dimensionless value (sigma/mu)."""
    return 1.0 if (stat["n_sib"] >= 2 and stat["signal"]) else 0.0


# ── registry entry, so algorithm.adv_estimator=dopt_b1 names a real estimator ───────────
# verl/trainer/ppo/core_algos.py:113-150 (register_adv_est / get_adv_estimator_fn). The V1
# trainer never passes non_tensor_batch to it (verl/trainer/ppo/v1/trainer_base.py:1746-1752,
# verl/trainer/ppo/ray_trainer.py:248-263), so DoptTrainerSync calls dopt_b1_advantages
# directly; this wrapper serves the ray_trainer.compute_advantage path when a caller supplies
# the per-row fields in non_tensor_batch. Any non-'gae' name disables the critic
# (verl/trainer/ppo/utils.py need_critic).
try:
    import torch
    from verl.trainer.ppo.core_algos import ADV_ESTIMATOR_REGISTRY, register_adv_est

    if "dopt_b1" not in ADV_ESTIMATOR_REGISTRY:     # register_adv_est raises on a second, different fn
        @register_adv_est("dopt_b1")
        def compute_dopt_b1_advantage(token_level_rewards, response_mask, index=None, config=None,
                                      non_tensor_batch=None, batch=None, **_):
            assert non_tensor_batch is not None, "dopt_b1 needs dopt_sess / dopt_j / dopt_c / dopt_r / dopt_u per row"
            gamma = float(config.get("gamma", GAMMA)) if config is not None else GAMMA
            a, _ = dopt_b1_advantages(index, non_tensor_batch["dopt_sess"], non_tensor_batch["dopt_j"],
                                      non_tensor_batch["dopt_c"], non_tensor_batch["dopt_r"],
                                      non_tensor_batch["dopt_u"], gamma=gamma)
            A = torch.as_tensor(a, dtype=torch.float32, device=response_mask.device)[:, None] * response_mask
            return A, A
except ImportError:          # importable without veRL (pool builder on trace)
    pass
