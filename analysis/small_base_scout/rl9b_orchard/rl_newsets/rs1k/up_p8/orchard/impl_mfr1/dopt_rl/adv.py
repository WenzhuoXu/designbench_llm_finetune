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

import math

import numpy as np

GAMMA = 0.95     # GiGPO App. E.1; S's own weight of one call's delay is about 1 - 0.7/B = 0.98 at B = 40
OMEGA = 1.0      # GiGPO Eq. 8, untuned in the paper
EPS = 1e-9       # siblings' returns "differ" (a contrast group) above this
ADV_TOL = 1e-12  # rows with |A| <= ADV_TOL are removed before any model pass (P7 item 3): an exactly
                 # zero row contributes zero gradient under gpg; the tolerance only drops float64
                 # cancellation residues (~1e-17)


def _gam(gamma, n: int) -> List[float]:
    """imp1: gamma per row. A float (rs1k: one gamma for every row) or one value per row (the row's cell gamma,
    trainer.py from data.dopt_cell_gamma); every row of a session belongs to one cell, so a session has one gamma."""
    if isinstance(gamma, (int, float)):
        return [float(gamma)] * n
    g = [float(x) for x in gamma]
    assert len(g) == n, (len(g), n)
    return g


def parse_key(key: str) -> Tuple[str, int, int]:
    uid, sess, j = key.rsplit("_", 2)       # same split as verl/trainer/ppo/v1/utils.py:182-185
    return uid, int(sess), int(j)


def dopt_b1_advantages(uid: Sequence[str], sess: Sequence[int], j: Sequence[int], c: Sequence[int],
                       r: Sequence[float], u: Sequence[float],
                       gamma=GAMMA, omega: float = OMEGA) -> Tuple[np.ndarray, Dict[str, dict]]:
    """Scalar advantage per row, plus per-uid group statistics for the prefix sampler.

    stats[uid]["signal"] is True when the siblings' returns differ (G or R): a contrast group in
    the sense of spec_v1 section 10. Validity differences alone do not count."""
    n = len(uid)
    gam = _gam(gamma, n)                     # imp1: per-row gamma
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
        R[key] = float(sum(gam[i] ** int(c[i]) * float(r[i]) for i in d.values()))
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
SCALE_MIN_ROWS_BRANCH = 12   # estimator g: j = 0 contrast rows a cell's range needs (impl_t4d1 adv.py)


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
                        S: Dict[str, float], gamma=GAMMA, omega: float = OMEGA, gain: float = 1.0,
                        clip: bool = True) -> Tuple[np.ndarray, Dict[str, float], Dict[str, int]]:
    """Advantage per row, plus this batch's p95 - p5 range of the unscaled return term per cell (cells with
    at least SCALE_MIN_ROWS rows in contrast groups) and the row count behind each range."""
    n = len(uid)
    gam = _gam(gamma, n)                     # imp1: per-row gamma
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
                rtg[i] = float(sum(gam[i] ** max(0, int(c[d[t2]]) - c0) * float(r[d[t2]]) for t2 in js[a:]))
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


# ── pkb1 (stage 6, STAGE6_GEMINI.md 2.2 C): Pass@K (sloo) on G+ plus RLOO on D, estimator g's scale and validity ──

def _comb(a: int, b: int) -> float:
    if b < 0 or a < 0 or b > a:
        return 0.0
    return float(math.comb(a, b))


def pkpo_terms(g_sorted: Sequence[float], K: int) -> Tuple[List[float], List[float]]:
    """s_i and J^(-i) for the ranks i = 1..n of g sorted ascending (Walder & Karkhanis arXiv:2505.15201 section 3,
    Eq. 29 as written in STAGE6_GEMINI.md 2.2 C); C(a, b) = 0 outside 0 <= b <= a."""
    n = len(g_sorted)
    cn, cn1 = _comb(n, K), _comb(n - 1, K)
    s, J = [], []
    for i in range(1, n + 1):
        si = _comb(i - 1, K - 1) * g_sorted[i - 1] + sum(_comb(r - 2, K - 2) * g_sorted[r - 1] for r in range(i + 1, n + 1))
        ji = (sum(_comb(r - 1, K - 1) * g_sorted[r - 1] for r in range(1, i))
              + sum(_comb(r - 2, K - 1) * g_sorted[r - 1] for r in range(i + 1, n + 1)))
        s.append(si / cn if cn > 0 else 0.0)
        J.append(ji / cn1 if cn1 > 0 else 0.0)
    return s, J


def dopt_pkb1_advantages(uid: Sequence[str], Gp: Sequence[float], D: Sequence[float], u: Sequence[float],
                         cell: Sequence[str], K_of: Dict[str, int], S: Dict[str, float], gain: float = 1.0,
                         min_rows: int = SCALE_MIN_ROWS_BRANCH, stats: dict = None,
                         phys_valid: Optional[Sequence[bool]] = None, uid_contrast: Optional[set] = None):
    """One row per session (its j = 0 row). Per group (uid): vids = rows with u >= 0 (u is 0 or -KAPPA) and phys_valid;
    n = |vids| < 2 -> A_ret = 0; else K = min(K_cell, n - 1), ranks by G+ ascending (stable), A_pkpo = (n / K) s_i -
    J^(-i), A_ret = A_pkpo + n / (n - 1) (D_i - mean D over vids); v_hat = (n / K^2) s_i + D_i. Estimator g (impl_t4d1
    dopt_b1g_advantages): x = clip(A_ret / max(1, S_cell / S_ref), +-S_ref), re-centred over vids; A = gain x + (u - b^u),
    b^u = the group's mean u. Rows outside vids: x = 0 (validity term only). Returns adv, ranges (p95 - p5 of A_ret over
    contrast rows, per cell with >= min_rows), counts, v_hat (None outside vids or n < 2)."""
    n_all = len(uid)
    pv = np.ones(n_all, dtype=bool) if phys_valid is None else np.asarray(phys_valid, dtype=bool)
    adv = np.zeros(n_all, dtype=np.float64)
    a_ret = np.zeros(n_all, dtype=np.float64)
    vhat: List[Optional[float]] = [None] * n_all
    contrast = np.zeros(n_all, dtype=bool)
    clipped = np.zeros(n_all, dtype=bool)
    Sa = {k: float(v) for k, v in S.items() if float(v) > 0.0}
    ref = float(np.median(list(Sa.values()))) if Sa else None
    div = {k: max(1.0, v / ref) for k, v in Sa.items()} if ref else {}
    by_uid: Dict[str, List[int]] = defaultdict(list)
    for i in range(n_all):
        if not str(uid[i]).startswith("pad"):
            by_uid[str(uid[i])].append(i)
    for uu, ids in by_uid.items():
        vids = [i for i in ids if pv[i] and float(u[i]) >= 0.0]
        n = len(vids)
        x = {i: 0.0 for i in ids}
        if n >= 2:
            K = max(1, min(int(K_of.get(str(cell[vids[0]]), 1)), n - 1))
            order = sorted(vids, key=lambda i: float(Gp[i]))
            s, J = pkpo_terms([float(Gp[i]) for i in order], K)
            Dm = float(np.mean([float(D[i]) for i in vids]))
            for q, i in enumerate(order):
                a_ret[i] = (n / K) * s[q] - J[q] + n / (n - 1) * (float(D[i]) - Dm)
                vhat[i] = (n / K ** 2) * s[q] + float(D[i])
            for i in vids:
                v = a_ret[i] / div.get(str(cell[i]), 1.0)
                if ref is not None:
                    clipped[i] = abs(v) > ref
                    v = min(max(v, -ref), ref)
                x[i] = v
            mx = float(np.mean([x[i] for i in vids]))
            for i in vids:
                x[i] -= mx
            if max(abs(a_ret[i]) for i in vids) > EPS:
                for i in vids:
                    contrast[i] = True
                if uid_contrast is not None:
                    uid_contrast.add(uu)
        bU = float(np.mean([float(u[i]) for i in ids]))
        for i in ids:
            adv[i] = gain * x[i] + (float(u[i]) - bU)
    by_cell: Dict[str, List[float]] = defaultdict(list)
    for i in range(n_all):
        if contrast[i]:
            by_cell[str(cell[i])].append(float(a_ret[i]))
    ranges = {k: _pctl(v, 95) - _pctl(v, 5) for k, v in by_cell.items() if len(v) >= min_rows}
    counts = {k: len(v) for k, v in by_cell.items()}
    if stats is not None:
        for i in range(n_all):
            if str(uid[i]).startswith("pad"):
                continue
            st = stats.setdefault(str(cell[i]), {"contrast_rows": 0, "clip_rows": 0, "rows": 0, "clip_all": 0,
                                                 "abs_ret": 0.0})
            st["rows"] += 1
            st["clip_all"] += int(clipped[i])
            st["abs_ret"] += abs(float(a_ret[i]))
            if contrast[i]:
                st["contrast_rows"] += 1
                st["clip_rows"] += int(clipped[i])
    return adv, ranges, counts, vhat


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


# ── txr1 (path stage 7, 12-17; STAGE7_GEMINI.md 2.3 D with PATH.md "Stage 7 (txr1), settled 12-17 23:00") ────────────
L_SOFT, L_MAX, U_BAD = 6400, 8000, -0.1      # DAPO soft overlong punishment (arXiv 2503.14476 Eq. 13): L_cache = L_max / 5
INVALID_KINDS = frozenset({"refused", "malformed", "unfinished"})


def txr1_u(kind, think_end, think_tokens) -> float:
    """Own-row validity / length term: -0.1 for refused / malformed / unfinished or a reply at the think budget; else
    0 up to 6,400 think tokens and -0.1 (L - 6,400) / 1,600 between 6,400 and 8,000 (every family, every trained row)."""
    if kind in INVALID_KINDS or str(think_end) == "budget":
        return U_BAD
    L = float(think_tokens or 0.0)
    if L >= L_MAX:
        return U_BAD
    return U_BAD * max(0.0, L - L_SOFT) / (L_MAX - L_SOFT)


def txr1_valid(kind, think_end, think_tokens) -> bool:
    """Physical validity of a reply: an action parsed and the thinking under 8,000 tokens (the soft zone stays in)."""
    return kind not in INVALID_KINDS and str(think_end) != "budget" and float(think_tokens or 0.0) < L_MAX


def _ret_terms(G: Sequence[float], D: Sequence[float], K: int):
    """max@K leave-one-out on G (pkpo_terms, stable ascending ranks) plus n / (n - 1) (D_i - mean D): (a_ret, v_hat)."""
    n = len(G)
    K = max(1, min(int(K), n - 1))
    order = sorted(range(n), key=lambda i: float(G[i]))
    s, J = pkpo_terms([float(G[i]) for i in order], K)
    Dm = float(np.mean([float(x) for x in D]))
    a, v = [0.0] * n, [0.0] * n
    for q, i in enumerate(order):
        a[i] = (n / K) * s[q] - J[q] + n / (n - 1) * (float(D[i]) - Dm)
        v[i] = (n / K ** 2) * s[q] + float(D[i])
    return a, v


def dopt_txr1_advantages(rows: List[dict], K_of: Dict[str, int], S: Dict[str, float], gain: float = 1.0,
                         min_rows: int = SCALE_MIN_ROWS_BRANCH, stats: dict = None, uid_contrast: Optional[set] = None,
                         B1: int = 2, w_trunk: float = 1.0, w_leaf: float = 0.5):
    """Per-row advantage for one update's rows (trainer._row_table rows with 'tree', 'Gp', 'D', 'pv', 'kind',
    'think_end', 'think_tokens'). txr1c (coordinator 12-18 00:00, code review items 3, 5-8):
    Flat starts (T4, T3): impl_pkb1's group rule: a group with any sibling unvalued (first row without pv / Gp) gets no
      return term; otherwise members = siblings whose first reply is physically valid (txr1_valid), max@K_c LOO on G+
      plus RLOO on D over the members (fewer than 2: no return term); first rows only.
    Tree starts (T1pub): a segment's value sits on its row stamped tree["first"].
      leaf member      = a valued leaf every row of which is physically valid;
      solo-trunk member= a valued trunk without leaves every row of which is physically valid;
      trunk member     = a trunk every row of which is physically valid with >= 1 member leaf; its G+ = max over its
                         member leaves, its D = their mean;
      leaf level: max@K_eff LOO on G+ plus RLOO on D over the tree's leaf members, plus (R_bl - R_b,other) / 2 when the
      trunk's other leaf is a member too; trunk level: the same over trunk and solo-trunk members with K_trunk =
      clip(round(K_c / B1), 1, floor(n / 2)); a level with fewer than 2 members: no return term. v_hat on members only.
      Each level scaled as estimator g (one scale per cell, re-centred over the level's members). Turn weights: a
      trunk's rows share w_trunk = 1, a leaf's rows share w_leaf = 1/2 (divided by the segment's row count), so a full
      tree weighs 8 units. Rows of non-members keep the length term only.
    Every row adds u - b^u (txr1_u); b^u = the mean of u over the rows at the same position within their segment at the
    same level (trunk + solo / leaf) of the start, or over the start's first rows (flat). Returns adv, ranges, v_hat."""
    n_all = len(rows)
    adv = np.zeros(n_all, dtype=np.float64)
    vhat: List[Optional[float]] = [None] * n_all
    u = [txr1_u(r.get("kind"), r.get("think_end"), r.get("think_tokens")) for r in rows]
    ok = [txr1_valid(r.get("kind"), r.get("think_end"), r.get("think_tokens")) for r in rows]
    Sa = {k: float(v) for k, v in S.items() if float(v) > 0.0}
    ref = float(np.median(list(Sa.values()))) if Sa else None
    div = {k: max(1.0, v / ref) for k, v in Sa.items()} if ref else {}
    by_cell: Dict[str, List[float]] = defaultdict(list)

    def scale(members: List[tuple], cell: str, uu: str) -> Dict[object, float]:
        """members [(id, a_ret)] -> {id: x}; records contrast ranges and stats."""
        x = {}
        for m, a in members:
            v = a / div.get(cell, 1.0)
            cl = ref is not None and abs(v) > ref
            if ref is not None:
                v = min(max(v, -ref), ref)
            x[m] = v
            if stats is not None:
                st = stats.setdefault(cell, {"contrast_rows": 0, "clip_rows": 0, "rows": 0, "clip_all": 0, "abs_ret": 0.0})
                st["rows"] += 1
                st["clip_all"] += int(cl)
                st["abs_ret"] += abs(float(a))
        if x:
            mx = float(np.mean(list(x.values())))
            for m in x:
                x[m] -= mx
        if members and max(abs(a) for _m, a in members) > EPS:
            by_cell[cell].extend(a for _m, a in members)
            if uid_contrast is not None:
                uid_contrast.add(uu)
            if stats is not None:
                stats[cell]["contrast_rows"] += len(members)
        return x

    def valued(i: int) -> bool:
        return bool(rows[i].get("pv")) and rows[i].get("Gp") is not None

    by_uid: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        if not str(r["uid"]).startswith("pad"):
            by_uid[str(r["uid"])].append(i)
    for uu, ids in by_uid.items():
        cell = f"{rows[ids[0]]['family_id']}|{rows[ids[0]]['phase0']}"
        Kc = int(K_of.get(cell, 1))
        tree = [i for i in ids if rows[i].get("tree")]
        if not tree:                                            # flat start: impl_pkb1's group rule, first rows only
            first = [i for i in ids if int(rows[i]["j"]) == 0]
            x = {}
            if first and all(valued(i) for i in first):
                mem = [i for i in first if ok[i]]
                if len(mem) >= 2:
                    a, v = _ret_terms([float(rows[i]["Gp"]) for i in mem],
                                      [float(rows[i].get("D") or 0.0) for i in mem], Kc)
                    for q, i in enumerate(mem):
                        vhat[i] = v[q]
                    x = scale(list(zip(mem, a)), cell, uu)
            bU = float(np.mean([u[i] for i in first])) if first else 0.0
            for i in first:
                adv[i] = gain * x.get(i, 0.0) + (u[i] - bU)
            continue
        seg: Dict[tuple, List[int]] = defaultdict(list)         # (b, seg, l) -> row ids in decision order
        for i in sorted(tree, key=lambda i: int(rows[i]["j"])):
            t = rows[i]["tree"]
            seg[(int(t["b"]), str(t["seg"]), t.get("l"))].append(i)
        first_of = {k: next((i for i in rr if rows[i]["tree"].get("first")), None) for k, rr in seg.items()}
        all_ok = {k: all(ok[i] for i in rr) for k, rr in seg.items()}
        leaves = {}                                             # (b, l) -> (G, D) of leaf members
        for (b, sg, l), rr in seg.items():
            f = first_of[(b, sg, l)]
            if sg == "leaf" and f is not None and valued(f) and all_ok[(b, sg, l)]:
                leaves[(b, l)] = (float(rows[f]["Gp"]), float(rows[f].get("D") or 0.0))
        xl: Dict[tuple, float] = {}
        if len(leaves) >= 2:
            keys = sorted(leaves, key=lambda k: (k[0], -1 if k[1] is None else k[1]))
            a, v = _ret_terms([leaves[k][0] for k in keys], [leaves[k][1] for k in keys], Kc)
            for q, k in enumerate(keys):
                b, l = k
                sib = next((k2 for k2 in leaves if k2[0] == b and k2 != k), None)
                if sib is not None:
                    a[q] += 0.5 * ((leaves[k][0] + leaves[k][1]) - (leaves[sib][0] + leaves[sib][1]))
                vhat[first_of[(b, "leaf", l)]] = v[q]
            xl = scale(list(zip(keys, a)), cell, uu)
        trunks = {}                                             # b -> (G, D) of trunk / solo-trunk members
        for (b, sg, l), rr in seg.items():
            if not all_ok[(b, sg, l)]:
                continue
            if sg == "trunk":
                ls = [leaves[k] for k in leaves if k[0] == b]
                if ls:
                    trunks[b] = (max(g for g, _d in ls), float(np.mean([d for _g, d in ls])))
            elif sg == "solo":
                f = first_of[(b, sg, l)]
                if f is not None and valued(f):
                    trunks[b] = (float(rows[f]["Gp"]), float(rows[f].get("D") or 0.0))
        xt: Dict[int, float] = {}
        if len(trunks) >= 2:
            tb = sorted(trunks)
            Kt = max(1, min(int(round(Kc / float(B1))), len(tb) // 2))
            a, _v = _ret_terms([trunks[b][0] for b in tb], [trunks[b][1] for b in tb], Kt)
            xt = scale(list(zip(tb, a)), cell, uu)
        # length baseline per depth: rows at the same position within their segment, per level
        depth_u: Dict[tuple, List[float]] = defaultdict(list)
        for (b, sg, l), rr in seg.items():
            lev = "leaf" if sg == "leaf" else "trunk"
            for q, i in enumerate(rr):
                depth_u[(lev, q)].append(u[i])
        bU = {k: float(np.mean(v)) for k, v in depth_u.items()}
        for (b, sg, l), rr in seg.items():
            lev = "leaf" if sg == "leaf" else "trunk"
            nr = max(1, len(rr))
            ret = gain * (w_leaf * xl.get((b, l), 0.0) if lev == "leaf" else w_trunk * xt.get(b, 0.0)) / nr
            for q, i in enumerate(rr):
                adv[i] = ret + (u[i] - bU[(lev, q)])
    ranges = {k: _pctl(v, 95) - _pctl(v, 5) for k, v in by_cell.items() if len(v) >= min_rows}
    return adv, ranges, vhat


# ── fcr1 (path stage 9, 12-20; STAGE9_GEMINI.md 3.3 D with the coordinator's order of 12-20 09:20) ─────────────────────
def fcr1_scale(a: float, cell: str, S: Dict[str, float], ref: Optional[float]) -> Tuple[float, bool]:
    """Symmetric per-cell standardisation: clip(a / max(S_cell, EPS) * S_ref, -S_ref, S_ref). A cell without an S yet (it
    self-seeds once it has min_rows contrast rows in one update) keeps a (clipped at +-S_ref); no S at all: a, unclipped."""
    if ref is None:
        return float(a), False
    s = S.get(cell)
    v = float(a) / max(float(s), EPS) * ref if s is not None and s > 0.0 else float(a)
    return min(max(v, -ref), ref), abs(v) > ref


def dopt_fcr1_advantages(rows: List[dict], K_of: Dict[str, int], S: Dict[str, float], gain: float = 1.0,
                         min_rows: int = SCALE_MIN_ROWS_BRANCH, stats: dict = None, uid_contrast: Optional[set] = None,
                         all_turns: frozenset = frozenset()):
    """Per-row advantage and row weight for one update's flat rows (trainer._row_table rows; no trees in fcr1).
    A start's group = its trajectories (sessions; an injected E_c trajectory tau* is session 99 of the group). Return term
    only when every trajectory's first row is valued (pv, Gp; impl_pkb1's group rule); members (vids) = trajectories whose
    trained rows are all physically valid (txr1_valid); n = |vids| >= 2: A_ret = max@K_eff LOO on G+ plus RLOO on D
    (_ret_terms, K_eff = min(K_c, n - 1)); v_hat on the members' first rows whatever the contrast (progress.jsonl).
    DAPO dynamic sampling: a group with fewer than 2 members, an unvalued trajectory, or max |A_ret| <= EPS gets A = 0 on
    every row (the trainer drops them before any model pass), so neither the length term nor the KL of its rows is trained.
    In an active group: x_i = fcr1_scale(A_ret_i) re-centred over the members; trained rows = every row of a trajectory in a
    cell of all_turns (T1pub|repair), the first row elsewhere; A_ij = gain x_i + (u_ij - b^u_j), b^u_j = mean u over the
    group's trajectories with a trained row at depth j (u - b^u = 0 when only one reaches j); non-members get the length
    term only. Row weight w_row = 1 / L_i (L_i = trained rows of trajectory i) on every trained row, 1 elsewhere.
    Returns adv, ranges (p95 - p5 of A_ret over the contrast groups' members per cell, >= min_rows), v_hat, w_row."""
    n_all = len(rows)
    adv = np.zeros(n_all, dtype=np.float64)
    wrow = [1.0] * n_all
    vhat: List[Optional[float]] = [None] * n_all
    u = [txr1_u(r.get("kind"), r.get("think_end"), r.get("think_tokens")) for r in rows]
    ok = [txr1_valid(r.get("kind"), r.get("think_end"), r.get("think_tokens")) for r in rows]
    Sa = {k: float(v) for k, v in S.items() if float(v) > 0.0}
    ref = float(np.median(list(Sa.values()))) if Sa else None
    by_cell: Dict[str, List[float]] = defaultdict(list)
    by_uid: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        if not str(r["uid"]).startswith("pad"):
            by_uid[str(r["uid"])].append(i)
    for uu, ids in by_uid.items():
        cell = f"{rows[ids[0]]['family_id']}|{rows[ids[0]]['phase0']}"
        Kc = int(K_of.get(cell, 1))
        multi = cell in all_turns
        traj: Dict[int, List[int]] = defaultdict(list)
        for i in sorted(ids, key=lambda i: int(rows[i]["j"])):
            traj[int(rows[i]["sess"])].append(i)
        firsts = {s: rr[0] for s, rr in traj.items() if int(rows[rr[0]]["j"]) == 0}
        trained = {s: (list(rr) if multi else [rr[0]]) for s, rr in traj.items() if s in firsts}
        valued = len(firsts) == len(traj) and all(
            bool(rows[f].get("pv")) and rows[f].get("Gp") is not None for f in firsts.values())
        mem = sorted(s for s in trained if all(ok[i] for i in trained[s]))
        if not valued or len(mem) < 2:
            continue
        a, v = _ret_terms([float(rows[firsts[s]]["Gp"]) for s in mem],
                          [float(rows[firsts[s]].get("D") or 0.0) for s in mem], Kc)
        for q, s in enumerate(mem):
            vhat[firsts[s]] = v[q]
        st = None
        if stats is not None:
            st = stats.setdefault(cell, {"contrast_rows": 0, "clip_rows": 0, "rows": 0, "clip_all": 0, "abs_ret": 0.0,
                                         "groups": 0, "groups_active": 0})
            st["groups"] += 1
        if max(abs(x) for x in a) <= EPS:
            continue                                            # DAPO: no return contrast, the whole group is dropped
        x = {}
        for q, s in enumerate(mem):
            x[s], cl = fcr1_scale(a[q], cell, Sa, ref)
            if st is not None:
                st["rows"] += 1
                st["clip_all"] += int(cl)
                st["clip_rows"] += int(cl)
                st["abs_ret"] += abs(float(a[q]))
                st["contrast_rows"] += 1
        mx = float(np.mean(list(x.values())))
        for s in x:
            x[s] -= mx
        by_cell[cell].extend(a)
        if st is not None:
            st["groups_active"] += 1
        if uid_contrast is not None:
            uid_contrast.add(uu)
        depth: Dict[int, List[float]] = defaultdict(list)
        for s, rr in trained.items():
            for q, i in enumerate(rr):
                depth[q].append(u[i])
        bU = {q: (float(np.mean(v_)) if len(v_) >= 2 else None) for q, v_ in depth.items()}
        for s, rr in trained.items():
            L = max(1, len(rr))
            for q, i in enumerate(rr):
                adv[i] = gain * x.get(s, 0.0) + ((u[i] - bU[q]) if bU[q] is not None else 0.0)
                wrow[i] = 1.0 / L if multi else 1.0
    ranges = {k: _pctl(v, 95) - _pctl(v, 5) for k, v in by_cell.items() if len(v) >= min_rows}
    return adv, ranges, vhat, wrow


# ── mfr1 (path stage 11, 12-21; STAGE11_GEMINI.md 3.3 C / D with its "Coordinator gate (12-21)") ─────────────────────
# Budget-closed groups, unclipped per-cell RMS scale, trajectory-level overlong term in units of sigma_ref.
#   vids (members) = the start's trajectories whose first row is valued (pv, Gp) and whose valuation lost no design to a
#     missing finish (pk.fin_missing = 0); only those infrastructure cases leave the group. A trajectory with a model-caused
#     failure in ANY executed turn (think budget / >= 8,000 think tokens, malformed, refused = an action the harness
#     rejected, unfinished = no answer; adv.INVALID_KINDS) stays in with G+ = 0 and D = min(0, D).
#   trained turns: T3|improve (all_turns) j = 0..j_end, j_end = L_i - 1 on a failed trajectory or one with G+ = 0 and D = 0,
#     else max(j of the last credited class's first call, j of the drop's call, last j with u < 0); w_row = 1 / (j_end + 1)
#     on those turns (sum 1 per trajectory), the later turns untrained. Other cells: j = 0, w_row = 1.
#   A_ret = max@K_eff LOO on G+ plus n / (n - 1) (D - mean D) over vids (_ret_terms); DAPO drop when max |A_ret| <= EPS.
#   scale: x_i = A_ret_i * sigma_ref / sigma_cell (no clip), re-centred over vids; sigma_cell = EMA (adv.AdvScale, beta .2)
#     of the RMS of A_ret over the cell's active members (>= min_rows of them, SCALE_MIN_ROWS_BRANCH = 12), w_row-weighted
#     per trajectory (= the plain mean over trajectories, since sum_j w_row = 1); sigma_ref = median of the cells' sigma.
#   u_ij = sigma_ref x mfr1_unit_u (0 up to 6,400 think tokens, linear to -1 at 8,000, -1 on a failure; DAPO Eq. 13 with
#     L_cache = L_max / 5); u_i = min over the trained turns; A_ij = gain x_i + (u_i - mean_vids u).
#   T2pub|anchor rows (kl_anchor) take no part: A = 0 (the trainer keeps them for the KL term).
def mfr1_unit_u(kind, think_end, think_tokens) -> float:
    """txr1_u / |U_BAD|: 0 up to L_SOFT think tokens, linear to -1 at L_MAX, -1 on a failure (in [-1, 0])."""
    return txr1_u(kind, think_end, think_tokens) / abs(U_BAD)


def mfr1_traj(rows: List[dict], rr: List[int], multi: bool) -> Optional[dict]:
    """One trajectory (row indices sorted by j) under the mfr1 rules (comment above), or None without a j = 0 row."""
    f = rr[0]
    r0 = rows[f]
    if int(r0["j"]) != 0:
        return None
    pk = r0.get("pk") or {}
    infra = (not r0.get("pv")) or r0.get("Gp") is None or int(pk.get("fin_missing") or 0) > 0
    failed = any(not txr1_valid(rows[i].get("kind"), rows[i].get("think_end"), rows[i].get("think_tokens")) for i in rr)
    G = 0.0 if (failed or r0.get("Gp") is None) else max(0.0, float(r0["Gp"]))
    D = min(0.0, float(r0.get("D") or 0.0))
    uu = [mfr1_unit_u(rows[i].get("kind"), rows[i].get("think_end"), rows[i].get("think_tokens")) for i in rr]
    if not multi:
        j_end = 0
    elif failed or (G <= 0.0 and D >= 0.0):
        j_end = len(rr) - 1
    else:
        def j_of(c):
            if c is None:
                return len(rr) - 1
            for q, i in enumerate(rr):
                ca = rows[i].get("c_abs")
                if ca is not None and int(ca) >= int(c):
                    return q
            return len(rr) - 1
        cand = []
        if G > 0.0:
            cand.append(j_of(pk.get("c_last_G")))
        if D < 0.0:
            cand.append(j_of(pk.get("c_drop")))
        neg = [q for q, x in enumerate(uu) if x < 0.0]
        if neg:
            cand.append(max(neg))
        j_end = max(cand) if cand else len(rr) - 1
    return {"first": f, "G": G, "D": D, "infra": bool(infra), "failed": bool(failed), "j_end": int(j_end),
            "rows": list(rr[:j_end + 1]) if multi else [f], "u_unit": min(uu[:j_end + 1]) if multi else uu[0]}


def dopt_mfr1_advantages(rows: List[dict], K_of: Dict[str, int], S: Dict[str, float], gain: float = 1.0,
                         min_rows: int = SCALE_MIN_ROWS_BRANCH, stats: dict = None, uid_contrast: Optional[set] = None,
                         all_turns: frozenset = frozenset()):
    """mfr1 advantages (comment above). Returns adv, ranges (RMS of A_ret over each cell's active members, >= min_rows),
    v_hat (members' first rows, every group with >= 2 members), w_row."""
    n_all = len(rows)
    adv = np.zeros(n_all, dtype=np.float64)
    wrow = [1.0] * n_all
    vhat: List[Optional[float]] = [None] * n_all
    Sa = {k: float(v) for k, v in S.items() if float(v) > 0.0}
    ref = float(np.median(list(Sa.values()))) if Sa else None
    amp = ref if ref is not None else abs(U_BAD)        # no scale anywhere yet: the installed amplitude
    by_cell: Dict[str, List[float]] = defaultdict(list)
    by_uid: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        if not str(r["uid"]).startswith("pad"):
            by_uid[str(r["uid"])].append(i)
    for uu, ids in by_uid.items():
        if any(rows[i].get("kl_anchor") for i in ids):
            continue                                        # T2pub|anchor: KL only
        cell = f"{rows[ids[0]]['family_id']}|{rows[ids[0]]['phase0']}"
        Kc = int(K_of.get(cell, 1))
        multi = cell in all_turns
        traj: Dict[int, List[int]] = defaultdict(list)
        for i in sorted(ids, key=lambda i: int(rows[i]["j"])):
            traj[int(rows[i]["sess"])].append(i)
        tj = {s: mfr1_traj(rows, rr, multi) for s, rr in traj.items()}
        mem = sorted(s for s, t in tj.items() if t is not None and not t["infra"])
        st = None
        if stats is not None:
            st = stats.setdefault(cell, {"contrast_rows": 0, "clip_rows": 0, "rows": 0, "clip_all": 0, "abs_ret": 0.0,
                                         "groups": 0, "groups_active": 0, "failed": 0, "infra": 0, "members": 0})
            st["infra"] += sum(1 for t in tj.values() if t is not None and t["infra"])
        if len(mem) < 2:
            continue
        a, v = _ret_terms([tj[s]["G"] for s in mem], [tj[s]["D"] for s in mem], Kc)
        for q, s in enumerate(mem):
            vhat[tj[s]["first"]] = v[q]
        if st is not None:
            st["groups"] += 1
            st["members"] += len(mem)
            st["failed"] += sum(1 for s in mem if tj[s]["failed"])
        if max(abs(x) for x in a) <= EPS:
            continue                                        # DAPO: no return contrast, the whole group is dropped
        s_c = Sa.get(cell)
        x = {s: (float(a[q]) * ref / max(s_c, EPS) if (s_c is not None and ref is not None) else float(a[q]))
             for q, s in enumerate(mem)}
        mx = float(np.mean(list(x.values())))
        for s in x:
            x[s] -= mx
        by_cell[cell].extend(float(y) for y in a)
        if st is not None:
            st["groups_active"] += 1
            st["rows"] += len(mem)
            st["contrast_rows"] += len(mem)
            st["abs_ret"] += float(sum(abs(float(y)) for y in a))
        if uid_contrast is not None:
            uid_contrast.add(uu)
        u = {s: amp * tj[s]["u_unit"] for s in mem}
        bU = float(np.mean(list(u.values())))
        for s in mem:
            t = tj[s]
            w = 1.0 / (t["j_end"] + 1) if multi else 1.0
            for i in t["rows"]:
                adv[i] = gain * x[s] + (u[s] - bU)
                wrow[i] = w
    ranges = {k: float(math.sqrt(float(np.mean(np.square(v))))) for k, v in by_cell.items() if len(v) >= min_rows}
    return adv, ranges, vhat, wrow
