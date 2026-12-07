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
from typing import Dict, List, Sequence, Tuple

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
#
# ── estimator "c3" (r3, coordinator 12-07 12:55; dopt.adv_version c3) ─────────────────────────────────────────────
#   branch only  rows at j >= 1 get A = 0, validity term included, so DoptTrainerSync._balance_batch's |A| > ADV_TOL
#                filter drops them before any model pass; the j = 0 row keeps its full reward-to-go over the
#                continuation (both calls), w_0 = 1 + omega and its validity term. Ranges (and so S) come from j = 0
#                contrast rows only, the only rows trained.
#   two-sided    A^ret / (S_cell / S_ref) for every cell with S_cell > 0: every cell's running p95 - p5 range is
#                mapped to S_ref (the median over cells), small-scale cells are scaled up as large ones are scaled
#                down (PopArt multi-task, arXiv 1809.04474: per-task scale in both directions). The clip at +-S_ref
#                stays. A cell without a range yet is left unscaled (divisor 1), as in estimator c.
SCALE_BETA = 0.2         # EMA weight of one update's range
SCALE_MIN_ROWS = 20      # a cell's range is updated only from this many contrast rows in the update


def _pctl(xs: List[float], q: float) -> float:
    return float(np.percentile(np.asarray(xs, dtype=np.float64), q))


def scale_ref(S: Dict[str, float]):
    vals = [v for v in S.values() if v > 0.0]
    return float(np.median(vals)) if vals else None


def scale_divisors(S: Dict[str, float], two_sided: bool = False) -> Dict[str, float]:
    vals = [v for v in S.values() if v > 0.0]
    if not vals:
        return {}
    ref = float(np.median(vals))
    if two_sided:
        return {k: v / ref for k, v in S.items() if v > 0.0}
    return {k: max(1.0, v / ref) for k, v in S.items() if v > 0.0}


def dopt_b1c_advantages(uid: Sequence[str], sess: Sequence[int], j: Sequence[int], c: Sequence[int],
                        r: Sequence[float], u: Sequence[float], cell: Sequence[str],
                        S: Dict[str, float], gamma: float = GAMMA, omega: float = OMEGA, gain: float = 1.0,
                        clip: bool = True, branch_only: bool = False,
                        two_sided: bool = False) -> Tuple[np.ndarray, Dict[str, float], Dict[str, int]]:
    """Advantage per row, plus this batch's p95 - p5 range of the unscaled return term per cell (cells with
    at least SCALE_MIN_ROWS rows in contrast groups) and the row count behind each range.
    branch_only / two_sided: estimator c3 (see above); both False is estimator c, row for row."""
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
    div = scale_divisors(S, two_sided=two_sided)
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
        if branch_only:
            T = min(T, 1)                   # c3: rows at j >= 1 keep A = 0 (validity included) and no range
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
