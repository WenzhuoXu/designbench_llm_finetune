"""P7 fallback (design_v2.md section 9): the branch-pair rule and the pair-loss coefficients.

Scope: method and data only.

Pure functions, used by trainer.py in pair mode (the only project import is adv.EPS).

Pair rule (section 9.2). At most one branch pair per prefix draw (uid):
  - candidates: sibling pairs whose chosen branch decision is valid (u = 0) and whose branch
    decisions differ (parent and action);
  - among them, the pair with the greatest strictly positive R difference (chosen = higher R);
  - tied returns give no preference: a difference of at most EPS (= dopt_rl.adv.EPS, 1e-9, the
    threshold at which siblings' returns "differ" for a contrast group) is a tie, so float64
    summation residues between equal returns never become a pair;
  - only branch decisions (j = 0) are trained;
  - 9B pair mode (coordinator 12-07 15:35): a per-cell floor on the R difference. With `floor` given, a pair forms
    only if its R difference is at least floor[cell] (cell = family_id|phase0 of the prefix draw, row key "cell",
    as estimator c4's cells); a cell without a value keeps the EPS rule alone. Values are frozen in
    configs/pair_floor_9b.json (pair_prep/pair_floor_9b.py on run2's cached rollouts). Since the pair of a draw is
    already its largest eligible difference, the floor only decides whether a draw gives a pair, never which one.

Loss (section 9.3), per pair, with rho(y) = mean over y's sampled completion tokens of
[log pi_theta - log pi_ref] (the forced-close ids carry mask 0 and are excluded on both sides):
    m          = SCALE * (rho(chosen) - rho(rejected))
    loss(pair) = softplus(-m) + ALPHA * mean chosen-token NLL
    loss(step) = mean over the step's pairs
Implemented as gpg (-A * log pi) with per-row advantages (section 9.5 item 4):
    A_chosen   = SCALE * sigmoid(-m) + ALPHA
    A_rejected = -SCALE * sigmoid(-m)
with seq-mean-token-mean aggregation and global_batch_size = pairs in the step. With "old" log-probs
computed at the step's own parameters (one detached actor pass per optimizer step), the gradient of
sum_rows(-A * mean log pi) / n_pairs equals the gradient of the mean pair loss above.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

from dopt_rl.adv import EPS      # numpy only; adv's veRL registration is guarded by try/except ImportError

SCALE = 70.0       # margin scale, constant (section 9.4 (i): pref1's per-token operating point)
ALPHA = 1.0        # chosen-NLL weight (Pang et al. 2404.19733; pref1 dataxp_pref1.yaml:34)
PAIRS_PER_STEP = 64
LR = 1.2e-4        # section 9.4 (ii); set in the launch overrides (actor_rollout_ref.actor.optim.lr)
TEMPERATURE = 1.0  # actor and reference scored at T = 1 (dataxp_pref1.yaml:44)


def branch_decision(dopt: dict) -> Tuple[Optional[int], Optional[str]]:
    """Identity of a branch decision: (parent, action text) as the harness recorded them in the
    outcome (canonical action text for applied edits; the raw text for a refused one; (None, None)
    for a malformed reply)."""
    p = dopt.get("parent")
    try:
        p = None if p is None else int(p)
    except (TypeError, ValueError):
        p = None
    a = dopt.get("action")
    return p, (None if a is None else str(a))


def choose_pairs(branch_rows: Iterable[dict], floor: Optional[Dict[str, float]] = None) -> List[dict]:
    """branch_rows: one dict per (uid, session) branch row (j = 0) with keys
    {key, uid, sess, R, u, parent, action} (+ cell when floor is given). Returns one pair per uid at most:
    {uid, chosen, rejected, dR, chosen_sess, rejected_sess, cell}. floor: {cell: minimum R difference} (see above)."""
    by_uid: Dict[str, List[dict]] = defaultdict(list)
    for b in branch_rows:
        by_uid[str(b["uid"])].append(b)
    out: List[dict] = []
    for uid in sorted(by_uid):
        sibs = sorted(by_uid[uid], key=lambda b: int(b["sess"]))
        cell = sibs[0].get("cell")                        # every sibling of a draw continues the same prefix
        f_min = float(floor.get(str(cell), 0.0)) if floor else 0.0
        best = None
        for a in sibs:
            if float(a["u"]) != 0.0:
                continue                                  # the chosen decision must be valid
            for b in sibs:
                if b is a:
                    continue
                d = float(a["R"]) - float(b["R"])
                if not d > EPS:
                    continue                              # strictly positive R difference; ties (<= EPS) give nothing
                if d < f_min:
                    continue                              # 9B: below the cell's floor
                if (a.get("parent"), a.get("action")) == (b.get("parent"), b.get("action")):
                    continue                              # the branch decisions must differ
                cand = (d, -int(a["sess"]), -int(b["sess"]))
                if best is None or cand > best[0]:
                    best = (cand, a, b)
        if best is not None:
            _, a, b = best
            out.append({"uid": uid, "chosen": a["key"], "rejected": b["key"], "dR": float(a["R"]) - float(b["R"]),
                        "chosen_sess": int(a["sess"]), "rejected_sess": int(b["sess"]), "cell": cell})
    return out


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def pair_coefficients(rho_c: float, rho_r: float, scale: float = SCALE,
                      alpha: float = ALPHA) -> Tuple[float, float, float, float]:
    """(m, sigmoid(-m), A_chosen, A_rejected) from the detached mean log-ratios."""
    m = scale * (float(rho_c) - float(rho_r))
    s = _sigmoid(-m)
    return m, s, scale * s + alpha, -scale * s


def chunks(seq: List, n: int) -> List[List]:
    """Consecutive chunks of n items (section 9.3). v3 (Gemini v3 review item 4): a final remainder of
    fewer than n/2 items joins the previous chunk instead of taking a full optimizer step on its own, so
    every step sees between n/2 and 1.5n pairs (the loss is normalised by the chunk's own size)."""
    n = max(1, int(n))
    out = [seq[i:i + n] for i in range(0, len(seq), n)]
    if len(out) >= 2 and len(out[-1]) < n / 2:
        out[-2] = out[-2] + out[-1]
        out.pop()
    return out
