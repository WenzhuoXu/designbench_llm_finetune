"""cap4 training-only value model V (coordinator 12-09; analysis/b27_eval_20261207/PLAN_cap4_20261209.md (2) "Training-only
value model V"). V is used by DoptTrainerSync only, as the baseline of the second reply (j = 1) of the new-credit improve
cells; the actor never sees it or calls it, and its prompt is unchanged.

Scope: method and data only.

One module, imported by three processes, so the inputs are computed by the same code everywhere:
  harness_worker.py (bundle python)   raw_features(...) on the live episode before each reply (pre-reply state)
  scripts/fit_value.py (CPU job)      raw_features(...) on logged episodes, labels, the fit
  trainer.py (veRL python)            feature_matrix(...) + GBDT.predict on the j = 1 rows of an update

Inputs (family-free contract, E40; no design variables, no family id, no witness), before the reply:
  calls_left_ep     B - calls made in the episode
  k_left, d_left    charged calls and decisions left in the session window (set by the caller)
  gain_start        U(incumbent now) - U(first feasible incumbent of the episode)
  gain_1/3/5        U(now) - U(held state m charged calls ago); a held state without a feasible incumbent, or one before the
                    episode's first call, counts as the first feasible incumbent (no gain before feasibility)
  calls_since_gain  charged calls since the incumbent last improved (becoming feasible counts as improving)
  last{1,2,3}_*     outcome of the last three decisions (one-hot): gain / nogain / infeas / invalid (all 0: no decision)
  margin_1..3       the incumbent's three smallest normalised constraint margins, clipped to [-10, 10], padded with 10
  n_constraints     number of constraints of the problem
U is the session cell's reward unit (dopt_rl/reward.py): T4|improve ln-cost, U = -ln(C + .01) (min); every other cell the
objective / s_P signed by direction. The four gains are divided by S_fit,cell when the matrix is built (feature_matrix), so
the raw features stay in reward units.
"""

from __future__ import annotations

import json
import math
from typing import Dict, List, Optional, Sequence

from dopt_rl.reward import INVALID, LOG_OFFSET, UTILITY

GAIN_KEYS = ("gain_start", "gain_1", "gain_3", "gain_5")
OUTCOMES = ("gain", "nogain", "infeas", "invalid")
FEATURES = (["calls_left_ep", "k_left", "d_left"] + list(GAIN_KEYS) + ["calls_since_gain"]
            + [f"last{i}_{o}" for i in (1, 2, 3) for o in OUTCOMES]
            + ["margin_1", "margin_2", "margin_3", "n_constraints"])
MARGIN_CLIP = 10.0


def utility(obj: float, direction: str, s_P: float, cell: str) -> float:
    """Reward-unit level of a feasible incumbent: r = U(after) - U(before) (reward.call_reward, C_O = 1)."""
    if UTILITY.get(cell) == "log":
        v = math.log(max(0.0, float(obj)) + LOG_OFFSET)
        return -v if direction == "min" else v
    return (-float(obj) if direction == "min" else float(obj)) / float(s_P)


def _feasible(res: dict) -> bool:
    return bool(res and res.get("feasible") and res.get("objective") is not None)


def _better(a: float, b: float, direction: str) -> bool:
    return a < b if direction == "min" else a > b


class Walker:
    """Held state of an episode, fed one logged record at a time (supplied nodes, then decisions in order). Its
    incumbent rule is dopt Episode.incumbent (best feasible objective, the first such node on a tie)."""

    def __init__(self, problem: dict, s_P: float, cell: str):
        self.direction = (problem.get("objective") or {}).get("direction", "min")
        self.n_c = len(problem.get("constraints") or [])
        self.B = int(problem.get("budget_B") or 0)
        self.s_P = float(s_P)
        self.cell = str(cell)
        self.best_obj: Optional[float] = None
        self.best_res: Optional[dict] = None
        self.calls = 0
        self.U_first: Optional[float] = None
        self.U_by_calls: Dict[int, Optional[float]] = {0: None}   # held utility after c charged calls
        self.last_gain_calls = 0
        self.outcomes: List[str] = []

    @property
    def U(self) -> Optional[float]:
        return None if self.best_obj is None else utility(self.best_obj, self.direction, self.s_P, self.cell)

    def _hold(self, res: dict) -> bool:
        """Add one solver result to the held set; True if the incumbent improved (or first became feasible)."""
        if not _feasible(res):
            return False
        o = float(res["objective"])
        if self.best_obj is None or _better(o, self.best_obj, self.direction):
            self.best_obj, self.best_res = o, res
            return True
        return False

    def supplied(self, node: dict) -> None:
        if self._hold((node or {}).get("result") or {}):
            if self.U_first is None:
                self.U_first = self.U
            self.last_gain_calls = 0
        self.U_by_calls[0] = self.U

    def decision(self, rec: dict) -> None:
        o = rec.get("outcome") or {}
        kind = o.get("kind")
        node = rec.get("node") or {}
        res = node.get("result") or {}
        gained = False
        if node and node.get("result") is not None and kind not in INVALID:
            gained = self._hold(res)
        call = o.get("call")
        if call is None and rec.get("remaining") is not None and self.B:
            call = self.B - int(rec["remaining"])
        self.calls = int(call) if call is not None else self.calls + int(o.get("charged") or 0)
        if gained:
            if self.U_first is None:
                self.U_first = self.U
            self.last_gain_calls = self.calls
        self.U_by_calls[self.calls] = self.U
        if kind in INVALID:
            self.outcomes.append("invalid")
        elif gained:
            self.outcomes.append("gain")
        elif (node and node.get("result") is not None and not _feasible(res)) or kind == "divergence":
            self.outcomes.append("infeas")
        else:
            self.outcomes.append("nogain")

    def _U_at(self, c: int) -> float:
        """Held utility after c charged calls (the latest record at or before c); before feasibility, U_first."""
        c = max(0, int(c))
        ks = [k for k in self.U_by_calls if k <= c]
        u = self.U_by_calls[max(ks)] if ks else None
        return self.U_first if u is None else u

    def features(self) -> Optional[dict]:
        """Pre-reply raw features of the next decision (k_left / d_left set by the caller); None without a feasible
        incumbent (V is fitted and used at feasible-incumbent states only)."""
        U = self.U
        if U is None:
            return None
        f = {"calls_left_ep": float(self.B - self.calls),
             "gain_start": U - float(self.U_first),
             "calls_since_gain": float(self.calls - self.last_gain_calls)}
        for m in (1, 3, 5):
            f[f"gain_{m}"] = U - self._U_at(self.calls - m)
        last = self.outcomes[-3:][::-1]
        for i in (1, 2, 3):
            for oc in OUTCOMES:
                f[f"last{i}_{oc}"] = 1.0 if (len(last) >= i and last[i - 1] == oc) else 0.0
        ms = []
        for c in (self.best_res or {}).get("constraints") or []:
            m = c.get("margin")
            try:
                m = float(m)
            except (TypeError, ValueError):
                continue
            if math.isfinite(m):
                ms.append(min(max(m, -MARGIN_CLIP), MARGIN_CLIP))
        ms = sorted(ms)[:3] + [MARGIN_CLIP] * max(0, 3 - len(ms))
        for i in range(3):
            f[f"margin_{i + 1}"] = ms[i]
        f["n_constraints"] = float(self.n_c)
        return f


def raw_features(problem: dict, supplied: Sequence[dict], records: Sequence[dict], s_P: float, cell: str) -> Optional[dict]:
    """Pre-reply raw features after the given supplied nodes and decision records (harness_worker.py, at _next)."""
    w = Walker(problem, s_P, cell)
    for n in supplied:
        w.supplied(n)
    for r in records:
        w.decision(r)
    return w.features()


def feature_matrix(raws: Sequence[dict], k_left: Sequence[int], d_left: Sequence[int], s_fit: Sequence[float]):
    """Rows in FEATURES order; the four gains divided by the row cell's S_fit."""
    import numpy as np
    X = np.zeros((len(raws), len(FEATURES)), dtype=np.float64)
    for i, (f, k, d, s) in enumerate(zip(raws, k_left, d_left, s_fit)):
        for jx, name in enumerate(FEATURES):
            if name == "k_left":
                X[i, jx] = float(k)
            elif name == "d_left":
                X[i, jx] = float(d)
            elif name in GAIN_KEYS:
                X[i, jx] = float(f.get(name, 0.0)) / float(s)
            else:
                X[i, jx] = float(f.get(name, 0.0))
    return X


class GBDT:
    """Squared-error gradient-boosted regression trees (Friedman 2001, Algorithm 2 with shrinkage; histogram splits).
    Serialised as JSON: {"features", "init", "lr", "trees": [{"f", "t", "l", "r", "v"}], "S_fit", "meta"}; a node with
    f = -1 is a leaf with value v; otherwise rows with x[f] <= t go to l, others to r."""

    def __init__(self, d: dict):
        import numpy as np
        self.d = d
        self.features = list(d["features"])
        assert self.features == FEATURES, "value model built for another feature list"
        self.init = float(d["init"])
        self.lr = float(d["lr"])
        self.S_fit = {str(k): float(v) for k, v in d["S_fit"].items()}
        self.trees = [{k: np.asarray(t[k]) for k in ("f", "t", "l", "r", "v")} for t in d["trees"]]

    @classmethod
    def load(cls, path: str) -> "GBDT":
        with open(path, encoding="utf-8") as fh:
            return cls(json.load(fh))

    def predict(self, X):
        import numpy as np
        X = np.asarray(X, dtype=np.float64)
        out = np.full(X.shape[0], self.init, dtype=np.float64)
        rows = np.arange(X.shape[0])
        for t in self.trees:
            node = np.zeros(X.shape[0], dtype=np.int64)
            while True:
                f = t["f"][node]
                inner = f >= 0
                if not inner.any():
                    break
                ri = rows[inner]
                ni = node[inner]
                go_left = X[ri, f[inner]] <= t["t"][ni]
                node[ri] = np.where(go_left, t["l"][ni], t["r"][ni])
            out += self.lr * t["v"][node]
        return out
