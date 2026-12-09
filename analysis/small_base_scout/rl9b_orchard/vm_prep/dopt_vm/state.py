"""State extractor of the value model V_F (PLAN_value_model_20261209.md (A) "Input"). Harness side, bundle python.

One held state of an episode (after the supplied designs and the decisions so far) becomes three kinds of tokens:
  design-variable tokens  one per coordinate of DesignEnv.vector_space(reference design): hashed name, kind
                          (cont / int / cat / bool), and the values of the reference (incumbent; the leader
                          Episode.leader() while no design is feasible), the current (latest evaluated) and the start
                          (design #0) designs, each scaled to [0, 1] by the VectorSpace bounds (log coordinates in log
                          space), clipped to [-1, 2]; plus inc - start, cur - inc, the log flag, and whether the current
                          design has the coordinate.
  constraint tokens       one per constraint of the reference result: hashed name, signed log1p margin of the reference
                          and of the current design (margins clipped at +-1e3; a missing reading counts as -1e3), and both
                          satisfied flags.
  global token            GLOBALS below; problem index (the 50 v4 training problems of the family, 0 = <UNK>) and the
                          policy source (teacher / base / cs3 / rl) are separate integer inputs.
Level L of a held state (dopt_rl/reward.py): repair (no feasible design held) L = -C_P V_min, V_min the least violation
held; improve L = U(incumbent), the cell's improve utility (T4 ln-cost, else objective / s_P signed by direction).
Per decision: r = reward.call_reward(before, after, kind, ..., phase0 = phase of the state before the reply), the
S_B call weight w(c) = .3 + .7 (41 - c) / 40 of the absolute call c the decision charged. No witness is read.
"""

from __future__ import annotations

import hashlib
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from dopt.env import Result
from dopt.episode import rank_key
from dopt_rl.reward import C_P, INVALID, HeldState, call_reward, design_violation
from dopt_rl.value import utility

from dopt_vm.spec import CON_F, GAIN_COLS, GLOBALS, GLOBALS_V3, KINDS, M_CLIP, N_HASH, OUTCOMES, SOURCES, VAR_F  # noqa: F401


_INTERN: dict = {}


def name_hash(s) -> int:
    return 1 + int(hashlib.sha1(str(s).encode()).hexdigest()[:8], 16) % N_HASH


def w_call(c: int) -> float:
    """S_B weight of absolute call c (S_B - q_0 = sum_c w(c) dq_c; harness_worker.py call_weight)."""
    return 0.3 + 0.7 * (41 - c) / 40.0


def slog(x: float) -> float:
    return math.copysign(math.log1p(abs(x)), x)


def _scale(x, lo: float, hi: float, lg: bool) -> float:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return 0.5
    if not math.isfinite(x):
        return 0.5
    if lg and lo > 0 and hi > lo and x > 0:
        v = (math.log(x) - math.log(lo)) / (math.log(hi) - math.log(lo))
    elif hi > lo:
        v = (x - lo) / (hi - lo)
    else:
        v = 0.5
    return min(max(v, -1.0), 2.0)


def _margin(m) -> float:
    try:
        m = float(m)
    except (TypeError, ValueError):
        return -M_CLIP
    if not math.isfinite(m):
        return -M_CLIP
    return min(max(m, -M_CLIP), M_CLIP)


class Tracker:
    """Held state of one episode, fed supplied nodes then decision records in order (dopt Episode rules:
    incumbent = best feasible by rank_key, the first on a tie; leader = min (rank_key, id))."""

    def __init__(self, env, problem: dict, s_P: float, cell: str, B: int):
        self.env = env
        self.direction = (problem.get("objective") or {}).get("direction", "min")
        self.cons_names = [c.get("name") for c in (problem.get("constraints") or [])]
        self.n_c = len(self.cons_names)
        self.B = int(B)
        self.s_P = float(s_P)
        self.cell = cell
        self.designs: List[dict] = []
        self.results: List[Result] = []
        self.inc: Optional[int] = None
        self.lead: Optional[int] = None
        self.Vmin = math.inf
        self.calls = 0
        self.decisions = 0
        self.L0_rep: Optional[float] = None
        self.U_first: Optional[float] = None
        self.Lrep_by_calls: Dict[int, float] = {}
        self.U_by_calls: Dict[int, float] = {}
        self.last_gain_calls = 0
        self.outcomes: List[str] = []
        self._vec: Dict[int, Tuple[object, Dict[str, float]]] = {}
        self._vrec: Dict[int, object] = {}
        self.vec_fail = 0

    # held set ---------------------------------------------------------------------------------------------------
    def _add(self, node: dict) -> None:
        res = Result.from_json(node["result"])
        i = len(self.designs)
        self.designs.append(node.get("design"))
        self.results.append(res)
        if res.feasible and res.objective is not None:
            if self.inc is None or rank_key(res, self.direction) < rank_key(self.results[self.inc], self.direction):
                self.inc = i
        if self.lead is None or (rank_key(res, self.direction), i) < (rank_key(self.results[self.lead], self.direction), self.lead):
            self.lead = i
        self.Vmin = min(self.Vmin, design_violation(res, self.n_c))

    def held(self) -> HeldState:
        if self.inc is not None:
            return HeldState(True, float(self.results[self.inc].objective))
        return HeldState(False, float(self.Vmin))

    @property
    def feasible(self) -> bool:
        return self.inc is not None

    def U(self) -> Optional[float]:
        if self.inc is None:
            return None
        return utility(float(self.results[self.inc].objective), self.direction, self.s_P, self.cell)

    def level(self) -> float:
        return self.U() if self.feasible else -C_P * self.Vmin

    def supplied(self, node: dict) -> None:
        self._add(node)

    def start_done(self) -> None:
        """After the supplied designs: levels at call 0."""
        if self.feasible:
            self.U_first = self.U()
            self.U_by_calls[0] = self.U_first
        else:
            self.L0_rep = -C_P * self.Vmin
            self.Lrep_by_calls[0] = self.L0_rep

    def decision(self, rec: dict) -> Tuple[float, int, int, str, bool]:
        """Apply one decision record; returns (r, c_abs, charged, kind, feasible after)."""
        o = rec.get("outcome") or {}
        kind = o.get("kind") or ""
        node = rec.get("node") or {}
        before = self.held()
        was_feas = self.feasible
        vmin0 = self.Vmin
        evaluated = bool(node) and node.get("result") is not None and kind not in INVALID
        if evaluated:
            self._add(node)
        after = self.held()
        c0 = self.calls
        call = o.get("call")
        if call is None and rec.get("remaining") is not None and self.B:
            call = self.B - int(rec["remaining"])
        self.calls = int(call) if call is not None else self.calls + int(o.get("charged") or 0)
        self.decisions += 1
        charged = self.calls - c0
        phase0 = "improve" if was_feas else "repair"
        r, _u = call_reward(before, after, kind, self.direction, self.s_P, phase0, self.cell)
        if was_feas:
            gained = r > 0.0
        else:
            gained = self.feasible or self.Vmin < vmin0
        if self.feasible and self.U_first is None:
            self.U_first = self.U()
        if gained:
            self.last_gain_calls = self.calls
        if self.feasible:
            self.U_by_calls[self.calls] = self.U()
        else:
            self.Lrep_by_calls[self.calls] = -C_P * self.Vmin
        if kind in INVALID:
            self.outcomes.append("invalid")
        elif gained:
            self.outcomes.append("gain")
        elif (evaluated and not (node["result"] or {}).get("feasible")) or kind == "divergence":
            self.outcomes.append("infeas")
        else:
            self.outcomes.append("nogain")
        c_abs = self.calls if charged > 0 else c0 + 1
        return float(r), int(c_abs), int(charged), kind, self.feasible

    # tokens -----------------------------------------------------------------------------------------------------
    def _vector(self, i: int):
        if i not in self._vec:
            try:
                vs = self.env.vector_space(self.designs[i])
                x = self.env.to_vector(self.designs[i])
                self._vec[i] = (vs, dict(zip(vs.names, x)))
            except Exception:  # noqa: BLE001
                self.vec_fail += 1
                self._vec[i] = (None, {})
        return self._vec[i]

    def _level_at(self, c: int) -> float:
        c = max(0, int(c))
        if self.feasible:
            ks = [k for k in self.U_by_calls if k <= c]
            return self.U_by_calls[max(ks)] if ks else self.U_first
        ks = [k for k in self.Lrep_by_calls if k <= c]
        return self.Lrep_by_calls[max(ks)] if ks else self.L0_rep

    def state(self) -> dict:
        feas = self.feasible
        ref = self.inc if feas else self.lead
        cur = len(self.designs) - 1
        vs, xr = self._vector(ref)
        _, xc = self._vector(cur)
        _, xs = self._vector(0)
        vh, vk, vf = [], [], []
        if vs is not None:
            for k, nm in enumerate(vs.names):
                lo, hi, lg = float(vs.lo[k]), float(vs.hi[k]), bool(vs.log[k])
                si = _scale(xr.get(nm), lo, hi, lg)
                has_c = nm in xc
                sc = _scale(xc[nm], lo, hi, lg) if has_c else si
                ss = _scale(xs[nm], lo, hi, lg) if nm in xs else si
                vh.append(name_hash(nm))
                vk.append(KINDS.get(vs.kinds[k], 0))
                vf.append([si, sc, ss, si - ss, sc - si, float(lg), float(has_c)])
        rr, rc = self.results[ref], self.results[cur]
        mr = {c.name: _margin(c.margin) for c in (rr.constraints or [])}
        mc = {c.name: _margin(c.margin) for c in (rc.constraints or [])}
        names = [c.name for c in (rr.constraints or [])] or list(self.cons_names)
        ch, cf = [], []
        for nm in names:
            a, b = mr.get(nm, -M_CLIP), mc.get(nm, -M_CLIP)
            ch.append(name_hash("c:" + str(nm)))
            cf.append([slog(a), slog(b), float(a >= 0.0), float(b >= 0.0)])
        L = self.level()
        if feas:
            g0 = L - float(self.U_first)
        else:
            g0 = L - float(self.L0_rep if self.L0_rep is not None else L)
        last = self.outcomes[-3:][::-1]
        g = [self.calls / self.B, (self.B - self.calls) / self.B,
             w_call(self.calls + 1) if self.calls < self.B else 0.0, float(feas), g0, slog(L),
             (self.calls - self.last_gain_calls) / self.B]
        g += [L - self._level_at(self.calls - m) for m in (1, 3, 5)]
        g += [1.0 if (len(last) >= i and last[i - 1] == oc) else 0.0 for i in (1, 2, 3) for oc in OUTCOMES]
        g += [len(names) / 10.0, (sum(1 for x in mr.values() if x >= 0.0) / len(mr)) if mr else 0.0,
              self.decisions / (3.0 * self.B)]
        oc = rc.objective
        ucur = (utility(float(oc), self.direction, self.s_P, self.cell)
                if oc is not None and math.isfinite(float(oc)) else None)
        return {"phase": "improve" if feas else "repair", "calls": self.calls, "ref": ref, "cur": cur, "L": float(L),
                "Ucur": ucur,
                "vh": np.asarray(vh, np.int32), "vk": np.asarray(vk, np.int8),
                "vf": np.asarray(vf, np.float32).reshape(-1, VAR_F),
                "ch": np.asarray(ch, np.int32), "cf": np.asarray(cf, np.float32).reshape(-1, CON_F),
                "g": np.asarray(g, np.float32)}

    # v4 archive records ----------------------------------------------------------------------------------------------
    def vrec(self, i: int):
        """Design i for the per-problem archive (v4): (names, encoded values, kinds). cont / int coordinates are scaled to
        [0, 1] by the VectorSpace bounds (log coordinates in log space, clipped to [-1, 2]), exactly as the tokens;
        cat / bool coordinates keep the raw vector value (compared by mismatch). None when the vector is unavailable."""
        if i not in self._vrec:
            vs, x = self._vector(i)
            if vs is None:
                self._vrec[i] = None
            else:
                vals = []
                for k, nm in enumerate(vs.names):
                    if vs.kinds[k] in ("cat", "bool"):
                        try:
                            v = float(x.get(nm))
                        except (TypeError, ValueError):
                            v = float("nan")
                    else:
                        v = _scale(x.get(nm), float(vs.lo[k]), float(vs.hi[k]), bool(vs.log[k]))
                    vals.append(v)
                nm, kd = tuple(vs.names), tuple(vs.kinds)
                nm, kd = _INTERN.setdefault(nm, nm), _INTERN.setdefault(kd, kd)   # one object per layout: small pickles
                self._vrec[i] = (nm, np.asarray(vals, np.float32), kd)
        return self._vrec[i]

    def design_level(self, i: int) -> Optional[float]:
        """U of design i when it is feasible with an objective (the improve level it would hold), else None."""
        res = self.results[i]
        if res.feasible and res.objective is not None and math.isfinite(float(res.objective)):
            return utility(float(res.objective), self.direction, self.s_P, self.cell)
        return None
