"""Comparators (spec_v1 §6). Every one acts through Episode, so each probe is a
counted call with a node in the same tree, and all start from the same reading
and shared prior evaluations (#0 plus the supplied priors).

Gates (native edits, parent-ID branching):
  uniform     random walk of uniformly drawn legal edits from the current
              design (moves to every successfully evaluated child; no reading
              used). The floor.
  greedy      first-improvement hill climbing from the leader: legal edits in
              random order, each probe charged, move on the first child that
              ranks better (feasible first by objective, else less violation).
  phi_select  per turn K uniformly sampled legal edits of the current design
              are all evaluated (each charged) and the argmax-Phi child becomes
              current (the dataxp ladder's depth-1 rule, with a sampled batch
              so it moves more than once inside B). Phi = -obj/obj_ref
              - alpha sum hinge_tau(-margin)/v_ref - M tanh(V_hard/tau), the
              dataxp potential_v2 form (alpha 5, tau 0.05, M 5, offset on the
              hard violation, v_ref = #0's violation).
  evo         (mu+lambda) evolutionary search over native edits: binary
              tournament parents, children = 1-3 random legal edits (a bundle
              when >1, one call), plus-selection by the same ranking.
References, not gates (full vector, VectorSpace of the env):
  cmaes       pycma, x0 = leader, sigma0 0.18 on the unit cube, default
              popsize 4+3 ln d (AgenticBBO 2610.12183 App. B.3 settings),
              Deb-style scalar fitness (feasible in (0,1), infeasible >= 1).
  nsga2       pymoo NSGA-II, one objective plus the constraints by constraint
              domination, pop 8, initial population = supplied designs + LHS.
  turbo       SCBO (constrained TuRBO-1, Eriksson & Poloczek 2021) as in the
              BoTorch tutorial: one GP per objective and constraint, Thompson
              sampling over 1000 candidates, batch 1, initial data = supplied
              designs; success = better feasible objective, or less violation
              while none is feasible.
Each comparator records its parameters and tuning provenance in the actor
metadata; the footer records wall and solver time.
"""

from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Optional

import numpy as np

from .env import Bundle, Edit, Result
from .episode import Episode, Node, rank_key

# ───────────────────────────── shared ─────────────────────────────────

def _rk(ep: Episode, n: Node):
    return rank_key(n.result, ep.direction)


def _child(rec: dict, ep: Episode) -> Optional[Node]:
    o = rec["outcome"]
    if o.get("node") is None:
        return None
    return ep.nodes[o["node"]]


def _ok(n: Optional[Node]) -> bool:
    return n is not None and n.result.failure is None


def _edits(ep: Episode, design, rng) -> List[Edit]:
    return ep.env.legal_edits(design, rng)


def _version(pkg: str) -> str:
    try:
        from importlib.metadata import version
        return version(pkg)
    except Exception:
        return "unknown"


# ───────────────────────────── gates ──────────────────────────────────

MENU = "env.legal_edits(design): the family's fixed-step single native edits"


def run_uniform(ep: Episode, rng: np.random.Generator) -> Episode:
    actor = {"kind": "uniform", "params": {"menu": MENU, "bundles": "none", "start": "leader"},
             "provenance": "no tuning"}
    cur = ep.leader().id
    while not ep.done:
        ed = _edits(ep, ep.nodes[cur].design, rng)
        e = ed[int(rng.integers(len(ed)))]
        n = _child(ep.step_action(cur, e, actor=actor), ep)
        if _ok(n):
            cur = n.id
    return ep


def run_greedy(ep: Episode, rng: np.random.Generator) -> Episode:
    actor = {"kind": "greedy", "params": {"acceptance": "first improvement", "menu": MENU, "bundles": "none",
                                          "start": "leader"}, "provenance": "no tuning"}
    cur = ep.leader()
    while not ep.done:
        ed = _edits(ep, cur.design, rng)
        improved = False
        for i in rng.permutation(len(ed)):
            if ep.done:
                break
            n = _child(ep.step_action(cur.id, ed[int(i)], actor=actor), ep)
            if _ok(n) and _rk(ep, n) < _rk(ep, cur):
                cur, improved = n, True
                break
        if not improved and not ep.done:
            ep.stop("greedy: no improving edit (local optimum)", actor=actor)
    return ep


def _hinge(x: float, tau: float) -> float:
    z = x / tau
    return tau * (z if z > 20 else math.log1p(math.exp(z)))


def make_phi(ep: Episode, alpha=5.0, tau=0.05, M=5.0) -> Callable[[Result], float]:
    r0 = ep.nodes[0].result
    obj_ref = abs(r0.objective) if r0.objective else 1.0
    v_ref = max(sum(_hinge(-c.margin, tau) for c in r0.constraints), 1e-3)
    sgn = 1.0 if ep.direction == "min" else -1.0

    def phi(res: Result) -> float:
        if res.failure or res.objective is None:
            return -1e6
        v = sum(min(_hinge(-c.margin, tau), 100.0) for c in res.constraints) / v_ref
        hard = sum(max(0.0, -c.margin) for c in res.constraints)
        return -sgn * res.objective / obj_ref - alpha * v - (M * math.tanh(hard / tau) if hard > 0 else 0.0)
    return phi


def run_phi_select(ep: Episode, rng: np.random.Generator, K: int = 6) -> Episode:
    actor = {"kind": "phi_select", "params": {"K": K, "alpha": 5.0, "tau": 0.05, "M": 5.0, "menu": MENU,
                                              "bundles": "none", "start": "leader",
                                              "move": "to the best of K sampled children only if its phi beats the current design"},
             "provenance": "dataxp potential_v2 constants; K fixed a priori, not tuned on these runs"}
    phi = make_phi(ep)
    cur = ep.leader().id
    while not ep.done:
        ed = _edits(ep, ep.nodes[cur].design, rng)
        pick = rng.choice(len(ed), size=min(K, len(ed)), replace=False)
        kids = []
        for i in pick:
            if ep.done:
                break
            n = _child(ep.step_action(cur, ed[int(i)], actor=actor), ep)
            if _ok(n):
                kids.append(n)
        if kids:
            best = max(kids, key=lambda n: (phi(n.result), -n.id))
            if phi(best.result) > phi(ep.nodes[cur].result):       # elitist: move only on improvement
                cur = best.id
    return ep


def run_evo(ep: Episode, rng: np.random.Generator, mu: int = 4, lam: int = 8) -> Episode:
    actor = {"kind": "evo", "params": {"mu": mu, "lambda": lam, "edits_per_child": "1 + Bern(0.3) + Bern(0.1)",
                                       "selection": "plus, feasibility-first rank", "parents": "binary tournament",
                                       "menu": MENU, "bundles": "1-3 menu edits per child, applied atomically"},
             "provenance": "standard (mu+lambda) settings fixed a priori, not tuned on these runs"}
    pop = sorted(ep.nodes, key=lambda n: (_rk(ep, n), n.id))[:mu]
    while not ep.done:
        kids = []
        for _ in range(lam):
            if ep.done:
                break
            a, b = rng.choice(len(pop), size=2, replace=len(pop) < 2)
            par = pop[a] if _rk(ep, pop[a]) <= _rk(ep, pop[b]) else pop[b]
            n_ed = 1 + int(rng.random() < 0.3) + int(rng.random() < 0.1)
            d, edits = par.design, []
            for _k in range(n_ed):
                ed = _edits(ep, d, rng)
                e = ed[int(rng.integers(len(ed)))]
                nd, _why = ep.env.apply(d, e)
                if nd is None:
                    continue
                d, edits = nd, edits + [e]
            if not edits:
                continue
            act = edits[0] if len(edits) == 1 else Bundle(tuple(edits))
            n = _child(ep.step_action(par.id, act, actor=actor), ep)
            if _ok(n):
                kids.append(n)
        seen, merged = set(), []
        for n in sorted(pop + kids, key=lambda n: (_rk(ep, n), n.id)):
            if n.id not in seen:
                merged.append(n)
                seen.add(n.id)
        pop = merged[:mu]
    return ep


# ───────────────────────── full-vector references ─────────────────────

class _Vec:
    """Unit-cube view of env.vector_space for the reference optimizers."""

    def __init__(self, ep: Episode):
        self.ep = ep
        self.template = ep.nodes[0].design
        self.vs = ep.env.vector_space(self.template)
        self.lo = np.array(self.vs.lo, float)
        self.hi = np.array(self.vs.hi, float)
        self.log = np.array(self.vs.log, bool)
        llo, lhi = self.lo.copy(), self.hi.copy()
        llo[self.log], lhi[self.log] = np.log(self.lo[self.log]), np.log(self.hi[self.log])
        self.llo, self.lhi = llo, lhi
        r0 = ep.nodes[0].result
        self.obj_ref = abs(r0.objective) if r0.objective else 1.0
        self.sgn = 1.0 if ep.direction == "min" else -1.0
        self.m = len(r0.constraints)

    def to_u(self, design) -> np.ndarray:
        x = np.array(self.ep.env.to_vector(design), float)
        x[self.log] = np.log(x[self.log])
        return np.clip((x - self.llo) / (self.lhi - self.llo), 0.0, 1.0)

    def from_u(self, u) -> list:
        x = self.llo + np.clip(np.asarray(u, float), 0.0, 1.0) * (self.lhi - self.llo)
        x[self.log] = np.exp(x[self.log])
        return x.tolist()

    def evaluate(self, u, actor, label) -> Optional[Result]:
        """One charged call (free if the decoded design is already in the tree)."""
        if self.ep.done:
            return None
        x = self.from_u(u)
        design = self.ep.env.from_vector(x, self.template)
        rec = self.ep.step_design(design, label=label, vector=[float(v) for v in u], actor=actor)
        n = _child(rec, self.ep)
        return n.result if n is not None else None

    def scalar(self, res: Optional[Result]) -> float:
        """Deb-style: every feasible point in (0, 1) (a monotone squash of the
        normalised objective), every infeasible one at 1 + violation, a
        failure at 1e3."""
        if res is None or res.failure or res.objective is None:
            return 1e3
        if res.feasible:
            return 0.5 + math.atan(self.sgn * res.objective / self.obj_ref) / math.pi
        return 1.0 + res.total_violation()

    def supplied(self):
        return [n for n in self.ep.nodes if n.source == "supplied"]


def run_cmaes(ep: Episode, rng: np.random.Generator) -> Episode:
    import cma
    V = _Vec(ep)
    d = V.vs.dim
    pop = 4 + int(3 * math.log(d))
    actor = {"kind": "cmaes", "params": {"sigma0": 0.18, "popsize": pop, "x0": "leader of supplied designs",
                                         "bounds": "[0,1]^d (log for radii)", "fitness": "Deb scalar"},
             "provenance": "AgenticBBO 2610.12183 App. B.3 CMA-ES settings; pycma " + cma.__version__}
    x0 = V.to_u(ep.leader().design)
    es = cma.CMAEvolutionStrategy(x0.tolist(), 0.18, {"bounds": [0, 1], "popsize": pop,
                                                     "seed": int(rng.integers(1, 2 ** 31 - 1)), "verbose": -9})
    while not ep.done:
        X = es.ask()
        F = []
        for x in X:
            res = V.evaluate(x, actor, "cmaes")
            F.append(V.scalar(res))
            if ep.done:
                break
        if len(F) < len(X):
            break
        es.tell(X, F)
    return ep


def run_nsga2(ep: Episode, rng: np.random.Generator, pop_size: int = 8) -> Episode:
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.evaluator import Evaluator
    from pymoo.core.population import Population
    from pymoo.core.problem import Problem
    import pymoo
    V = _Vec(ep)
    d = V.vs.dim
    actor = {"kind": "nsga2", "params": {"pop_size": pop_size, "n_obj": 1, "constraints": V.m,
                                         "init": "supplied designs + LHS", "operators": "pymoo defaults (SBX, PM)"},
             "provenance": "pymoo " + _version("pymoo") + " defaults; pop size set to fit B, not tuned"}
    class _P(Problem):
        def _evaluate(self, X, out, *args, **kwargs):
            F, G = [], []
            for x in X:
                res = V.evaluate(x, actor, "nsga2")      # None once the budget is spent
                if res is None or res.failure or res.objective is None:
                    F.append([1e3]); G.append([1e3] * V.m)
                else:
                    F.append([V.sgn * res.objective / V.obj_ref]); G.append([-c.margin for c in res.constraints])
            out["F"], out["G"] = np.array(F), np.array(G)

    prob = _P(n_var=d, n_obj=1, n_ieq_constr=V.m, xl=0.0, xu=1.0)
    sup = [V.to_u(n.design) for n in V.supplied()][:pop_size]
    extra = pop_size - len(sup)
    lhs = (np.argsort(rng.random((extra, d)), axis=0) + rng.random((extra, d))) / max(extra, 1)
    X0 = np.vstack([np.array(sup)] + ([lhs] if extra > 0 else []))
    algo = NSGA2(pop_size=pop_size, sampling=Population.new("X", X0), eliminate_duplicates=True)
    algo.setup(prob, seed=int(rng.integers(1, 2 ** 31 - 1)), verbose=False)
    while not ep.done:
        pop = algo.ask()
        Evaluator().eval(prob, pop)
        algo.tell(infills=pop)
    return ep


def run_turbo(ep: Episode, rng: np.random.Generator, n_cand: int = 1000) -> Episode:
    import torch
    import botorch
    from botorch.fit import fit_gpytorch_mll
    from botorch.generation.sampling import ConstrainedMaxPosteriorSampling
    from botorch.models import SingleTaskGP
    from botorch.models.model_list_gp_regression import ModelListGP
    from botorch.models.transforms.outcome import Standardize
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from torch.quasirandom import SobolEngine

    torch.manual_seed(int(rng.integers(1, 2 ** 31 - 1)))
    dtype = torch.double
    V = _Vec(ep)
    d = V.vs.dim
    st = {"length": 0.8, "min": 0.5 ** 7, "max": 1.6, "succ": 0, "fail": 0,
          "succ_tol": 10, "fail_tol": math.ceil(max(4.0, float(d)))}
    actor = {"kind": "turbo", "params": {"variant": "SCBO (constrained TuRBO-1)", "batch": 1,
                                         "n_candidates": n_cand, "trust_region": dict(st),
                                         "init": "supplied designs"},
             "provenance": "BoTorch SCBO tutorial defaults except n_candidates (tutorial min(5000, "
                           "max(2000, 200 d)); 1000 here so exact Thompson samples stay affordable on "
                           "one CPU core); botorch " + botorch.__version__}
    X, Y, C = [], [], []           # Y: maximise; C: <= 0 feasible

    def add(u, res):
        X.append(list(u))
        if res is None or res.failure or res.objective is None:
            Y.append(-1e3); C.append([1e3] * V.m)
        else:
            Y.append(-V.sgn * res.objective / V.obj_ref); C.append([-c.margin for c in res.constraints])

    for n in V.supplied():
        add(V.to_u(n.design), n.result)

    def best_idx():
        Ct = np.array(C)
        feas = np.all(Ct <= 0, axis=1)
        if feas.any():
            idx = np.where(feas)[0]
            return int(idx[np.argmax(np.array(Y)[idx])])
        return int(np.argmin(np.clip(Ct, 0, None).sum(1)))

    def quality(i):
        """SCBO ordering: feasible by objective; infeasible by total violation."""
        c = np.array(C[i])
        if np.all(c <= 0):
            return (1, Y[i])
        return (0, -float(np.clip(c, 0, None).sum()))

    def fit(x, y):
        y = np.clip(y, -1e3, 1e3)
        m = SingleTaskGP(x, torch.tensor(y, dtype=dtype).unsqueeze(-1), outcome_transform=Standardize(m=1))
        try:
            fit_gpytorch_mll(ExactMarginalLogLikelihood(m.likelihood, m))
        except Exception:
            pass
        return m

    while not ep.done:
        Xt = torch.tensor(np.array(X), dtype=dtype)
        Yt, Ct = np.array(Y), np.array(C)
        prev = best_idx()
        prev_key = quality(prev)
        mo = fit(Xt, Yt)
        cms = [fit(Xt, Ct[:, i]) for i in range(V.m)]
        x_c = Xt[prev]
        tr_lb = torch.clamp(x_c - st["length"] / 2, 0.0, 1.0)
        tr_ub = torch.clamp(x_c + st["length"] / 2, 0.0, 1.0)
        sob = SobolEngine(d, scramble=True, seed=int(rng.integers(1, 2 ** 31 - 1)))
        pert = tr_lb + (tr_ub - tr_lb) * sob.draw(n_cand).to(dtype)
        prob_p = min(20.0 / d, 1.0)
        mask = torch.rand(n_cand, d, dtype=dtype) <= prob_p
        ind = torch.where(mask.sum(1) == 0)[0]
        if len(ind):
            mask[ind, torch.randint(0, d, (len(ind),))] = True
        cand = x_c.expand(n_cand, d).clone()
        cand[mask] = pert[mask]
        sampler = ConstrainedMaxPosteriorSampling(model=mo, constraint_model=ModelListGP(*cms), replacement=False)
        with torch.no_grad():
            x_next = sampler(cand, num_samples=1)[0]
        u = x_next.numpy()
        res = V.evaluate(u, actor, "turbo")
        add(u, res)
        nb = best_idx()
        if nb != prev and quality(nb) > prev_key:
            st["succ"] += 1; st["fail"] = 0
        else:
            st["fail"] += 1; st["succ"] = 0
        if st["succ"] >= st["succ_tol"]:
            st["length"] = min(2 * st["length"], st["max"]); st["succ"] = 0
        elif st["fail"] >= st["fail_tol"]:
            st["length"] /= 2; st["fail"] = 0
        if st["length"] < st["min"]:
            st["length"] = 0.8      # restart around the incumbent
    return ep


METHODS: Dict[str, Callable] = {
    "uniform": run_uniform, "greedy": run_greedy, "phi_select": run_phi_select, "evo": run_evo,
    "cmaes": run_cmaes, "nsga2": run_nsga2, "turbo": run_turbo,
}
GATES = ("uniform", "greedy", "phi_select", "evo")
REFERENCES = ("cmaes", "nsga2", "turbo")
