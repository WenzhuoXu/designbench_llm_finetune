"""imp1 (path stage 5, reward revised 12-16 01:40): the training-only local search that values a feasible T1pub circuit,
the improve value built on it (reward lsv1), and its command line.

Scope: method and data only.

Value (coordinator's definition, PATH.md "Stage 5, reward revised 12-16 01:40", item 1):
  L(d) = best feasible objective (FOML + FOMS) found by ONE local search from design d:
         first improvements (dopt.episode.rank_key: feasible first by objective, else least violation, the rule of
         dopt.comparators.run_greedy and of the prover's greedy_from) over the environment's existing edit menu
         PubAnalogEnv.legal_edits WITHOUT the SET_M entries, i.e. W, L of every device and every bias current,
         capacitor and resistor times 0.8 / 1.25 (inside the Eq. 7 box); integer multipliers stay as d has them;
         at most MAX_CALLS = 20 ngspice calls, none of them counted in an episode; the search ends when the menu of
         the current design holds no improving edit (local optimum) or is exhausted, or at the call cap; d's own
         objective is included (the search never returns less than its start).
         The order in which the menu is tried is numpy's default_rng(crn_seed(crn_key)).permutation, so every search
         with the same crn_key walks the same order: the reward uses crn_key = "<problem_id>|<design key of d0>", d0 =
         the episode's first raw-feasible design, which siblings and all descendant prefixes share.
         A design that the search already solved (its start included) is not solved again.
  The search's designs stay inside this module and its cache: nothing of them enters an episode, a prompt or a log.
Cache (locked, on disk; the pattern of impl_t4d1/dopt_rl/t4val.py finished()): one file
  <cache>/<problem_id>/<sha1(problem version | design key | seed | operator version | max calls)[:24]>.json
  written once (temp name + rename); a lock file keeps two workers from running the same search, a lock whose process
  is gone or that is older than HANG_S is taken over. problem version = sha256 of the problem's static part
  (problem_id, family, spec: the fingerprint dopt's design key already carries) and the environment's solver id.
  The reward worker's cache directory is DOPT_LS_CACHE (the stage: <run>/lsearch_cache, config env_vars). A search run at
  the pool build is read from DOPT_LS_SEED (<pool>/lsearch_seed, the same relative path; never written by a run).

Improve value (items 2 and 3), used by dopt_rl.reward REWARD_FNS["lsv1"] (the hand-off of item 4 was dropped 12-16 05:40):
  d0   = the episode's first raw-feasible design (first node in tree order, supplied designs first, that is feasible
         with an objective): first_feasible(ep). A restored prefix carries its whole decision history, so every
         descendant prefix, a learner branch that began in repair included, finds the same d0.
  s    = the circuit's median positive first-feasible objective over its stored training episodes, from the frozen
         table DOPT_LS_STABLE (json {"s": {problem_id: value}}; the stage: impl/configs/s_table_imp1.json, a copy of
         imp1_prep/s_table.json); a circuit without an entry uses d0's own objective for that lineage.
  V(d) = max(0, L(d) - L(d0)) / s; V(d0) = 0 without a search.
  H(c, d) = [0.3 + 0.7 (41 - c) / 40] V(d), c = absolute counted calls used, d = the raw-feasible incumbent.

Command line (bundle python; the T1pub solver stack in DOPT_AGFEAS, a per-job deck directory in AGF_TMP):
  python -m dopt_rl.lsearch --harness HARNESS_DIR --problems PROBLEMS.jsonl --in IN.jsonl --out OUT.jsonl
                            --workers N --cache DIR [--max-calls 20]
  IN rows  {"id", "problem_id", "design": the design as an episode record stores it ({"params": {...}}),
            "crn_key": string}
  OUT rows {"id", "problem_id", "start_obj", "start_feasible", "best_obj", "best_design", "calls", "cached"} plus
           "start_solved" (the start design was solved here: one more ngspice call, not among "calls"), "stop",
           "solve_s", "wall_s", "seed", "operator". One row per IN row, written as the searches finish.
  The start design is solved here (the reward worker takes the start's result from the episode instead); a cached
  search costs no solver call at all.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from typing import Any, Dict, Optional

OPERATOR_VERSION = ("ls1 2026-12-16: first improvement (rank_key) over PubAnalogEnv.legal_edits without SET_M "
                    "(W, L, I, C, R x0.8 / x1.25), order default_rng(sha1(crn_key|0)[:8]).permutation, "
                    "no design solved twice, stop at local optimum / exhausted menu / call cap")
MAX_CALLS = 20
HANG_S = 3600.0          # a lock older than this is taken over (20 calls at the 180 s ngspice timeout)
FIXED_VERBS = ("SET_M",)  # integer multipliers are not searched
STATS = {"run": 0, "cached": 0, "waited": 0, "calls": 0, "solve_s": 0.0}
_MEMO: Dict[str, dict] = {}


def crn_seed(crn_key: str) -> int:
    """The prover's seed rule (impl_cap4v dopt_vm/prover.py crn_seed) with k = 0."""
    return int(hashlib.sha1(f"{crn_key}|0".encode()).hexdigest()[:8], 16)


def problem_version(env, problem: dict) -> str:
    from dopt.env import canonical_json
    static = {k: problem.get(k) for k in ("problem_id", "family", "spec")}
    return hashlib.sha256((canonical_json(static) + "|" + canonical_json(env.solver_id())).encode()).hexdigest()[:16]


def search(env, design: Any, start, direction: str, crn_key: str, max_calls: int = MAX_CALLS) -> dict:
    """One local search from `design` (start = its dopt.env.Result). env is loaded with the problem. No file I/O."""
    import numpy as np
    from dopt.episode import rank_key
    rng = np.random.default_rng(crn_seed(crn_key))
    rk = lambda res: rank_key(res, direction)  # noqa: E731
    cur_d, cur_r = design, start
    seen = {env.key(design)}
    calls, solve_s, path, stop = 0, 0.0, [], None
    t0 = time.time()
    while stop is None:
        menu = [e for e in env.legal_edits(cur_d, rng) if e.verb not in FIXED_VERBS]
        improved = False
        for i in rng.permutation(len(menu)):
            if calls >= max_calls:
                break
            nd, _why = env.apply(cur_d, menu[int(i)])
            if nd is None:
                continue
            k = env.key(nd)
            if k in seen:
                continue
            seen.add(k)
            res = env.solve(nd)
            calls += 1
            solve_s += float(res.solver_seconds or 0.0)
            if res.failure is None and rk(res) < rk(cur_r):
                cur_d, cur_r, improved = nd, res, True
                path.append(menu[int(i)].text())
                break
        if calls >= max_calls and not improved:
            stop = "call cap"
        elif not improved:
            stop = "local optimum"
        elif calls >= max_calls:
            stop = "call cap"
    ok = bool(cur_r.feasible and cur_r.objective is not None)
    return {"start_obj": start.objective, "start_feasible": bool(start.feasible and start.objective is not None),
            "best_obj": float(cur_r.objective) if ok else None, "best_design": cur_d, "calls": calls, "stop": stop,
            "path": path, "solve_s": round(solve_s, 2), "wall_s": round(time.time() - t0, 2)}


# ── the locked cache ───────────────────────────────────────────────────────────────────────────────────────────────

def _read(path: str) -> Optional[dict]:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _holder_gone(lock: str) -> bool:
    try:
        with open(lock) as f:
            pid = int(f.read().strip() or 0)
    except (OSError, ValueError):
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except OSError:
        return False
    return False


def cache_path(cache: str, env, problem: dict, design_key: str, crn_key: str, max_calls: int = MAX_CALLS) -> str:
    ident = "|".join([problem_version(env, problem), str(design_key), str(crn_seed(crn_key)), OPERATOR_VERSION,
                      str(int(max_calls))])
    return os.path.join(cache, str(problem["problem_id"]), hashlib.sha1(ident.encode()).hexdigest()[:24] + ".json")


def value(env, problem: dict, design: Any, start, crn_key: str, cache: Optional[str] = None,
          max_calls: int = MAX_CALLS, design_key: Optional[str] = None) -> dict:
    """L(d) with the cache: the stored search of (problem version, design key, seed, operator version), run here when
    no worker has stored it. `start` = the design's Result, or a callable returning it (called only when the search
    has to run). Returns the search record with "cached" (True when no solver call was made here)."""
    cache = cache or os.environ.get("DOPT_LS_CACHE")
    if not cache:
        raise RuntimeError("DOPT_LS_CACHE unset and no cache directory given")
    key = design_key or env.key(design)
    path = cache_path(cache, env, problem, key, crn_key, max_calls)
    if path in _MEMO:
        return dict(_MEMO[path], cached=True)
    o = _read(path)
    seed = os.environ.get("DOPT_LS_SEED")
    if o is None and seed:                                  # a search run at the pool build (read only)
        o = _read(os.path.join(seed, os.path.relpath(path, cache)))
    if o is not None:
        STATS["cached"] += 1
        _MEMO[path] = o
        return dict(o, cached=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lock = path + ".lock"
    t0 = time.time()
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            break
        except FileExistsError:
            o = _read(path)
            if o is not None:
                STATS["waited"] += 1
                _MEMO[path] = o
                return dict(o, cached=True)
            if _holder_gone(lock) or time.time() - t0 > HANG_S:   # every search of a run is on the trainer node
                try:
                    os.unlink(lock)
                except OSError:
                    pass
            time.sleep(0.5)
    try:
        o = _read(path)                                     # written between the read above and the lock
        if o is not None:
            STATS["waited"] += 1
            _MEMO[path] = o
            return dict(o, cached=True)
        solved = callable(start)
        res = start() if solved else start
        o = search(env, design, res, problem["objective"]["direction"], crn_key, max_calls)
        o.update({"problem_id": problem["problem_id"], "design_key": key, "seed": crn_seed(crn_key),
                  "crn_key": crn_key, "operator": OPERATOR_VERSION, "max_calls": int(max_calls),
                  "start_solved": bool(solved), "time": time.time()})
        tmp = path + f".tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(o, f)
        os.replace(tmp, path)
        STATS["run"] += 1
        STATS["calls"] += int(o["calls"])
        STATS["solve_s"] += float(o["solve_s"])
        _MEMO[path] = o
        return dict(o, cached=False)
    finally:
        try:
            os.unlink(lock)
        except OSError:
            pass


# ── the improve value of an episode state (reward lsv1) ─────────────────────────────────────────────────────

_STABLE: Optional[dict] = None


def s_table() -> dict:
    global _STABLE
    if _STABLE is None:
        p = os.environ.get("DOPT_LS_STABLE")
        if not p:
            raise RuntimeError("DOPT_LS_STABLE unset (the frozen s table of the stage)")
        with open(p, encoding="utf-8") as f:
            _STABLE = {str(k): float(v) for k, v in (json.load(f).get("s") or {}).items()}
    return _STABLE


def first_feasible(ep):
    """d0: the episode's first raw-feasible design (tree order = supplied designs, then by call)."""
    for n in ep.nodes:
        if n.result.feasible and n.result.objective is not None:
            return n
    return None


def w_call(c: int) -> float:
    """The weight S_40 gives a surplus first held at counted call c."""
    return 0.3 + 0.7 * (41 - int(c)) / 40.0


def V(ep, node) -> float:
    """max(0, L(d) - L(d0)) / s for the feasible tree design `node` of episode `ep`; 0 for d0 itself."""
    d0 = first_feasible(ep)
    if d0 is None or node is None:
        return 0.0
    if node.key == d0.key:
        return 0.0
    pid = ep.problem["problem_id"]
    crn = f"{pid}|{d0.key}"
    l0 = value(ep.env, ep.problem, d0.design, d0.result, crn, design_key=d0.key)["best_obj"]
    ld = value(ep.env, ep.problem, node.design, node.result, crn, design_key=node.key)["best_obj"]
    s = s_table().get(pid)
    if s is None or not s > 0.0:
        s = float(d0.result.objective)
    if l0 is None or ld is None or not s > 0.0:
        return 0.0
    return max(0.0, float(ld) - float(l0)) / float(s)


def H(ep, node, c: int) -> float:
    return w_call(c) * V(ep, node)


# ── command line ───────────────────────────────────────────────────────────────────────────────────────────────────

_W: Dict[str, Any] = {}


def _init(harness: str, problems: str, cache: str, max_calls: int):
    if harness and harness not in sys.path:
        sys.path.insert(0, harness)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    probs = {}
    with open(problems, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                p = json.loads(line)
                probs[p["problem_id"]] = p
    _W.update(problems=probs, cache=cache, max_calls=max_calls, envs={})


def _one(row: dict) -> dict:
    t0 = time.time()
    try:
        from dopt.families import make_env
        p = _W["problems"][row["problem_id"]]
        if p["family"] not in _W["envs"]:
            _W["envs"][p["family"]] = make_env(p["family"])
        env = _W["envs"][p["family"]]
        env.load(p)
        why = env.check_design(row["design"])
        if why:
            raise ValueError(f"design refused: {why}")
        o = value(env, p, row["design"], lambda: env.solve(row["design"]), str(row["crn_key"]), _W["cache"],
                  _W["max_calls"])
        return {"id": row["id"], "problem_id": row["problem_id"], "start_obj": o["start_obj"],
                "start_feasible": o["start_feasible"], "best_obj": o["best_obj"], "best_design": o["best_design"],
                "calls": o["calls"], "cached": bool(o["cached"]), "start_solved": bool(o.get("start_solved")),
                "stop": o["stop"], "solve_s": o["solve_s"], "wall_s": round(time.time() - t0, 2),
                "seed": o["seed"], "operator": OPERATOR_VERSION}
    except Exception as e:  # noqa: BLE001
        return {"id": row.get("id"), "problem_id": row.get("problem_id"), "error": f"{type(e).__name__}: {e}"[:600],
                "wall_s": round(time.time() - t0, 2)}


def main():
    ap = argparse.ArgumentParser(description="imp1 local search L(d) on T1pub designs (uncounted ngspice calls).")
    ap.add_argument("--harness", required=True, help="harness directory (holds the package dopt)")
    ap.add_argument("--problems", required=True, help="problem records (.jsonl), train or held-out")
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--max-calls", type=int, default=MAX_CALLS)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.inp, encoding="utf-8") if l.strip()]
    os.makedirs(a.cache, exist_ok=True)
    from multiprocessing import Pool
    t0, n, err = time.time(), 0, 0
    with Pool(max(1, a.workers), initializer=_init, initargs=(a.harness, a.problems, a.cache, a.max_calls)) as pool, \
            open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for o in pool.imap_unordered(_one, rows, chunksize=1):
            f.write(json.dumps(o) + "\n")
            f.flush()
            n += 1
            err += int("error" in o)
    print(f"[lsearch] {n} rows ({err} errors) in {time.time() - t0:.0f} s -> {a.out}", flush=True)
    return 1 if err else 0


if __name__ == "__main__":
    sys.exit(main())
