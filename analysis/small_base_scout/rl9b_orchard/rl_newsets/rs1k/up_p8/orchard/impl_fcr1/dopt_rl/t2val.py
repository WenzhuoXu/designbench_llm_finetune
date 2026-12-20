"""exr1 (path stage 8, 12-19): fin_t2cd, the T2pub basin operator of stage 8, in its own process.

Scope: method and data only.

Specification: analysis/training_path_20261215/STAGE8_GEMINI.md 2.3 B (T2pub row) with the coordinator's amendment 3
(12-19 05:45: deterministic, the same order for d0 and every leaf, cap 40 calls).
exr1b (coordinator 12-19 07:55): no 40-call cap. The run ends at the first full sweep without acceptance; the safety
bound B_BOUND = 700 calls (env DOPT_T2CD_BOUND) is the largest call count the trace T2pub finisher (finn) recorded on
cs3's 30 final designs (fin_new/t2pub_out/score_T2pub.json, finishes with final true: max 700). A run that reaches the
bound is stored with local_opt false and is not valued: F_of raises, so the leaf's return is an error and its group is
handled by the existing unvalued rule. Own cache directory (DOPT_T2CD_CACHE, the stage's t2cd_cache_b) and its own
OPERATOR_VERSION, so no capped value is read.

The 7 coordinates are PubAirfoilEnv's CST weights u0, u1, u2, u3, l1, l2, l3 (env.py NAMES; l0 = -u0), in that order.
Each is moved only by the environment's own menu entries (PubAirfoilEnv.legal_edits, same step sizes):
  u0          SET_LE_RADIUS(r x 1.25) then SET_LE_RADIUS(r x 0.8), r = u0^2 / 2 of the current design (a larger
              leading-edge radius is the '+' step of u0)
  u1..u3      MOVE_CP(upper, i, +0.004) then MOVE_CP(upper, i, -0.004)
  l1..l3      MOVE_CP(lower, i, +0.004) then MOVE_CP(lower, i, -0.004)
The menu's other entries (SCALE_THICKNESS, SET_CAMBER) move several weights at once and are not coordinate steps.
Cyclic coordinate descent: for each coordinate in order, the '+' step is solved; it is accepted when the result is
feasible with a strictly lower CD than the current design; otherwise the '-' step is solved and accepted by the same
rule; then the next coordinate (accepted or not). A full sweep over the 7 coordinates with no acceptance ends the run
(coordinate-wise local optimum on the menu's steps); exr1b: no call cap, only the safety bound above. A
step the environment refuses (outside the published bounds) costs no call; a design already solved in the run is not
solved again. F(d) = the CD of the run's final design (never above d's own).

Cache: <DOPT_T2CD_CACHE>/<pid>/<sha1(problem version | design key | OPERATOR_VERSION)[:24]>.json, written once (temp name
+ rename) under a lock (dopt_rl/t1tree.py's pattern). Runs as `python -m dopt_rl.t2val --one REQ.json` in one of the
node-wide DOPT_LS_SLOTS slots of dopt_rl/lsearch.py, or in-process through value() when no file holds the result.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from typing import Dict, Optional

from dopt_rl import lsearch

B_CALLS = int(os.environ.get("DOPT_T2CD_BOUND", "700"))     # exr1b: safety bound, not a budget (module docstring)
OPERATOR_VERSION = ("fin_t2cd exr1b 2026-12-19: cyclic coordinate descent over u0 (SET_LE_RADIUS x1.25 / x0.8), u1-u3, "
                    "l1-l3 (MOVE_CP +0.004 / -0.004), + then -, first feasible strict CD reduction, sweeps until one "
                    "without acceptance; safety bound %d calls (not valued); no design solved twice" % B_CALLS)
STEP_CP = 0.004
LE_F = (1.25, 0.8)
STATS = {"run": 0, "cached": 0, "calls": 0}
_MEMO: Dict[str, dict] = {}


def _edits(d: dict, j: int):
    """The two steps (+, -) of coordinate j on design d, as dopt.env.Edit."""
    from dopt.env import Edit
    if j == 0:
        r = float(d["upper"][0]) ** 2 / 2.0
        return [Edit("SET_LE_RADIUS", (round(r * f, 6),)) for f in LE_F]
    side, i = ("upper", j) if j <= 3 else ("lower", j - 3)
    return [Edit("MOVE_CP", (side, i, dy)) for dy in (STEP_CP, -STEP_CP)]


def cd_pass(env, design, start) -> dict:
    """fin_t2cd from `design` (start = its dopt.env.Result); env is loaded with the problem."""
    t0 = time.time()
    cur_d, cur_r = design, start
    seen = {env.key(design)}
    calls, solve_s, path, sweeps, conv = 0, 0.0, [], 0, False
    ok0 = bool(start.feasible and start.objective is not None)
    while calls < B_CALLS:
        sweeps += 1
        acc_sweep = 0
        for j in range(7):
            if calls >= B_CALLS:
                break
            for e in _edits(cur_d, j):
                if calls >= B_CALLS:
                    break
                nd, _why = env.apply(cur_d, e)
                if nd is None:
                    continue
                k = env.key(nd)
                if k in seen:
                    continue
                seen.add(k)
                res = env.solve(nd)
                calls += 1
                solve_s += float(res.solver_seconds or 0.0)
                good = (res.failure is None and res.feasible and res.objective is not None
                        and (not (cur_r.feasible and cur_r.objective is not None)
                             or float(res.objective) < float(cur_r.objective)))
                if good:
                    cur_d, cur_r = nd, res
                    path.append(e.text())
                    acc_sweep += 1
                    break
        if acc_sweep == 0:
            conv = True
            break
    ok = bool(cur_r.feasible and cur_r.objective is not None)
    return {"start_obj": start.objective, "start_feasible": ok0, "best_obj": float(cur_r.objective) if ok else None,
            "best_design": cur_d, "calls": calls, "sweeps": sweeps, "path": path, "solve_s": round(solve_s, 2),
            "wall_s": round(time.time() - t0, 2), "local_opt": conv, "bound": B_CALLS}


def cache_path(cache: str, env, problem: dict, design_key: str) -> str:
    ident = "|".join([lsearch.problem_version(env, problem), str(design_key), OPERATOR_VERSION])
    return os.path.join(cache, str(problem["problem_id"]), hashlib.sha1(ident.encode()).hexdigest()[:24] + ".json")


def _cache() -> str:
    c = os.environ.get("DOPT_T2CD_CACHE")
    if not c:
        raise RuntimeError("DOPT_T2CD_CACHE unset (the stage's fin_t2cd cache)")
    return c


def lookup(env, problem: dict, design_key: str) -> Optional[str]:
    path = cache_path(_cache(), env, problem, design_key)
    return None if (path in _MEMO or os.path.exists(path)) else path


def value(env, problem: dict, design, start, design_key: Optional[str] = None) -> dict:
    """fin_t2cd(design) with the cache; runs it here when no file holds it (t1tree.value's lock pattern)."""
    key = design_key or env.key(design)
    path = cache_path(_cache(), env, problem, key)
    if path in _MEMO:
        return dict(_MEMO[path], cached=True)
    o = lsearch._read(path)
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
            o = lsearch._read(path)
            if o is not None:
                _MEMO[path] = o
                return dict(o, cached=True)
            if lsearch._holder_gone(lock) or time.time() - t0 > lsearch.HANG_S:
                try:
                    os.unlink(lock)
                except OSError:
                    pass
            time.sleep(0.5)
    try:
        o = lsearch._read(path)
        if o is not None:
            _MEMO[path] = o
            return dict(o, cached=True)
        res = start() if callable(start) else start
        o = cd_pass(env, design, res)
        o.update({"problem_id": problem["problem_id"], "design_key": key, "operator": OPERATOR_VERSION,
                  "time": time.time()})
        tmp = path + f".tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(o, f)
        os.replace(tmp, path)
        STATS["run"] += 1
        STATS["calls"] += int(o["calls"])
        _MEMO[path] = o
        return dict(o, cached=False)
    finally:
        try:
            os.unlink(lock)
        except OSError:
            pass


def F_of(ep, node) -> float:
    """F(d) = min(raw CD, fin_t2cd's CD) for a raw-feasible node (T2pub minimises)."""
    o = value(ep.env, ep.problem, node.design, node.result, design_key=node.key)
    if not o.get("local_opt"):             # exr1b: reached the safety bound: not valued
        raise RuntimeError(f"fin_t2cd {ep.problem['problem_id']}: reached the safety bound ({o.get('calls')} calls)")
    raw = float(node.result.objective)
    b = o.get("best_obj")
    return raw if b is None else min(raw, float(b))


def request(ep, node) -> Optional[dict]:
    path = lookup(ep.env, ep.problem, node.key)
    if path is None:
        return None
    return {"out": path, "problem": ep.problem, "family": ep.problem["family"], "design": node.design,
            "design_key": node.key, "start": node.result.to_json()}


def spawn(req: dict, log_path: Optional[str] = None):
    """One fin_t2cd run in its own process (python -m dopt_rl.t2val --one REQ). Returns the Popen."""
    import subprocess
    d = os.environ.get("DOPT_T2CD_SPAWN_DIR") or os.path.join(os.path.dirname(os.path.abspath(_cache())), "t2cd_spawn")
    os.makedirs(d, exist_ok=True)
    f = os.path.join(d, os.path.basename(req["out"]))
    tmp = f + f".tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fo:
        json.dump(req, fo)
    os.replace(tmp, f)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
    log = open(log_path or os.devnull, "ab")
    try:
        return subprocess.Popen([sys.executable, "-m", "dopt_rl.t2val", "--one", f], cwd=root, env=dict(os.environ),
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    finally:
        log.close()


def one(req_path: str) -> int:
    req = json.load(open(req_path, encoding="utf-8"))
    out = req["out"]
    if os.path.exists(out):
        return 0
    slot = lsearch._take_slot()
    try:
        if os.path.exists(out):
            return 0
        from dopt.env import Result
        from dopt.families import make_env
        env = make_env(req["family"])
        env.load(req["problem"])
        value(env, req["problem"], req["design"], Result.from_json(req["start"]), design_key=str(req["design_key"]))
        return 0
    except Exception:                                       # noqa: BLE001
        import traceback
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out + ".fail", "w", encoding="utf-8") as f:
            f.write(traceback.format_exc()[-4000:])
        return 1
    finally:
        slot.close()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--one":
        sys.exit(one(sys.argv[2]))
    sys.exit("usage: python -m dopt_rl.t2val --one REQ.json")
