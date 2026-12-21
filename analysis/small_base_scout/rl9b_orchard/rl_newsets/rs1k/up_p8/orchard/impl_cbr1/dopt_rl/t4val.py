"""t4d1: class key, per-class cached hw valuation and the lineage-restricted j = 0 return of one session.

Scope: method and data only.

Specification: analysis/b27_eval_20261207/PLAN_t4disc_20261214.md (amendments A1, A2, A6, A9, A10) and section 4 of
gemini_discrete_20261214_r2.md (4.1 class value, 4.4 return). Runs inside dopt_rl/harness_worker.py (op "end" of a T4
session that opened with a feasible incumbent), on the trainer node's CPU cores, while the GPUs generate.

Class         every coordinate fin_t4 mode hw holds fixed: sheet material of every region (or '-'), rotation of every
              part, position of every part and pad. The key is the stdeval scorer's own (t4d1_score.disc / cls_of,
              loaded from the finisher kit file, never copied), so training and the held-out scorer use one class.
Finish        fin_t4d1.finish(rec, design) of the stdeval session's kit (fin_t4 hw on the harness's own ThermalEnvR2,
              accepted iterates kept, the lowest-cost format-feasible write-out returned, residual logged: plan A9 /
              A10). It runs in a child process of the harness worker (dopt_rl/fin_worker.py), because the kit points
              dopt.families.load_env and fin_t4.Model4 at its own model in the process that calls it. One finish per (problem, design
              key): the result file <cache>/<problem_id>/<design key>.json is written once (temp name + rename) and
              read by every sibling, later update and prefix of the same episode; a lock file keeps two workers from
              finishing one design at the same time.
Finished      only raw-feasible designs of the episode tree are finished: the first raw-feasible design of each class
              (the supplied design #0 when it is feasible, r2 4.1; every other one is the model's own). No infeasible
              design, no finisher output and no witness is ever finished.
Class value   F_class(phi) = min(F_hw(d_first(phi)), min raw cost over the tree's feasible designs of phi) (r2 4.1).
              A finish that returns no design (refused, error, hang) leaves the raw cost of d_first, as the scorer does.
Best value    f*_start = min of F_class over the classes the start tree holds a feasible design in; after decision t:
              a feasible design in a class new to the tree -> one finish, f*_t = min(f*_{t-1}, F_class); in a class
              already held -> no finish, f*_t = min(f*_{t-1}, raw cost); anything else leaves f* (r2 4.4).
Gain          g_t = w(c_t) [U(f*_t) - U(f*_{t-1})] >= 0, U(f) = -ln(max(0, f) + o_board), w(c) = .3 + .7 (41 - c) / 40
              with c the episode's call index of the design (dopt/score.py's weight of call c in S_40).
  o_board     plan A2: the smallest positive cost step the design format can write on the board = one conductivity
              digit (fin_t4.Q_K = 0.01 W/mK) on one region (the grid's regions have one area) = Q_K x region area in
              cm2 x FILL_PRICE / (K_CU - k_board): the fill-cost line of t4_thermal.ThermalEnv.added_cost.
  residual    plan A9: a gain whose cost difference f*_{t-1} - f*_t is below the logged residual (fin_t4d1
              out["residual"]["total"]) of the finish of the design's class counts 0; f* still moves. A finish with no
              logged residual applies no threshold (counted in resid_missing).
Return        plan A1 / A6: R0 = sum of g_t over the session's designs that descend from the node the session's first
              reply created (that node included). A first reply that created no node (refused, malformed, unfinished,
              a free revisit) has R0 = 0. Only this value is trained on (the session's j = 0 row).
End class     the draw class of the end state, for the learner store (plan A4, r2 4.2): 'sheets' / 'bare' when the
              current design is raw-feasible (the problem's design #0 with / without sheets), 'post' when it is not
              feasible, did not diverge, and its class (sheet materials, rotations, positions) differs from its
              parent's (coordinator's amendment of 12-14 to A4: class level, as the rest of the stage); None otherwise
              (an infeasible design made by a continuous edit inside its parent's class, or a divergence).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import select
import subprocess
import sys
import time
from typing import Dict, List, Optional

HANG_S = 600.0     # one finish: the hang limit of the installed T4 finisher (b1_9b_cap5fv.yaml finisher_cfg T4 [1000, 600.0])
_SC = None         # the scorer module of the kit (class key)
_CHILD = None      # the finisher child process of this harness worker
STATS = {"run": 0, "cached": 0, "waited": 0, "failed": 0, "cpu_s": 0.0, "solves": 0}


def call_weight(c: int) -> float:
    return 0.3 + 0.7 * (41 - int(c)) / 40.0


def _scorer():
    """t4d1_score.py of the finisher kit (stdlib imports only at module level): disc, cls_of."""
    global _SC
    if _SC is None:
        kit = os.environ.get("DOPT_T4D1_KIT")
        if not kit:
            raise RuntimeError("DOPT_T4D1_KIT unset (directory of fin_t4d1.py / t4d1_score.py)")
        spec = importlib.util.spec_from_file_location("t4d1_score_kit", os.path.join(kit, "t4d1_score.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _SC = mod
    return _SC


def class_key(design: dict) -> str:
    sc = _scorer()
    return sc.cls_of(sc.disc(design))


def config_of(design: dict):
    """Sheet materials and rotations (fin_t4.config_key's content): the 'configuration' of r2 4.2."""
    x = _scorer().disc(design)
    return (sorted(x["mats"].items()), sorted(x["rots"].items()))


def sheets_of(design: dict) -> int:
    return sum(1 for v in (design.get("spreader") or {}).values() if v)


def feasible(node) -> bool:
    return bool(node.result.feasible) and node.result.objective is not None


def board_offset(env) -> float:
    """Plan A2: cost of one conductivity digit on one region of this board, USD."""
    from dopt.families.t4_thermal import env as T4
    cm2 = (env.Lx / env.nc) * (env.Ly / env.nr) / 100.0
    return 0.01 * cm2 * T4.FILL_PRICE / (T4.K_CU - float(env.sp["k_board"]))


# ── the finisher child and the result files ─────────────────────────────────────────────────────────────

def _child():
    global _CHILD
    if _CHILD is None or _CHILD.poll() is not None:
        py = os.environ.get("DOPT_T4D1_FIN_PYTHON") or sys.executable
        env = dict(os.environ)
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env["PYTHONPATH"] = os.pathsep.join([p for p in (env.get("PYTHONPATH", ""), here) if p])
        _CHILD = subprocess.Popen([py, "-m", "dopt_rl.fin_worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=None, env=env, cwd=here)
    return _CHILD


def _run_finish(rec: dict, design: dict) -> dict:
    p = _child()
    try:
        p.stdin.write((json.dumps({"rec": rec, "design": design}) + "\n").encode("utf-8"))
        p.stdin.flush()
        ready, _, _ = select.select([p.stdout], [], [], HANG_S)
        if not ready:
            raise TimeoutError(f"no answer in {HANG_S:.0f} s")
        line = p.stdout.readline()
        if not line:
            raise RuntimeError("finisher child exited")
        return json.loads(line)
    except Exception as e:                                  # noqa: BLE001  the child is replaced at the next finish
        try:
            p.kill()
        except Exception:                                   # noqa: BLE001
            pass
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def _path(pid: str, key: str) -> str:
    root = os.environ.get("DOPT_T4D1_FIN_CACHE")
    if not root:
        raise RuntimeError("DOPT_T4D1_FIN_CACHE unset")
    return os.path.join(root, pid, hashlib.sha1(str(key).encode()).hexdigest()[:24] + ".json")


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
        return False                                        # being written, or already removed
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except OSError:
        return False
    return False


def finished(rec: dict, node) -> dict:
    """The stored finish of one raw-feasible tree design: {objective | None, residual, solves, ...}."""
    path = _path(rec["problem_id"], node.key)
    o = _read(path)
    if o is not None:
        STATS["cached"] += 1
        return o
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
                return o
            # every finisher of a run is on the trainer node: a lock whose process is gone (a worker that was stopped
            # mid-finish), or one older than the hang limit, is taken over
            if _holder_gone(lock) or time.time() - t0 > HANG_S:
                try:
                    os.unlink(lock)
                except OSError:
                    pass
            time.sleep(0.5)
    try:
        o = _read(path)                                     # written between the read above and the lock
        if o is not None:
            STATS["waited"] += 1
            return o
        m = _run_finish(rec, node.design)
        if not m.get("ok"):                                 # the child died or hung: nothing is stored, the design is
            STATS["failed"] += 1                            # finished again the next time it is asked for
            return {"objective": None, "error": str(m.get("error"))[-600:]}
        o = dict(m.get("res") or {})
        o.update({"problem_id": rec["problem_id"], "key": node.key, "raw": float(node.result.objective),
                  "time": time.time()})
        tmp = path + f".tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(o, f)
        os.replace(tmp, path)
        STATS["run"] += 1
        STATS["failed"] += int(o.get("objective") is None)
        STATS["cpu_s"] += float(o.get("cpu_s") or 0.0)
        STATS["solves"] += int(o.get("solves") or 0)
        return o
    finally:
        try:
            os.unlink(lock)
        except OSError:
            pass


# ── one session ────────────────────────────────────────────────────────────────────────────────────

def end_class(ep) -> Optional[str]:
    """Draw class of the episode's current state (module docstring, 'End class')."""
    if ep.incumbent() is None:
        return None
    cur = ep.nodes[ep.current]
    if feasible(cur):
        return "sheets" if sheets_of(ep.problem["design0"]) > 0 else "bare"
    if cur.result.failure or cur.parent is None:
        return None
    return "post" if class_key(cur.design) != class_key(ep.nodes[cur.parent].design) else None


def session_value(ep, n0: int, root: Optional[int]) -> dict:
    """R0 and its parts for a session whose start tree is ep.nodes[:n0]; root = id of the node the session's first
    reply created, or None (module docstring)."""
    before = dict(STATS)
    rec = ep.problem
    off = board_offset(ep.env)
    U = lambda f: -math.log(max(0.0, float(f)) + off)
    first: Dict[str, int] = {}          # class -> node id of its first raw-feasible design
    fin: Dict[str, dict] = {}           # class -> stored finish of that design
    val: Dict[str, float] = {}          # class -> F_class so far
    miss = 0

    def enter(n) -> float:
        nonlocal miss
        k = class_key(n.design)
        raw = float(n.result.objective)
        if k not in first:
            first[k] = n.id
            fin[k] = finished(rec, n)
            fh = fin[k].get("objective")
            miss += int(fh is None)
            val[k] = raw if fh is None else min(float(fh), raw)
        else:
            val[k] = min(val[k], raw)
        return val[k]

    for n in ep.nodes[:n0]:
        if feasible(n):
            enter(n)
    if not val:
        return {"error": "no feasible design in the start tree"}
    f = min(val.values())
    f_start, n_start = f, len(first)
    sess = ep.nodes[n0:]
    lineage = set()
    parts: List[dict] = []
    R0, resid_cut, resid_missing = 0.0, 0, 0
    for n in sess:
        if root is not None and (n.id == root or n.parent in lineage):
            lineage.add(n.id)
        g = 0.0
        if feasible(n):
            k = class_key(n.design)
            new = k not in first
            f2 = min(f, enter(n))
            if f2 < f:
                res = fin[k].get("residual")
                if res is None:
                    resid_missing += 1
                if res is not None and (f - f2) < float(res):
                    resid_cut += 1
                else:
                    g = call_weight(n.call) * (U(f2) - U(f))
            parts.append({"node": n.id, "call": int(n.call), "new_class": bool(new), "f": f2, "g": g,
                          "lineage": n.id in lineage})
            f = f2
        if n.id in lineage:
            R0 += g
    d = {k: STATS[k] - before[k] for k in STATS}
    return {"R0": float(R0), "f_start": float(f_start), "f_end": float(f), "offset": float(off),
            "classes_start": int(n_start), "classes_end": int(len(first)), "lineage_nodes": int(len(lineage)),
            "resid_cut": int(resid_cut), "resid_missing": int(resid_missing), "fin_missing": int(miss),
            "parts": parts, "fin": d}
