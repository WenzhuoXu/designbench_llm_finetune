"""gpk1d (coordinator 12-23, after gpk1c2 update 1): the sgo1 window value's operator runs leave the rollout.

Scope: method and data only. No value definition changes: R, D are dopt_rl.sgo_value.window_value of the same window, read
from the same caches (T1pub op1p cache DOPT_T1P_CACHE, T4 finish cache DOPT_T4D1_FIN_CACHE) with the same operators.

What changes is where the runs happen and who waits for them:
  op end (harness_worker.py, DOPT_GPK_SGO_DEFER=1) lists the runs window_value will read that no cache holds, starts each
  in its own process (one per design across the node: an O_EXCL marker <cache file>.spawned; the run itself takes one of
  lsearch's node-wide DOPT_LS_SLOTS slots) and returns at once with their cache paths ("sgo_pending"); the session is held
  in the worker. The agent loop's deferred finish (txr1e, after the session's rows went back) waits for the files without
  holding the worker, then op sgo_value computes window_value, which now reads every run from the cache.
  T1pub basin (start incumbent d_0, end incumbent d_end): window_value reads O(d_0) and, when the raw incumbent improved on
  d_0, O(d_end); g = O(d_end) - O(d_0) with raw gain, else g = O(d_0) - O(d_0) = 0. Without a raw gain no run is started:
  R = D = 0 exactly as window_value gives (O_start is then not computed: "o_start": "not run, no raw gain").
  T4 basin: the fin_t4d1 finish of the first raw-feasible design of every class of the window tree (beam_collect._t4_value's
  loop; the start tree's classes, used by the displacement and by the start value, are among them).
  Crossing windows read no run.
A run that fails (.fail marker) or is not done in DOPT_LS_WAIT_S is run by window_value in the worker as before.
gpk1f (12-23): the runs started here run at nice DOPT_GPK_BG_NICE (10), below the live sessions' simulator calls (update 2:
T1pub calls 17-18 s before the op1p runs started, 23-30 s while they ran).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from typing import Dict, List, Optional

HANG_S = 3600.0
BG_NICE = int(os.environ.get("DOPT_GPK_BG_NICE", "10"))   # gpk1f: op1p / T4 finish runs below the live simulator calls


def _mark(out: str) -> bool:
    """True for the first caller per design (it starts the run); a marker older than HANG_S without a result is taken over."""
    m = out + ".spawned"
    for _ in range(2):
        try:
            fd = os.open(m, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                if (time.time() - os.path.getmtime(m) > HANG_S and not os.path.exists(out)
                        and not os.path.exists(out + ".fail")):
                    os.unlink(m)
                    continue
            except OSError:
                pass
            return False
    return False


def _t1_nodes(ep, S) -> Optional[list]:
    """T1pub basin: the designs window_value reads O of; None when the raw incumbent did not improve on d_0 (g = 0)."""
    from dopt_rl.sgo_value import BC
    ds = ep.nodes[S.inc0]
    inc = ep.incumbent()
    if inc is not None and inc.id != ds.id and BC._better_raw(ep, float(inc.result.objective), float(ds.result.objective)):
        return [ds, inc]
    return None


def _t4_nodes(ep) -> list:
    """T4 basin: the first raw-feasible design of every class of the window tree (beam_collect._t4_value's loop)."""
    from dopt_rl import t4val
    from dopt_rl.sgo_value import BC
    first = {}
    for n in ep.nodes:
        if not BC._feas(n):
            continue
        k = t4val.class_key(n.design)
        if k not in first:
            first[k] = n
    return list(first.values())


def no_gain_value(ep, S) -> dict:
    """window_value of a T1pub basin window whose raw incumbent did not improve on d_0: g = 0, R = D = 0 (gpk1g: plus
    G_U = D_U = 0 through sgo_value.u_fields, which still requires the circuit's scale)."""
    from dopt_rl.sgo_value import u_fields
    return u_fields(ep, {"family": "T1pub", "mode": "basin", "value": None, "calls": int(ep.calls), "R": 0.0, "D": 0.0,
                         "O_start": None, "raw_gain": False, "o_start": "not run, no raw gain"})


def start(ep, S, spawned: Dict[str, object]) -> Optional[List[str]]:
    """Start the runs the window's value reads that no cache holds. Returns their cache paths ([] if none is missing),
    or None for a T1pub basin window without a raw gain (value: no_gain_value)."""
    if S.inc0 is None:
        return []                                           # crossing window
    fam = str(S.fam)
    log = os.environ.get("DOPT_LS_SPAWN_LOG")
    out: List[str] = []
    if fam == "T1pub":
        from dopt_rl import t1tree
        nodes = _t1_nodes(ep, S)
        if nodes is None:
            return None
        for nd in nodes:
            rq = t1tree.request(ep, nd)                     # None: the cache holds O(nd)
            if rq is None:
                continue
            if _mark(rq["out"]):
                spawned[rq["out"]] = _lower(t1tree.spawn(rq, log))
            out.append(rq["out"])
        return out
    if fam == "T4":
        from dopt_rl import t4val
        pid = ep.problem["problem_id"]
        for nd in _t4_nodes(ep):
            path = t4val._path(pid, nd.key)
            if os.path.exists(path):
                continue
            if _mark(path):
                spawned[path] = _spawn_t4(path, ep.problem, nd, log)
            out.append(path)
        return out
    return []


def _spawn_t4(path: str, problem: dict, node, log_path: Optional[str]):
    d = os.path.join(os.path.dirname(os.path.dirname(path)), "..", "t4f_spawn")
    d = os.path.normpath(os.environ.get("DOPT_T4F_SPAWN_DIR") or d)
    os.makedirs(d, exist_ok=True)
    f = os.path.join(d, os.path.basename(path))
    req = {"out": path, "problem": problem, "key": node.key, "design": node.design,
           "raw": float(node.result.objective)}
    tmp = f + f".tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fo:
        json.dump(req, fo)
    os.replace(tmp, f)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    log = open(log_path or os.devnull, "ab")
    try:
        return subprocess.Popen(["nice", "-n", str(BG_NICE), sys.executable, "-m", "dopt_rl.sgo_defer", "--t4", f],
                                cwd=root, env=dict(os.environ),
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    finally:
        log.close()


def _lower(p):
    """gpk1f: the value run (and the solver processes it starts later, which inherit it) at nice BG_NICE, below the live
    sessions' simulator calls in the harness workers (nice 0)."""
    try:
        os.setpriority(os.PRIO_PROCESS, p.pid, BG_NICE)
    except (OSError, AttributeError):
        pass
    return p


class _Res:
    def __init__(self, objective):
        self.objective = objective


class _Node:
    def __init__(self, key, design, raw):
        self.key, self.design, self.result = key, design, _Res(raw)


def t4_one(req_path: str) -> int:
    """One T4 finish in its own process, in one node slot: t4val.finished (its cache, lock and child as in the worker)."""
    from dopt_rl import lsearch, t4val
    req = json.load(open(req_path, encoding="utf-8"))
    out = req["out"]
    if os.path.exists(out):
        return 0
    slot = lsearch._take_slot()
    try:
        o = t4val.finished(req["problem"], _Node(req["key"], req["design"], req["raw"]))
        if not os.path.exists(out):                          # the finisher failed and stored nothing
            with open(out + ".fail", "w", encoding="utf-8") as f:
                f.write(str(o.get("error"))[-2000:])
        return 0
    except Exception:                                       # noqa: BLE001
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out + ".fail", "w", encoding="utf-8") as f:
            f.write(traceback.format_exc()[-4000:])
        return 1
    finally:
        slot.close()
        try:
            if t4val._CHILD is not None:
                t4val._CHILD.kill()
        except Exception:                                   # noqa: BLE001
            pass


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--t4":
        sys.exit(t4_one(sys.argv[2]))
    sys.exit(2)
