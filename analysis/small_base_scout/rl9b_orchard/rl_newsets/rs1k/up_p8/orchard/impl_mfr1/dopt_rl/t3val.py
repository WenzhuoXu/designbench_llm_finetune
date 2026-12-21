"""pkb1: T3 basin operator (fin_t3f radii-only) with the t4val disk-cache protocol.

Scope: method and data only.

Specification: analysis/training_path_20261215/STAGE6_GEMINI.md section 2.2 A (T3 row) and the build plan item 2 there.
Key           (installed set, material of every installed member, joint offsets): the coordinates fin_t3f mode 'radii'
              holds fixed. Two designs of one key share one basin.
Finish        fin_t3f.finish(rec, design, "radii") of the stdeval T3 finisher (FINISHER_T3_20261212.md), run in a child
              process of the harness worker (dopt_rl/fin_worker.py with DOPT_FIN_FAM=T3: the kit's fin_t3 puts its own
              harness first on sys.path, so it never runs in the harness worker or in the T4 finisher child). The kit's
              fin_bundle/harness is the stage's harness_rs1 (pkb1_prep/kit_t3).
              The finished value is the format-written feasible mass (out["end_format"], written in the design format,
              re-solved, feasible) or None when the finisher refused or wrote no feasible design.
Class value   F = min(finished mass of the key's first raw-feasible design, raw mass of every feasible design of the key).
Cache         <DOPT_PKB1_T3_FIN_CACHE>/<problem_id>/<sha1(design key)[:24]>.json, written once (temp name + rename),
              a lock file per design (t4val.finished's protocol).
"""
from __future__ import annotations

import hashlib
import json
import os
import select
import subprocess
import sys
import time
from typing import Optional

from dopt_rl import t4val

HANG_S = 600.0
_CHILD = None
STATS = {"run": 0, "cached": 0, "waited": 0, "failed": 0, "cpu_s": 0.0}


def class_key(design: dict) -> str:
    inst = [int(v) for v in design.get("installed") or []]
    mats = [m if i else "-" for m, i in zip(design.get("mat") or [], inst)]
    return hashlib.sha1(json.dumps([inst, mats, design.get("offset")], sort_keys=True).encode()).hexdigest()[:16]


def _child():
    global _CHILD
    if _CHILD is None or _CHILD.poll() is not None:
        py = os.environ.get("DOPT_T4D1_FIN_PYTHON") or sys.executable
        env = dict(os.environ, DOPT_FIN_FAM="T3")
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env["PYTHONPATH"] = here                          # the kit puts its own harness first (fin_t3.py line 11)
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
    root = os.environ.get("DOPT_PKB1_T3_FIN_CACHE")
    if not root:
        raise RuntimeError("DOPT_PKB1_T3_FIN_CACHE unset")
    return os.path.join(root, pid, hashlib.sha1(str(key).encode()).hexdigest()[:24] + ".json")


def finished(rec: dict, node) -> dict:
    """The stored radii-only finish of one raw-feasible tree design: {objective | None, stop, ...}."""
    path = _path(rec["problem_id"], node.key)
    o = t4val._read(path)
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
            o = t4val._read(path)
            if o is not None:
                STATS["waited"] += 1
                return o
            if t4val._holder_gone(lock) or time.time() - t0 > HANG_S:
                try:
                    os.unlink(lock)
                except OSError:
                    pass
            time.sleep(0.5)
    try:
        o = t4val._read(path)
        if o is not None:
            STATS["waited"] += 1
            return o
        m = _run_finish(rec, node.design)
        if not m.get("ok"):
            STATS["failed"] += 1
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
        return o
    finally:
        try:
            os.unlink(lock)
        except OSError:
            pass


def cached(rec: dict, node) -> Optional[dict]:
    return t4val._read(_path(rec["problem_id"], node.key))
