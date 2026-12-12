"""Finisher unit for cap-free finishers (coordinator build order 12-12, item 3; attack_t3t4_discrete_stage_r2_20261212.md
amendment 14). Bundle python (harness + scipy + quadprog), CPU only, PYTHONPATH = harness : impl_t3t4fc.

Contract (every family's finisher, T3 now, T4 when stdeval delivers it):

    finish(problem, design) -> dict with at least
        "complete"    bool   True: the finisher ran to its own stop rule from this feasible start
        "design"      dict   the finished design (complete True), else None
        "value"       float  its objective as the family's solver reports it (complete True), else None
        "resolution"  float  the finish's own first-order resolution in objective units (half the first-order objective
                             change of one last-digit move per coordinate at the finished point), None where undefined
        "stop"        str    the finisher's stop code
    extra keys are carried as they are. No call cap, time cap or step cap exists in this unit or is passed to a finisher;
    the private witnesses are never read.

    T3: dopt_vm/fin_t3_unit.py (fin_t3f.finish, mode "all", from analysis/stdeval_eval_20261210/fin_t3/, byte-identical copy
        in dopt_vm/fin_t3_src/). T4: a module delivered by stdeval behind the same contract, named in the config
        (dopt.finisher_modules {"T4": "<module>:<function>"}); FINISHERS below holds the default per family.

Units (served by dopt_vm/prover.py serve_dir; dopt_vm/prover_hook.py waits for them): one unit per distinct (problem, design
key, finisher version); key fin#<family>#<sha>, sha = design_sha(problem_id, design_key, finisher id); payload
<sdir>/work/<sha>.json {"sha", "family", "problem_id", "design_key", "design", "src_log", "finisher"} (the problem is read from
src_log's header). Every unit ends with one result line {"key", "mode": "finisher", "complete", "value", "resolution",
"design", ...}: an exception gives complete False with "error" (never an "err" line, which the hook would skip and wait for);
a worker process that ends without a result line gets a complete False line written by its own server
(prover.serve_dir, amendment 14). Which designs a session hands over and what a reply is paid is
dopt_vm/handoff_fc.py's business.

  python -m dopt_vm.finisher_unit --payload <work/<sha>.json>      one finish, result JSON on stdout (CPU, by hand)
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import time
from typing import Callable, Dict, Optional

VERSION = "t3t4fc-finisher-unit-1 (cap-free contract finish(problem, design) -> design, value, resolution, complete)"
FINISHERS: Dict[str, str] = {"T3": "dopt_vm.fin_t3_unit:finish"}


def finisher_id(family: str, modules: Optional[dict] = None) -> str:
    fam = str(family)[:2]
    m = dict(FINISHERS, **(modules or {}))
    if fam not in m:
        raise KeyError(f"no finisher for family {fam} (dopt.finisher_modules)")
    return m[fam]


def load_finisher(spec: str) -> Callable[[dict, dict], dict]:
    mod, fn = spec.split(":", 1)
    return getattr(importlib.import_module(mod), fn)


def _finisher_version(spec: str) -> str:
    mod = importlib.import_module(spec.split(":", 1)[0])
    return str(getattr(mod, "VERSION", spec))


def design_sha(problem_id: str, design_key: str, fin_version: str) -> str:
    """16-hex sha256 of problem | design key | finisher version (no budget exists to enter the key)."""
    return hashlib.sha256(f"{problem_id}|{design_key}|{fin_version}".encode()).hexdigest()[:16]


def unit_key(family: str, sha: str) -> str:
    return f"fin#{family}#{sha}"


def make_payload(family: str, problem_id: str, design_key: str, design: dict, src_log: str,
                 modules: Optional[dict] = None) -> dict:
    spec = finisher_id(family, modules)
    return {"sha": design_sha(problem_id, design_key, _finisher_version(spec)), "family": str(family)[:2],
            "problem_id": problem_id, "design_key": design_key, "design": design, "src_log": src_log, "finisher": spec}


def write_payload(work_dir: str, payload: dict) -> str:
    """<work_dir>/<sha>.json written once (tmp + rename); an existing file is kept (same key = same content)."""
    p = os.path.join(work_dir, payload["sha"] + ".json")
    if not os.path.exists(p):
        tmp = f"{p}.tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        os.replace(tmp, p)
    return p


_PROBLEMS: Dict[str, dict] = {}


def _problem(src_log: str) -> dict:
    if src_log not in _PROBLEMS:
        with open(src_log, encoding="utf-8") as f:
            _PROBLEMS[src_log] = json.loads(f.readline())["problem"]
        if len(_PROBLEMS) > 256:
            _PROBLEMS.pop(next(iter(_PROBLEMS)))
    return _PROBLEMS[src_log]


def incomplete(key: Optional[str], why: str, **extra) -> dict:
    """The defined end state of a unit that has no finisher result: complete False, nothing to pay from."""
    return {"key": key, "mode": "finisher", "complete": False, "design": None, "value": None, "resolution": None,
            "stop": why, **extra}


def run_unit(item: dict) -> dict:
    """One finisher unit: item {"key", "work_path"}. Always returns a result line (complete True or False)."""
    t0 = time.time()
    c0 = time.process_time()
    try:
        pl = json.load(open(item["work_path"], encoding="utf-8"))
        problem = _problem(pl["src_log"])
        if problem.get("problem_id") != pl["problem_id"]:
            raise RuntimeError(f"problem id {problem.get('problem_id')} of {pl['src_log']} != payload {pl['problem_id']}")
        r = dict(load_finisher(pl["finisher"])(problem, pl["design"]))
        for k in ("complete", "design", "value", "resolution", "stop"):
            r.setdefault(k, None)
        r["complete"] = bool(r["complete"])
        return {"key": item["key"], "mode": "finisher", "family": pl["family"], "sha": pl["sha"],
                "problem_id": pl["problem_id"], "design_key": pl["design_key"], "finisher": pl["finisher"], **r,
                "secs": round(time.time() - t0, 2), "unit_cpu_s": round(time.process_time() - c0, 2)}
    except Exception as e:  # noqa: BLE001  an exception is a defined end state, never a missing line
        return incomplete(item.get("key"), "error", error=f"{type(e).__name__}: {str(e)[:300]}",
                          work_path=item.get("work_path"), secs=round(time.time() - t0, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--payload", required=True)
    a = ap.parse_args()
    sha = os.path.basename(a.payload)[:-len(".json")]
    fam = json.load(open(a.payload))["family"]
    print(json.dumps(run_unit({"key": unit_key(fam, sha), "work_path": a.payload})))


if __name__ == "__main__":
    main()
