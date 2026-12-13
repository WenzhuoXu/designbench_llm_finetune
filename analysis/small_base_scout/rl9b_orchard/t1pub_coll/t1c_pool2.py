"""T1pub collection (coordinator 12-13 09:2x): the prefix pool of the step-4 model's seed-1/2 episodes on the 9 T1pub
train circuits (drc j3543). lab27/r5/r5_pool.py (round 5's pool builder: dopt_rl/pool.py da6a4803 build part, unscored
logs kept) with one change: s_P = s_P_t1pub(record) = |better - ordinary| from witnesses_private on every circuit, in
place of dopt_rl/reward.py objective_scale (|design-0 objective|: undefined on Alfio_RAFFC, an infeasible design on all
13 circuits); no family unit. None while the file lacks either witness (the collection reads no s_P; the score takes it
from the problem file then in force). Every call is still re-solved (verify, resolve=True).
t1c_pool2.py (coordinator 12-13 10:3x): an episode is cut only where a re-solved result differs from the stored one
(feasibility flag, failure, objective, a constraint value at rel. 1e-9, or outcome / design key); a prompt-only difference
(the displayed transient diagnostic line) does not cut, as states are restored from the stored results.
  PYTHONPATH=<t1pub/repo> $DOPT_PY t1c_pool.py --problems train.jsonl --runs ROOT --tokenizer 9B_DIR --out OUT --workers W
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Optional


FAMILIES = ("T1", "T2", "T3", "T4")
CALL_BIN = 10           # bins of 10 counted calls: c0 (0-9) .. c3 (30-39)
UCB_C = 1.0             # Paprika's exploration coefficient; arm values are fractions in [0, 1]
RETIRE_UPDATES = 10
# mix1 (12-04): per family and update, 16 fixed + 16 learner starts; see DoptPrefixDataset._mix_init
FIX_SLOTS = 16
LRN_SLOTS = 16
FIX_PER_STRATUM = 2      # reserved fixed starts per target stratum (about 16 rows; the metric keeps strata with >= 4)
LRN_PER_STRATUM = 64     # learner entries kept per stratum (2,048 over 32 strata)
LRN_PER_CELL = 4         # ... and per (stratum, problem)
LRN_MAX_AGE = 24         # updates; one progress window
FOREVER = 10 ** 9


def stratum_of(family_id: str, phase: str, calls: int) -> str:
    return f"{family_id}|{phase}|c{min(calls // CALL_BIN, 3)}"


# ═════════════════════════════ build (trace, CPU) ═════════════════════════════

def _strip(records: List[dict]) -> List[dict]:
    """Compact log: drop context messages (Episode.from_log never reads them; replay rebuilds the
    prompt from state and compares hashes, dopt/replay.py verify)."""
    out = []
    for r in records:
        if r.get("type") == "decision" and r.get("context"):
            r = dict(r)
            r["context"] = {k: v for k, v in r["context"].items() if k != "messages"}
        out.append(r)
    return out


_W: dict = {}            # per-process state of the build workers


def _load_problems(paths: List[str]) -> Dict[str, dict]:
    problems: Dict[str, dict] = {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    p = json.loads(line)
                    problems[p["problem_id"]] = p
    return problems


def _init_worker(problem_paths: List[str], tok_path: str, out_dir: str, k_calls: int, max_model_len: int,
                 answer_cap: int, think_budget: int, k_recent: int):
    from transformers import AutoTokenizer
    from dopt.context import CLOSE_TEXT
    problems = _load_problems(problem_paths)
    train = {pid for pid, p in problems.items() if p.get("split") == "train"}
    units = {}
    tok = AutoTokenizer.from_pretrained(tok_path)
    _W.update(problems=problems, train=train, tok=tok, out_dir=out_dir, k=k_calls, max_len=max_model_len,
              cap=answer_cap, think_budget=think_budget, k_recent=k_recent,
              n_close=len(tok.encode(CLOSE_TEXT, add_special_tokens=False)),
              s_P={pid: s_P_t1pub(problems[pid]) for pid in train},
              units=units)


def s_P_t1pub(p: dict) -> Optional[float]:
    """T1pub improve-cell unit (coordinator 12-13 09:2x): |better - ordinary| from the record's witnesses_private,
    the score's own unit (q = 0.5 at ordinary, 1 at better); None while either witness is missing."""
    w = p.get("witnesses_private") or {}
    o = (w.get("ordinary") or {}).get("objective")
    b = (w.get("better") or {}).get("objective")
    return abs(float(b) - float(o)) if (o is not None and b is not None) else None


def _add_prefixes(records: List[dict], source: str, t_from: int, t_to: int) -> List[dict]:
    """Entries for the prefixes upto = t_from..t_to (decisions 0..upto-1 replayed from the log)."""
    from dopt.context import fit_messages, render_ids
    from dopt.episode import Episode
    from dopt.families import family_of, make_env
    h = records[0]
    p = h["problem"]
    fam = family_of(p["family"])
    tok = _W["tok"]
    count = lambda m: len(render_ids(tok, m))
    rel = os.path.join("episodes", f"{h['episode_id']}.jsonl")
    with open(os.path.join(_W["out_dir"], rel), "w", encoding="utf-8", newline="\n") as f:
        for r in _strip([r for r in records if r["type"] != "footer"]):
            f.write(json.dumps(r) + "\n")
    out = []
    for t in range(t_from, t_to + 1):
        ep, mism = Episode.from_log(records, make_env(p["family"]), upto=t, resolve=False)
        if mism or ep.done or ep.remaining < _W["k"]:
            continue
        # the agent loop's rule (agent_loop.fits = dopt/llm.py LLMActor.reply), with k fitted against
        # think budget + answer cap + close ids (format v2 #4)
        msgs, k_used, n = fit_messages(ep, count, _W["max_len"], ep.think_budget, _W["cap"] + _W["n_close"])
        if n is None or n + ep.think_budget + _W["n_close"] + _W["cap"] > _W["max_len"]:
            continue
        phase = "improve" if ep.incumbent() is not None else "repair"
        pid = hashlib.sha256(f"{h['episode_id']}|{t}".encode()).hexdigest()[:16]
        out.append({"prefix_id": pid, "source": source, "family": p["family"], "family_id": fam,
                    "problem_id": p["problem_id"], "group_id": p.get("group_id"), "log": rel,
                    "upto": t, "calls": ep.calls, "remaining": ep.remaining, "phase": phase,
                    "stratum": stratum_of(fam, phase, ep.calls), "s_P": _W["s_P"][p["problem_id"]],
                    "k_used": k_used, "prompt_len": n})
    return out


def _initial(pid: str) -> List[dict]:
    """(1) The initial state of a train problem, with no episode needed."""
    from dopt.episode import Episode
    from dopt.families import make_env
    p = _W["problems"][pid]
    ep = Episode(p, make_env(p["family"]), method="pool_initial", think_budget=_W["think_budget"],
                 context_cfg={"k_recent": _W["k_recent"]}, episode_id=f"{pid}__pool_initial")
    return _add_prefixes(ep.log_records()[:-1], "initial", 0, 0)


PROMPT_ONLY = "stored request differs from the prompt rebuilt from the state"


def _episodes_of_file(path: str) -> dict:
    """(2) Teacher / base episodes of one file: replay-verified (re-solving every call), cut at the
    first mismatch, the rule of dopt/rows.py episode_rows. Prefixes start at upto = 1: upto = 0 is
    the initial state, already in the pool once per problem."""
    from dopt.context import DEFAULT_CFG                      # k_recent 3
    from dopt.families import make_env
    from dopt.replay import read_log, verify
    stats: Dict[str, int] = defaultdict(int)
    out: List[dict] = []
    for recs in read_log(path):
        h = recs[0]
        p = h["problem"]
        if p["problem_id"] not in _W["train"] or p.get("split") != "train":
            stats["not_train"] += 1
            continue
        unfinished = recs[-1].get("type") != "footer"
        # v3 (12-03): DOPT_POOL_ALLOW_UNFINISHED=1 admits a still-running episode's snapshot (header + its
        # complete decision lines): every decision it holds is a real state of the start policy. Failed stays out.
        if (unfinished and os.environ.get("DOPT_POOL_ALLOW_UNFINISHED") != "1") or recs[-1].get("failed"):
            stats["failed_or_unfinished"] += 1
            continue
        if unfinished:
            stats["unfinished_snapshot"] += 1
        kind = (h.get("actor") or {}).get("kind")
        if kind not in ("teacher", "llm"):
            stats["no_assistant_turns"] += 1   # gate / reference episodes show no assistant turns (context.py)
            continue
        # the learner's measurement settings (Episode.from_log takes both from the header; runs can
        # override them, dopt/cli.py --think-budget / --k-recent)
        k_rec = int({**DEFAULT_CFG, **(h.get("context_cfg") or {})}["k_recent"])
        if int(h.get("think_budget_tokens") or -1) != _W["think_budget"] or k_rec != _W["k_recent"]:
            stats["other_settings"] += 1
            continue
        rep = verify(recs, make_env, _W["problems"])          # resolve=True: every call re-solved
        ep_level = [e for e in rep["errors"] if e["t"] is None and not str(e["what"]).startswith("ledger")
                    and not str(e["what"]).startswith("score") and str(e["what"]) != "finished episode without a score"
                    and not (unfinished and "footer" in str(e["what"]).lower())]
        if ep_level:
            stats["episode_level_mismatch"] += 1
            continue
        n_dec = sum(1 for r in recs if r["type"] == "decision")
        # coordinator 12-13 10:3x: cut only where a re-solved result differs (feasibility flag, failure, objective,
        # a constraint value; or the outcome / design key); a difference confined to the rebuilt prompt (the displayed
        # transient diagnostic line) does not cut: states are restored from the stored results (lab27_collect)
        ts = [e["t"] for e in rep["errors"] if e["t"] is not None and e["what"] != PROMPT_ONLY]
        stats["prompt_only_differences"] += sum(1 for e in rep["errors"] if e["what"] == PROMPT_ONLY)
        t_cut = min(ts) if ts else n_dec                       # decisions 0..t_cut-1 replay exactly
        stats["truncated" if ts else "clean"] += 1
        out += _add_prefixes(recs, "teacher" if kind == "teacher" else "base", 1, t_cut)
    return {"entries": out, "stats": dict(stats)}


def build(problem_paths: List[str], run_roots: List[str], tok_path: str, out_dir: str, k_calls: int,
          max_model_len: int, answer_cap: int, think_budget: int, k_recent: int, workers: int) -> dict:
    from dopt.cli import _episode_files                         # DIR/<method>/<pid>__s<seed>.jsonl
    from dopt.fmt import require_format_v2
    require_format_v2()
    os.makedirs(os.path.join(out_dir, "episodes"), exist_ok=True)
    init = (list(problem_paths), tok_path, out_dir, k_calls, max_model_len, answer_cap, think_budget, k_recent)
    _init_worker(*init)
    entries: List[dict] = []
    for pid in sorted(_W["train"]):
        entries += _initial(pid)
    files = [f for root in run_roots for f in _episode_files(root)]
    stats: Dict[str, int] = defaultdict(int)
    with ProcessPoolExecutor(max(1, workers), initializer=_init_worker, initargs=init) as ex:
        futs = [ex.submit(_episodes_of_file, f) for f in files]
        for fu in as_completed(futs):
            res = fu.result()
            entries += res["entries"]
            for k, v in res["stats"].items():
                stats[k] += v
    entries.sort(key=lambda e: (e["family_id"], e["problem_id"], e["source"], e["upto"], e["prefix_id"]))
    tmp = os.path.join(out_dir, "pool.jsonl.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")
    with open(os.path.join(out_dir, "family_units.json"), "w", encoding="utf-8") as f:
        json.dump(_W["units"], f, indent=1)
    by = defaultdict(int)
    for e in entries:
        by[e["stratum"]] += 1
    report = {"n_prefixes": len(entries), "n_files": len(files), "episodes": dict(stats),
              "family_units": _W["units"], "by_stratum": dict(sorted(by.items())),
              "by_source": {s: sum(1 for e in entries if e["source"] == s) for s in ("initial", "teacher", "base")},
              "prompt_len_median": (sorted(e["prompt_len"] for e in entries)[len(entries) // 2] if entries else None),
              "settings": {"k_calls": k_calls, "max_model_len": max_model_len, "answer_cap": answer_cap,
                           "think_budget": think_budget, "k_recent": k_recent},
              "problems": list(problem_paths), "runs": list(run_roots)}
    with open(os.path.join(out_dir, "pool_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    os.replace(tmp, os.path.join(out_dir, "pool.jsonl"))       # pool.jsonl last: its presence means done
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", nargs="+", required=True)
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k-calls", type=int, default=2)
    ap.add_argument("--max-model-len", type=int, default=None)
    ap.add_argument("--answer-cap", type=int, default=1024)
    ap.add_argument("--think-budget", type=int, default=8000)
    ap.add_argument("--k-recent", type=int, default=3)
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    from dopt.context import MAX_MODEL_LEN
    mml = a.max_model_len or MAX_MODEL_LEN
    rep = build(a.problems, a.runs, a.tokenizer, a.out, a.k_calls, mml, a.answer_cap, a.think_budget, a.k_recent,
                a.workers)
    rep.update({"s_P_from": "s_P_t1pub: |better - ordinary| of witnesses_private in the given problem file (None if either is missing)",
                "max_model_len": mml})
    with open(os.path.join(a.out, "pool_report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps({k: rep[k] for k in ("n_prefixes", "n_files", "episodes", "by_source")}, indent=1))


if __name__ == "__main__":
    main()
