"""mfr1 (path stage 11, 12-21; STAGE11_GEMINI.md 3.2 item 2 and 5 "New Data"): cbr1_prep/seed_t3_archive.py unchanged in
code, run over the stored train-split actor sessions of pkb1, exr1, fcr1 AND cbr1 (mfr1_prep/run_seed.sh --runs). (cbr1's:)
cbr1 (path stage 10, 12-21; STAGE10_GEMINI.md 3.2 item 2 and 5 "New Data"): warm seed of the T3|improve 7-regime
archive from stored train-split actor sessions of pkb1, exr1 and fcr1.

Scope: method and data only.

Candidates: the state after every learner decision (actor b1_learner) of every stored T3 rollout log
($R9/{pkb1,exr1,fcr1}/rollouts_gpg/step*/*.jsonl, header split train, problem not in the held-out set) that holds a
raw-feasible incumbent, is not done and has >= 4 calls left, and whose current design has a signature
pkval.t3_sig != (0, 0, 0) against the problem's design0. Only actor decisions are read: operator designs never enter a
prefix. Per (problem, signature):
  feas  the raw-feasible current design with the lowest m_cont (pkval.t3_cont: fin_t3f's continuous end point; cached
        finishes first, fin_t3f run only on uncached designs that can still win: candidates in raw order until raw exceeds
        the best m_cont found, m_cont <= raw up to fin_t3f's criticality), value -m_cont;
  post  the raw-infeasible current design whose class differs from its parent's (no failure) with the lowest violation V,
        value -V.
Each winner's log is copied to <out>/logs (the archive entry's prefix is that log up to the decision); <out>/arch_seed.jsonl
holds one pool entry per slot (pool.py dopt_arch_seed), <out>/arch_seed_report.json the counts.
Run on Orchard (CPU, srun --overlap) with the bundle python, PYTHONPATH=<harness_rs1>:<impl_cbr1> and the T3 kit env
(DOPT_PKB1_T3_KIT, DOPT_T4D1_FIN_PYTHON, DOPT_PKB1_T3_FIN_CACHE = the merged cache the run copies).
Usage: python seed_t3_archive.py --runs R1 R2 R3 --pool pool.jsonl --heldout T3.jsonl --out DIR --workers N
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

ARCH_CALLS = 4


def _header(path):
    with open(path, encoding="utf-8") as f:
        return json.loads(f.readline())


def _scan(path):
    """Candidates of one T3 log: [{pid, sig, cls, upto, calls, raw | V, key, design}]."""
    from dopt.episode import Episode
    from dopt.families import make_env
    from dopt.replay import read_log
    from dopt_rl import pkval, t3val
    from dopt_rl.reward import design_violation
    recs = [dict(r) for r in read_log(path)[0]]
    hdr = recs[0]
    dec = [i for i, r in enumerate(recs) if r.get("type") == "decision"]
    out = []
    env = make_env(hdr["family"])
    d0 = hdr["problem"]["design0"]
    for t, i in enumerate(dec):
        if (recs[i].get("actor") or {}).get("actor_id") != "b1_learner":
            continue
        ep, mism = Episode.from_log(recs, env, upto=t + 1, resolve=False, branch=True, actor=hdr.get("actor"),
                                    method="b1")
        if mism or ep.done or ep.B - ep.calls < ARCH_CALLS or ep.incumbent() is None:
            continue
        if not pkval.feasible(ep.incumbent()):
            continue
        cur = ep.nodes[ep.current]
        sig = pkval.t3_sig(cur.design, d0)
        if sig == (0, 0, 0):
            continue
        base = {"pid": hdr["problem_id"], "sig": "".join(str(x) for x in sig), "upto": t + 1, "calls": int(ep.calls),
                "B": int(ep.B), "log": path}
        if pkval.feasible(cur):
            out.append(dict(base, cls="feas", raw=float(cur.result.objective), key=cur.key, design=cur.design))
        elif not cur.result.failure and cur.parent is not None and \
                t3val.class_key(cur.design) != t3val.class_key(ep.nodes[cur.parent].design):
            n_c = len(ep.problem.get("constraints") or [])
            out.append(dict(base, cls="post", V=float(design_violation(cur.result, n_c))))
    return out


def _scan_safe(path):
    try:
        return path, _scan(path), None
    except Exception as e:                  # noqa: BLE001
        return path, [], f"{type(e).__name__}: {e}"


def _best_feas(args):
    """The lowest-m_cont candidate of one (pid, sig) feas slot (module docstring); (winner | None, finishes run)."""
    rec, cands = args
    from dopt_rl import pkval, t3val
    best, best_m, run = None, math.inf, 0
    for c in sorted(cands, key=lambda c: c["raw"]):
        if c["raw"] > best_m * (1.0 + 1e-3):
            break
        node = SimpleNamespace(key=c["key"], design=c["design"], result=SimpleNamespace(objective=c["raw"]))
        run += int(t3val.cached(rec, node) is None)
        m = pkval.t3_cont(rec, node)
        if m is not None and m < best_m:
            best, best_m = c, m
    return (None if best is None else dict(best, m_cont=best_m)), run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    def stratum_of(family_id, phase, calls):          # = dopt_rl.pool.stratum_of (pool.py imports torch)
        return f"{family_id}|{phase}|c{min(calls // 10, 3)}"
    held = {json.loads(l)["problem_id"] for l in open(a.heldout, encoding="utf-8") if l.strip()}
    pool_t3 = {}
    for l in open(a.pool, encoding="utf-8"):
        e = json.loads(l)
        if e.get("family_id") == "T3" and e.get("phase") == "improve" and e.get("s_P"):
            pool_t3.setdefault(e["problem_id"], e)
    logs = []
    for r in a.runs:
        for p in sorted(glob.glob(os.path.join(r, "rollouts_gpg", "step*", "*.jsonl"))):
            h = _header(p)
            if h.get("family") == "T3" and h.get("split") == "train" and h["problem_id"] not in held \
                    and h["problem_id"] in pool_t3:
                logs.append(p)
    print(f"T3 train logs: {len(logs)}", flush=True)
    cands, errs = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for p, cs, err in ex.map(_scan_safe, logs, chunksize=16):
            cands.extend(cs)
            if err:
                errs.append((p, err))
    print(f"candidates: {len(cands)}; scan errors {len(errs)} {errs[:2]}", flush=True)
    recs = {}
    for p in logs:
        h = _header(p)
        recs.setdefault(h["problem_id"], h["problem"])
    feas, post = defaultdict(list), {}
    for c in cands:
        if c["cls"] == "feas":
            feas[(c["pid"], c["sig"])].append(c)
        else:
            k = (c["pid"], c["sig"])
            if k not in post or c["V"] < post[k]["V"]:
                post[k] = c
    jobs = [(recs[pid], cs) for (pid, _s), cs in sorted(feas.items())]
    wins, n_run = [], 0
    with ProcessPoolExecutor(a.workers) as ex:
        for w, r in ex.map(_best_feas, jobs):
            n_run += r
            if w is not None:
                wins.append(w)
    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)
    rows = []
    for c in wins + [post[k] for k in sorted(post)]:
        rel = os.path.relpath(c["log"], os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(c["log"])))))
        dst = os.path.join(a.out, "logs", rel.replace(os.sep, "__"))
        if not os.path.exists(dst):
            shutil.copyfile(c["log"], dst + ".tmp")
            os.replace(dst + ".tmp", dst)
        e0 = pool_t3[c["pid"]]
        key = f"{c['cls']}|{c['pid']}|{c['sig']}"
        val = -float(c["m_cont"]) if c["cls"] == "feas" else -float(c["V"])
        rows.append({"prefix_id": hashlib.sha256(f"{dst}|{c['upto']}|arch|{key}".encode()).hexdigest()[:16],
                     "source": "learner", "family": e0["family"], "family_id": "T3", "problem_id": c["pid"],
                     "group_id": e0.get("group_id"), "log": dst, "upto": int(c["upto"]), "calls": int(c["calls"]),
                     "remaining": int(c["B"]) - int(c["calls"]), "phase": "improve",
                     "stratum": stratum_of("T3", "improve", int(c["calls"])), "s_P": float(e0["s_P"]),
                     "k_used": None, "prompt_len": None, "cls": c["cls"], "arch": key, "arch_val": val,
                     "seed_from": c["log"]})
    with open(os.path.join(a.out, "arch_seed.jsonl.tmp"), "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(os.path.join(a.out, "arch_seed.jsonl.tmp"), os.path.join(a.out, "arch_seed.jsonl"))
    rep = {"logs": len(logs), "candidates": len(cands), "scan_errors": len(errs),
           "feas_slots": len(wins), "post_slots": len(post), "fin_t3f_runs": n_run,
           "problems": len({r["problem_id"] for r in rows}),
           "by_sig": {s: sum(1 for r in rows if r["arch"].endswith("|" + s)) for s in
                      ("100", "010", "001", "110", "101", "011", "111")}}
    json.dump(rep, open(os.path.join(a.out, "arch_seed_report.json"), "w"), indent=1)
    print(json.dumps(rep), flush=True)


if __name__ == "__main__":
    sys.exit(main())
