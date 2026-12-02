"""Command line: python -m dopt.cli <command> ...

  make-problems  --family toy_truss2d --n 24 --out problems.jsonl
  run            --problems P --methods uniform,greedy,... --seeds 3 --out DIR --workers 16
  llm            --problems P --base-url http://host:8000/v1 --model NAME --out DIR [--seeds 1]
  verify         --episodes DIR --out verify.json
  score          --episodes DIR --out summary.json [--plot s_curves.png]

Episode files: DIR/<method>/<problem_id>__s<seed>.jsonl (one episode each).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import traceback
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import numpy as np


def _load_problems(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _rng(*parts):
    return np.random.default_rng([zlib.crc32(str(p).encode()) for p in parts])


def _ep_path(out, method, pid, seed):
    d = os.path.join(out, method)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{pid}__s{seed}.jsonl")


def _run_one(args):
    problem, method, seed, out = args
    from .comparators import METHODS
    from .episode import Episode
    from .families import make_env
    from .score import episode_score
    path = _ep_path(out, method, problem["problem_id"], seed)
    if os.path.exists(path):
        return {"path": path, "skipped": True}
    t0 = time.time()
    try:
        ep = Episode(problem, make_env(problem["family"]), method=method, seed=seed,
                     episode_id=f"{problem['problem_id']}__{method}__s{seed}")
        METHODS[method](ep, _rng(problem["problem_id"], method, seed))
        recs = ep.log_records()
        sc = episode_score(recs)
        tmp = path + ".tmp"
        ep.write(tmp, score=sc)
        os.replace(tmp, path)
        return {"path": path, "S_B": sc["S_B"], "S_20": sc["S_20"], "wall_s": round(time.time() - t0, 2)}
    except Exception:
        return {"path": path, "error": traceback.format_exc()}


def cmd_make_problems(a):
    if a.family == "toy_truss2d":
        from .families.toy_truss2d_gen import make_problem
        rows = [make_problem(i, split=a.split, budget_B=a.budget, think_budget=a.think_budget)
                for i in range(a.start, a.start + a.n)]
    else:
        raise SystemExit(f"no generator here for {a.family}; families ship their own problem records")
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} problems to {a.out}")


def cmd_run(a):
    probs = _load_problems(a.problems)
    jobs = [(p, m, s, a.out) for m in a.methods.split(",") for p in probs for s in range(a.seeds)]
    print(f"{len(jobs)} episodes, {a.workers} workers", flush=True)
    n_err = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for fut in as_completed([ex.submit(_run_one, j) for j in jobs]):
            r = fut.result()
            if "error" in r:
                n_err += 1
                print("ERROR", r["path"], r["error"], flush=True)
            elif not r.get("skipped"):
                print(json.dumps(r), flush=True)
    print(f"done, {n_err} errors", flush=True)
    sys.exit(1 if n_err else 0)


def cmd_llm(a):
    from .episode import Episode
    from .families import make_env
    from .llm import LLMActor, run_llm_episode
    from .score import episode_score
    probs = _load_problems(a.problems)
    actor_kw = dict(answer_budget=a.answer_budget, temperature=a.temperature, top_p=a.top_p, top_k=a.top_k,
                    actor_id=a.actor_id, checkpoint=a.checkpoint)

    def one(p, seed):
        path = _ep_path(a.out, a.method, p["problem_id"], seed)
        if os.path.exists(path):
            return path, None
        actor = LLMActor(a.base_url, a.model, seed=seed, **actor_kw)
        ep = Episode(p, make_env(p["family"]), method=a.method, actor=actor.meta, seed=seed,
                     context_cfg={"k_recent": a.k_recent, "rationale_chars": a.rationale_chars},
                     episode_id=f"{p['problem_id']}__{a.method}__s{seed}")
        run_llm_episode(ep, actor)
        sc = episode_score(ep.log_records())
        ep.write(path + ".tmp", score=sc)
        os.replace(path + ".tmp", path)
        return path, sc["S_B"]

    with ThreadPoolExecutor(a.concurrency) as ex:
        futs = [ex.submit(one, p, s) for p in probs for s in range(a.seeds)]
        for f in as_completed(futs):
            try:
                print(f.result(), flush=True)
            except Exception:
                print("ERROR", traceback.format_exc(), flush=True)


def _episode_files(d):
    return sorted(glob.glob(os.path.join(d, "*", "*.jsonl")))


def cmd_verify(a):
    from .families import make_env
    from .replay import verify_file
    reps = []
    for path in _episode_files(a.episodes):
        for r in verify_file(path, make_env):
            r["path"] = path
            reps.append(r)
    bad = [r for r in reps if not r["ok"]]
    summary = {"n_episodes": len(reps), "n_ok": len(reps) - len(bad), "failures": bad[:20]}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: summary[k] for k in ("n_episodes", "n_ok")}))
    for r in bad[:5]:
        print("FAIL", r["path"], r["errors"][:3])
    sys.exit(1 if bad else 0)


def cmd_score(a):
    from .replay import read_log
    from .score import aggregate
    rows, meta = [], {}
    for path in _episode_files(a.episodes):
        for recs in read_log(path):
            h, foot = recs[0], recs[-1]
            rows.append({"method": h["method"], "family": h["family"], "problem_id": h["problem_id"],
                         "score": foot["score"]})
            m = meta.setdefault(h["method"], {"actor": h["actor"], "wall_s": 0.0, "solver_s": 0.0, "episodes": 0,
                                              "ledger": {}})
            m["wall_s"] += foot["wall_s"]
            m["solver_s"] += foot.get("solver_s", 0.0)
            m["episodes"] += 1
            for k, v in foot["ledger"]["by_kind"].items():
                m["ledger"][k] = m["ledger"].get(k, 0) + v
    agg = aggregate(rows)
    for m, v in agg.items():
        v["provenance"] = meta[m]
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=1)
    print(f"{'method':12s} {'S_20':>7s} {'S_B':>7s} {'feas20':>7s} {'feasB':>7s} {'eps':>5s} {'wall_s/ep':>9s}")
    for m, v in sorted(agg.items(), key=lambda kv: -kv[1]["S_B"]):
        pm = meta[m]
        print(f"{m:12s} {v['S_20']:7.3f} {v['S_B']:7.3f} {v['feasible_rate_20']:7.3f} {v['feasible_rate_B']:7.3f} "
              f"{pm['episodes']:5d} {pm['wall_s'] / pm['episodes']:9.2f}")
    if a.plot:
        _plot(agg, a.plot)


def _plot(agg, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .comparators import REFERENCES
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for m, v in sorted(agg.items()):
        ls = "--" if m in REFERENCES else "-"
        q = v["q_curve"]
        ax[0].plot(range(len(q)), q, ls, label=m)
        S = v["S_curve"]
        ax[1].plot(range(1, len(S)), S[1:], ls, label=m)
    B = len(next(iter(agg.values()))["q_curve"]) - 1
    for x in ax:
        x.axvline(20, color="0.7", lw=0.8)
        x.set_xlabel("counted calls")
        x.grid(alpha=0.3)
    ax[0].set_ylabel("mean q_j (family-balanced)")
    ax[1].set_ylabel("S(P) = 0.7 mean q_1..P + 0.3 q_P")
    ax[0].set_title("attainment q_j")
    ax[1].set_title(f"S at prefix P (P = 20 and B = {B} reported)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main(argv=None):
    p = argparse.ArgumentParser(prog="dopt")
    sp = p.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("make-problems")
    m.add_argument("--family", default="toy_truss2d")
    m.add_argument("--n", type=int, default=24)
    m.add_argument("--start", type=int, default=0)
    m.add_argument("--split", default="dev")
    m.add_argument("--budget", type=int, default=40)
    m.add_argument("--think-budget", type=int, default=8192)
    m.add_argument("--out", required=True)
    r = sp.add_parser("run")
    r.add_argument("--problems", required=True)
    r.add_argument("--methods", default="uniform,greedy,phi_select,evo,cmaes,nsga2,turbo")
    r.add_argument("--seeds", type=int, default=3)
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--out", required=True)
    l = sp.add_parser("llm")
    l.add_argument("--problems", required=True)
    l.add_argument("--base-url", required=True)
    l.add_argument("--model", required=True)
    l.add_argument("--method", default="llm_base")
    l.add_argument("--actor-id", default=None)
    l.add_argument("--checkpoint", default=None)
    l.add_argument("--seeds", type=int, default=1)
    l.add_argument("--concurrency", type=int, default=16)
    l.add_argument("--answer-budget", type=int, default=2048)
    l.add_argument("--temperature", type=float, default=0.6)
    l.add_argument("--top-p", type=float, default=0.95)
    l.add_argument("--top-k", type=int, default=20)
    l.add_argument("--k-recent", type=int, default=3)
    l.add_argument("--rationale-chars", type=int, default=400)
    l.add_argument("--out", required=True)
    v = sp.add_parser("verify")
    v.add_argument("--episodes", required=True)
    v.add_argument("--out", required=True)
    s = sp.add_parser("score")
    s.add_argument("--episodes", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--plot", default=None)
    a = p.parse_args(argv)
    {"make-problems": cmd_make_problems, "run": cmd_run, "llm": cmd_llm, "verify": cmd_verify,
     "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
