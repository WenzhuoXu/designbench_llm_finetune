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

from .context import MAX_MODEL_LEN


def _load_problems(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _rng(*parts):
    return np.random.default_rng([zlib.crc32(str(p).encode()) for p in parts])


def _ctx_cfg(a, p) -> dict:
    """cap5fv: context config of a new llm episode; the T4 hand-off sentence only with --t4-handoff-text on a T4 problem."""
    c = {"k_recent": a.k_recent}
    if getattr(a, "t4_handoff_text", False) and str(p.get("family", ""))[:2] == "T4":
        c["t4_handoff_text"] = True
    return c


def _ep_path(out, method, pid, seed):
    d = os.path.join(out, method)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{pid}__s{seed}.jsonl")


def _finished(path) -> bool:
    """An episode file exists and did not fail (failed ones are rerun)."""
    if not os.path.exists(path):
        return False
    try:
        with open(path, "rb") as f:
            f.seek(max(0, os.path.getsize(path) - 65536))
            last = f.read().decode(errors="replace").strip().splitlines()[-1]
        foot = json.loads(last)
        return foot.get("type") == "footer" and not foot.get("failed")
    except Exception:
        return False


def _save(ep, path):
    """Write the log; a failed episode is kept (marked failed, no score)."""
    from .score import episode_score
    sc = None if ep.failed else episode_score(ep.log_records())
    ep.write(path + ".tmp", score=sc)
    os.replace(path + ".tmp", path)
    return sc


def _archive(path):
    if not path:
        return None
    from .archive import Archive
    return Archive.load(path)


def _run_one(args):
    problem, method, seed, out, archive_path = args
    from .comparators import METHODS
    from .episode import Episode
    from .families import make_env
    path = _ep_path(out, method, problem["problem_id"], seed)
    if _finished(path):
        return {"path": path, "skipped": True}
    t0 = time.time()
    ep = None
    try:
        ep = Episode(problem, make_env(problem["family"]), method=method, seed=seed,
                     archive=_archive(archive_path), episode_id=f"{problem['problem_id']}__{method}__s{seed}")
        METHODS[method](ep, _rng(problem["problem_id"], method, seed))
        sc = _save(ep, path)
        return {"path": path, "S_B": sc["S_B"], "S_20": sc["S_20"], "wall_s": round(time.time() - t0, 2)}
    except Exception:
        tb = traceback.format_exc()
        if ep is not None:
            ep.fail("harness exception: " + tb[-2000:])
            _save(ep, path)
        return {"path": path, "error": tb}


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
    jobs = [(p, m, s, a.out, a.archive) for m in a.methods.split(",") for p in probs for s in range(a.seeds)]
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
    from .fmt import require_format_v2
    from .llm import LLMActor, load_tokenizer, run_llm_episode
    require_format_v2()
    probs = _load_problems(a.problems)
    archive = _archive(a.archive)
    tok = load_tokenizer(a.tokenizer)
    actor_kw = dict(answer_cap=a.answer_cap, max_model_len=a.max_model_len, temperature=a.temperature,
                    top_p=a.top_p, top_k=a.top_k, presence_penalty=a.presence_penalty,
                    actor_id=a.actor_id, checkpoint=a.checkpoint, keep_token_ids=not a.no_token_ids)

    def one(p, seed):
        from .replay import read_log
        path = _ep_path(a.out, a.method, p["problem_id"], seed)
        if _finished(path):
            return path, "skipped"
        actor = LLMActor(a.base_url, a.model, tok, seed=seed, **actor_kw)
        env = make_env(p["family"])
        # per-decision checkpoint: a restarted client resumes from the logged decisions (no solver calls;
        # the next decision's sampling seed depends only on the episode id and the decision index)
        partial = path + ".partial"
        ep = None
        if os.path.exists(partial):
            try:
                ep, mism = Episode.from_log(read_log(partial)[0], env, resolve=False, archive=archive)
                if mism:
                    ep = None
            except Exception:
                ep = None
        if ep is None:
            ep = Episode(p, env, method=a.method, actor=actor.meta, seed=seed, archive=archive,
                         context_cfg=_ctx_cfg(a, p), think_budget=a.think_budget,
                         episode_id=f"{p['problem_id']}__{a.method}__s{seed}")
        try:
            run_llm_episode(ep, actor, on_decision=lambda r: ep.write(partial))
        except Exception:
            ep.fail("harness exception: " + traceback.format_exc()[-2000:])
        sc = _save(ep, path)
        if not ep.failed and os.path.exists(partial):
            os.remove(partial)
        return path, (ep.failed or sc["S_B"])

    with ThreadPoolExecutor(a.concurrency) as ex:
        futs = [ex.submit(one, p, s) for p in probs for s in range(a.seeds)]
        for f in as_completed(futs):
            try:
                print(f.result(), flush=True)
            except Exception:
                print("ERROR", traceback.format_exc(), flush=True)


def cmd_teacher(a):
    """Teacher episodes (DeepSeek via OpenRouter) through the student's harness.
    --max-new-calls bounds an episode (endpoint check / short continuation)."""
    from .episode import Episode
    from .families import make_env
    from .fmt import require_format_v2
    from .llm import load_tokenizer
    from .teacher import TeacherActor, run_teacher_episode
    require_format_v2()
    probs = _load_problems(a.problems)
    if a.problem_ids:
        keep = set(a.problem_ids.split(","))
        probs = [p for p in probs if p["problem_id"] in keep]
    tok = load_tokenizer(a.tokenizer)
    teacher = TeacherActor(tok, key_file=a.key_file, provider=a.provider, effort=a.effort,
                           max_tokens=a.max_tokens, answer_cap=a.answer_cap, max_model_len=a.max_model_len)
    total = 0.0
    for p in probs:
        for seed in range(a.seeds):
            path = _ep_path(a.out, a.method, p["problem_id"], seed)
            if _finished(path):
                continue
            ep = Episode(p, make_env(p["family"]), method=a.method, actor=teacher.meta, seed=seed,
                         context_cfg={"k_recent": a.k_recent}, think_budget=a.think_budget,
                         episode_id=f"{p['problem_id']}__{a.method}__s{seed}")
            try:
                run_teacher_episode(ep, teacher, max_new_calls=a.max_new_calls,
                                    on_decision=lambda r: print(json.dumps({
                                        "t": r["t"], "kind": r["outcome"]["kind"], "call": r["outcome"]["call"],
                                        "accepted": r["accepted"], "eligible": r["eligible"],
                                        "draws": len(r["reply"]["draws"]),
                                        "failures": [v["failures"] for v in (r["verdicts"] or [])],
                                        "think_qwen": [d["think_qwen_tokens"] for d in r["reply"]["draws"]],
                                        "provider": [d.get("provider") for d in r["reply"]["draws"]],
                                        "cost": r["reply"].get("cost")}), flush=True))
            except Exception:
                ep.fail("harness exception: " + traceback.format_exc()[-2000:])
            cost = sum((r["reply"] or {}).get("cost") or 0.0 for r in ep.records)
            total += cost
            sc = _save(ep, path)
            print(json.dumps({"episode": ep.episode_id, "failed": ep.failed, "calls": ep.calls,
                              "ledger": ep.ledger()["by_kind"], "cost_usd": round(cost, 4),
                              "S_B": None if sc is None else sc["S_B"]}), flush=True)
            if a.max_cost and total >= a.max_cost:
                print(f"cost cap {a.max_cost} reached", flush=True)
                return
    print(json.dumps({"total_cost_usd": round(total, 4)}))


def cmd_rows(a):
    from .families import make_env
    from .llm import load_tokenizer
    from .rows import build
    problems = None
    if a.problems:
        problems = {}
        for pf in a.problems.split(","):
            for p in _load_problems(pf):
                problems.setdefault(p["problem_id"], []).append(p)
    exclude = {"groups": set(), "problems": set()}
    for pf in (a.exclude_problems_of.split(",") if a.exclude_problems_of else []):
        for p in _load_problems(pf):
            exclude["problems"].add(p["problem_id"])
            if p.get("group_id") is not None:
                exclude["groups"].add(p["group_id"])
    paths = []
    for spec in a.episodes.split(","):         # DIR or DIR:T2+T3 (family ids to take from DIR)
        d, _, fams = spec.partition(":")
        allowed = set(fams.split("+")) if fams else None
        paths += [(f, allowed) for f in _episode_files(d)]
    tok = load_tokenizer(a.tokenizer)
    res = build(paths, tok, make_env, problems, a.quota, a.cap_per_source_group, mode=a.balance, exclude=exclude)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for r in res["rows"]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(a.out + ".report.json", "w", encoding="utf-8") as f:
        json.dump({"max_model_len": res["max_model_len"], "balance": res["balance"], "supply_lengths": res["supply_lengths"],
                   "excluded": {k: len(v) for k, v in exclude.items()}, "episodes": res["episodes"]}, f, indent=1)
    print(json.dumps({"rows": len(res["rows"]), "balance": res["balance"]}))


def _episode_files(d):
    return sorted(glob.glob(os.path.join(d, "*", "*.jsonl")))


def _verify_one(path, problems):
    from .families import make_env
    from .replay import verify_file
    out = []
    try:
        for r in verify_file(path, make_env, problems):
            r["path"] = path
            out.append(r)
    except Exception:
        out.append({"path": path, "episode_id": None, "ok": False, "failed": None,
                    "errors": [{"t": None, "what": "verifier exception: " + traceback.format_exc()[-800:]}]})
    return out


def cmd_verify(a):
    from .families import make_env
    from .replay import verify_file
    problems = {p["problem_id"]: p for p in _load_problems(a.problems)} if a.problems else None
    reps = []
    files = _episode_files(a.episodes)
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            futs = {ex.submit(_verify_one, path, problems): path for path in files}
            for fut in as_completed(futs):
                reps += fut.result()
    else:
        for path in files:
            reps += _verify_one(path, problems)
    bad = [r for r in reps if not r["ok"]]
    summary = {"n_episodes": len(reps), "n_ok": len(reps) - len(bad),
               "n_failed_runs": sum(1 for r in reps if r["failed"]),
               "problems_checked": problems is not None, "failures": bad[:20]}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: summary[k] for k in ("n_episodes", "n_ok", "n_failed_runs", "problems_checked")}))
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
                         "score": None if foot.get("failed") else foot["score"],
                         "witnesses": h["problem"].get("witnesses_private"),
                         "solver_s": foot.get("solver_s"), "wall_s": foot.get("wall_s")})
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
    print(f"{'method':12s} {'S_20':>7s} {'S_B':>7s} {'feas20':>7s} {'feasB':>7s} {'eps':>5s} {'failed':>6s} {'wall_s/ep':>9s}")
    for m, v in sorted(agg.items(), key=lambda kv: -(kv[1]["S_B"] or -1)):
        pm = meta[m]
        if v["S_B"] is None:
            print(f"{m:12s} all {v['n_failed_episodes']} episodes failed")
            continue
        print(f"{m:12s} {v['S_20']:7.3f} {v['S_B']:7.3f} {v['feasible_rate_20']:7.3f} {v['feasible_rate_B']:7.3f} "
              f"{pm['episodes']:5d} {v['n_failed_episodes']:6d} {pm['wall_s'] / pm['episodes']:9.2f}")
    if a.plot:
        _plot(agg, a.plot)


def _plot(agg, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .comparators import REFERENCES
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    agg = {m: v for m, v in agg.items() if v.get("q_curve")}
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
    m.add_argument("--think-budget", type=int, default=8000)
    m.add_argument("--out", required=True)
    r = sp.add_parser("run")
    r.add_argument("--problems", required=True)
    r.add_argument("--methods", default="uniform,greedy,phi_select,evo,cmaes,nsga2,turbo")
    r.add_argument("--seeds", type=int, default=3)
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--archive", default=None, help="exact-match archive JSONL (dopt.archive)")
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
    l.add_argument("--tokenizer", required=True, help="student tokenizer (Qwen3.8-27B) for the shared render")
    l.add_argument("--answer-cap", type=int, default=1024)
    l.add_argument("--max-model-len", type=int, default=MAX_MODEL_LEN)
    l.add_argument("--think-budget", type=int, default=None, help="per-run override of think_budget_tokens")
    l.add_argument("--temperature", type=float, default=0.6)
    l.add_argument("--top-p", type=float, default=0.95)
    l.add_argument("--top-k", type=int, default=20)
    l.add_argument("--presence-penalty", type=float, default=0.0, help="only when the model card recommends it")
    l.add_argument("--k-recent", type=int, default=3)
    l.add_argument("--t4-handoff-text", action="store_true",
                   help="cap5fv: on T4 problems, the hand-off sentence in the CALLS block (context.py T4_HANDOFF_TEXT)")
    l.add_argument("--archive", default=None)
    l.add_argument("--no-token-ids", action="store_true", help="do not log token ids (lean measurement logs)")
    l.add_argument("--out", required=True)
    t = sp.add_parser("teacher")
    t.add_argument("--problems", required=True)
    t.add_argument("--problem-ids", default=None, help="comma-separated subset")
    t.add_argument("--tokenizer", required=True)
    t.add_argument("--key-file", default="~/.openrouter_key")
    t.add_argument("--provider", default="deepinfra/fp8")
    t.add_argument("--effort", default="high", choices=["max", "high", "low", "medium", "minimal"])
    t.add_argument("--max-tokens", type=int, default=32768)
    t.add_argument("--answer-cap", type=int, default=1024)
    t.add_argument("--max-model-len", type=int, default=MAX_MODEL_LEN)
    t.add_argument("--think-budget", type=int, default=None)
    t.add_argument("--k-recent", type=int, default=3)
    t.add_argument("--seeds", type=int, default=1)
    t.add_argument("--max-new-calls", type=int, default=None)
    t.add_argument("--max-cost", type=float, default=None, help="stop after this many USD")
    t.add_argument("--method", default="teacher_dsv41f")
    t.add_argument("--out", required=True)
    w = sp.add_parser("rows")
    w.add_argument("--episodes", required=True)
    w.add_argument("--problems", default=None)
    w.add_argument("--tokenizer", required=True)
    w.add_argument("--quota", type=int, default=750, help="rows per family (format v2: 750, repair first)")
    w.add_argument("--cap-per-source-group", type=int, default=None)
    w.add_argument("--balance", choices=["first_episode", "strata"], default="strata")
    w.add_argument("--exclude-problems-of", default=None,
                   help="comma-separated problem files (held out): their problems and groups give no rows")
    w.add_argument("--out", required=True)
    v = sp.add_parser("verify")
    v.add_argument("--episodes", required=True)
    v.add_argument("--problems", default=None, help="problems file the episodes must match")
    v.add_argument("--workers", type=int, default=1)
    v.add_argument("--out", required=True)
    s = sp.add_parser("score")
    s.add_argument("--episodes", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--plot", default=None)
    a = p.parse_args(argv)
    {"make-problems": cmd_make_problems, "run": cmd_run, "llm": cmd_llm, "teacher": cmd_teacher,
     "rows": cmd_rows, "verify": cmd_verify, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
