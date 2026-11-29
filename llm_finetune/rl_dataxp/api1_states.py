"""api1 training states: turn starts of base+API (or policy) episodes on training-pool problems, and the spread of the
potential change over each state's legal set (sigma_s of the reward).

    python -m llm_finetune.rl_dataxp.api1_states states --episodes E.jsonl ... --exclude-problems dev.jsonl \\
        --per-problem 4 --seed 0 --out STATES.jsonl
        every turn of every episode whose design is infeasible at the turn's start is a candidate; per problem at most
        --per-problem of them, the first turn always and the rest spread over the episode (seeded); each state keeps
        the episode's spec, the turn's state0 (commits, t, used, replies, API LOG, phi, budget) and the prompt tokens
        of the turn's first reply (grid2op states over --max-prompt-tokens are marked long: training skips them).
    python -m llm_finetune.rl_dataxp.api1_states sigma --script V3RA --code CODE --states STATES.jsonl \\
        [--open-rules] [--workers 48] --out SIGMA.jsonl
        per state (one process each, resumable by sid): the design rebuilt from its commits, then every legal move
        (native: legal_moves; verb surface: enumerate_candidates) applied as a commit is and scored with the turn's
        seed; sigma = population std of dPhi over the applied moves (photonics: over those that keep the count of
        fabrication-rule pixels, when there are at least 3), plus counts (legal, applied, feasible) and the best dPhi.

Runs in the simulator env; no torch.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time


def _stable(*parts) -> int:
    import zlib
    return zlib.crc32(json.dumps(parts, default=str).encode()) & 0x7FFFFFFF


def cmd_states(a) -> int:
    excl = set()
    for p in a.exclude_problems or []:
        for line in open(p):
            if line.strip():
                excl.add(json.loads(line)["spec"]["problem_id"])
    by = {}
    n_eps = 0
    for p in a.episodes:
        for line in open(p):
            if not line.strip():
                continue
            r = json.loads(line)
            ep = r["episode"]
            if ep.get("crashed") or ep.get("feasible_start") or r.get("rl_error") not in (None, "calls_turns_mismatch"):
                continue
            pid = ep["problem_id"]
            if pid in excl:
                raise SystemExit("episode %s is on an excluded problem %s" % (r["key"], pid))
            n_eps += 1
            spec = dict(r.get("spec") or {})
            for t in ep.get("turns") or []:
                s0 = t.get("state0")
                if not s0:
                    continue
                pt = (t.get("replies") or [{}])[0].get("prompt_tokens")
                by.setdefault((r["variant"], pid), []).append(
                    {"sid": "%s/t%02d" % (r["key"], t["t"]), "variant": r["variant"], "problem_id": pid,
                     "source": r["key"], "state0": s0, "prompt_tokens": pt,
                     "long": bool(r["variant"] == "grid2op" and pt and pt > a.max_prompt_tokens),
                     "turn_outcome": {"fail": t.get("fail"), "charged": t.get("charged"),
                                      "called": sum(1 for c in t.get("calls") or [] if not c.get("parse")),
                                      "feasible_after": t.get("feasible_after")}})
    specs = {}
    for p in a.problems:
        for line in open(p):
            if line.strip():
                rr = json.loads(line)
                specs[rr["spec"]["problem_id"]] = rr["spec"]
    out = []
    for (v, pid), cands in sorted(by.items()):
        cands.sort(key=lambda s: s["state0"]["t"])
        rng = random.Random(_stable(a.seed, pid))
        keep = cands[:1]
        rest = cands[1:]
        if rest and a.per_problem > 1:
            keep += sorted(rng.sample(rest, min(len(rest), a.per_problem - 1)), key=lambda s: s["state0"]["t"])
        for s in keep:
            if pid not in specs:
                raise SystemExit("no spec for %s in --problems" % pid)
            s["spec"] = specs[pid]
            out.append(s)
    with open(a.out + ".tmp", "w") as fo:
        for s in out:
            fo.write(json.dumps(s) + "\n")
    os.replace(a.out + ".tmp", a.out)
    import collections
    c = collections.Counter(s["variant"] for s in out)
    lg = collections.Counter(s["variant"] for s in out if s["long"])
    print("states: %d episodes -> %d states %s; long (grid2op > %d prompt tokens) %s"
          % (n_eps, len(out), dict(sorted(c.items())), a.max_prompt_tokens, dict(lg)))
    return 0


# ------------------------------------------------------------------ sigma

def photonics_open_candidates(domain, st, rng):
    """photonics.legal_moves without its fabricability filter (the open rules apply a move that breaks the feature
    rule): the same adjoint-ranked pool, per-verb quotas, top-up and seeded random eighth. On a design that already
    breaks the rule, legal_moves leaves few or no moves (11-28: sigma undefined on 91 of 237 pool states)."""
    fx, pat = st["fx"], st["pat"]
    B = int(domain.max_candidates)
    g = domain._sensitivity(fx, pat)
    pool = [list(c) for c in domain._pool(fx, pat, g)]
    pool.sort(key=lambda c: -c[1])
    n_rand = max(2, B // 8)
    n_rank = B - n_rand
    by_verb = {}
    for i, c in enumerate(pool):
        by_verb.setdefault(c[0].verb, []).append(i)
    chosen, used = [], set()
    for verb, frac in domain._VERB_QUOTA:
        q, got = max(1, int(round(frac * B))), 0
        for i in by_verb.get(verb, []):
            if got >= q or len(chosen) >= n_rank:
                break
            chosen.append(pool[i][0])
            used.add(i)
            got += 1
    for i, c in enumerate(pool):
        if len(chosen) >= n_rank:
            break
        if i not in used:
            used.add(i)
            chosen.append(c[0])
    rest = [i for i in range(len(pool)) if i not in used]
    k = min(n_rand, len(rest), B - len(chosen))
    if k > 0:
        chosen += [pool[rest[j]][0] for j in rng.choice(len(rest), size=k, replace=False)]
    return chosen


def _sigma_one(job):
    """Child process: (sid, result dict)."""
    import numpy as np
    script, code, state, opening = job
    sys.argv = [sys.argv[0]]
    from llm_finetune.rl_dataxp.harness import load_harness
    H = load_harness(script)
    D, L, R, get_domain = H.import_dataxp(code)
    v = state["variant"]
    domain = get_domain(v)
    spec = dict(state["spec"])
    spec.pop("api1_budget", None)
    pid = spec["problem_id"]
    s0 = state["state0"]
    ev = D.PhiEvaluator(domain, spec)
    st = domain.load(spec)
    cur = ev.score(st, seed0=D.stable_seed(pid, "eval", "s", 0))
    for c in s0["commits"]:
        if not c.get("applied"):
            continue
        child = domain.clone(st)
        H.api_replay(D, R, domain, v, child, c["move"], opening)
        st = child
        cur = ev.score(st, seed0=D.stable_seed(pid, "eval", "s", int(c.get("score_t", c["t"])) + 1))
    t = int(s0["t"])
    res = {"sid": state["sid"], "phi": float(cur.mean), "phi_rec": s0.get("phi"),
           "replay_ok": abs(float(cur.mean) - float(s0.get("phi", cur.mean))) <= 1e-6 * max(1.0, abs(float(cur.mean)))}
    rng = np.random.default_rng(D.stable_seed(pid, "api1-sigma", t))
    native = H.is_native(domain)
    if v == "photonics" and opening:
        moves = photonics_open_candidates(domain, st, rng)
        res["cand"] = "open_pool"
    elif native:
        moves = list(domain.legal_moves(st, rng))
    else:
        moves = [D.Move.from_dict({"i": c.i, "p": c.p, "v": c.v}) for c in D.enumerate_candidates(domain, st, rng)]
    bad0 = float(cur.agg_metrics.get("min_feature_violations") or 0.0) if v == "photonics" else None
    d_all, d_same, n_feas = [], [], 0
    for mv in moves:
        child, hist, why = H.api_apply(R, domain, v, st, mv, opening)
        if child is None:
            continue
        sc = ev.score(child, seed0=D.stable_seed(pid, "eval", "s", t + 1))
        d = float(sc.mean) - float(cur.mean)
        d_all.append(d)
        n_feas += int(bool(sc.feasible))
        if v == "photonics":
            b1 = float(sc.agg_metrics.get("min_feature_violations") or 0.0)
            if int(round(b1)) == int(round(bad0)):
                d_same.append(d)
    use = d_same if (v == "photonics" and len(d_same) >= 3) else d_all
    res.update(n_legal=len(moves), n_applied=len(d_all), n_feasible=n_feas,
               sigma=float(np.std(use)) if len(use) >= 2 else None, sigma_n=len(use),
               best_dphi=max(d_all) if d_all else None, bad0=bad0)
    return state["sid"], res


def cmd_sigma(a) -> int:
    import multiprocessing as mp
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            if line.strip():
                done.add(json.loads(line)["sid"])
    todo = [json.loads(l) for l in open(a.states) if l.strip()]
    todo = [s for s in todo if s["sid"] not in done and (not a.variants or s["variant"] in a.variants)]
    print("sigma: %d states to score (%d done), %d workers" % (len(todo), len(done), a.workers), flush=True)
    t0 = time.time()
    ctx = mp.get_context("spawn")
    n = 0
    with ctx.Pool(a.workers, maxtasksperchild=8) as pool, open(a.out, "a") as fo:
        for sid, res in pool.imap_unordered(_sigma_one, [(a.script, a.code, s, a.open_rules) for s in todo]):
            fo.write(json.dumps(res) + "\n")
            fo.flush()
            n += 1
            if n % 50 == 0:
                print("sigma: %d/%d  %.0f s" % (n, len(todo), time.time() - t0), flush=True)
    print("SIGMA_DONE %d states in %.0f s" % (n, time.time() - t0), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("states")
    s.add_argument("--episodes", nargs="+", required=True)
    s.add_argument("--problems", nargs="+", required=True, help="the problems files the episodes ran on (specs)")
    s.add_argument("--exclude-problems", nargs="*", default=None)
    s.add_argument("--per-problem", type=int, default=4)
    s.add_argument("--max-prompt-tokens", type=int, default=18000)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", required=True)
    g = sub.add_parser("sigma")
    g.add_argument("--script", required=True)
    g.add_argument("--code", required=True)
    g.add_argument("--states", required=True)
    g.add_argument("--open-rules", action="store_true")
    g.add_argument("--workers", type=int, default=48)
    g.add_argument("--variants", nargs="*", default=None, help="only these families' states")
    g.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return cmd_states(a) if a.cmd == "states" else cmd_sigma(a)


if __name__ == "__main__":
    sys.exit(main())
