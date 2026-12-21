"""cbd1 Stream 1 (SFT_GEMINI.md 3.2 Stream 1 with the coordinator gate of 12-21): finisher-oracle beam search with base
Qwen3.8-27B from design #0 of the training problems, raw trajectories with their oracle values plus the losing branches.

Scope: method and data only. Streams 2-3, Gates 2-5, the CBD trainer and mfr2 are not part of this file.

Search (per root; roots from make_roots.py: T4 88 boards, T3 50 archive frames, T1pub 9 circuits x 3):
  state s_0 = design #0 (the pool_pkb1 "initial" log of the problem). Stage r = 1, 2, ...: W = 3 independent continuations
  of H_f counted calls (H = 4 on T4 and T3, H = 6 on T1pub; capped by the B = 40 calls left) from s_{r-1}, each an
  Episode.from_log(branch=True) of s_{r-1}'s log driven by dopt.llm.run_llm_episode, i.e. the done_c2 27B contract
  unchanged (harness dopt 55159df, think 8000, answer cap 1024, max_model_len 131072, T 1.0, top-p .95, top-k 20,
  presence penalty 1.5, served by run_s1_drc.sh with run_base_drc.sh's vLLM flags). Every branch is valued by the oracle
  below; s_r = the winning branch's log, so every winning trajectory is one unbroken harness_rs1 episode.
Oracle of a branch (the tree it holds: the start state's designs plus its own):
  basin mode (the stage's start state holds a raw-feasible design):
    T4     F = min over the tree's classes of F_class (t4val: fin_t4d1 hw finish of the class's first raw-feasible design,
           min with the raw cost of every feasible design of the class); lower is better. A gain counts when
           F_start - F_branch > the A9 residual logged by the finish of the branch's best class (> 0 when none logged).
    T3     F = min over the tree's raw-feasible designs with a valid unrounded fin_t3f end point (pkval.t3_cont, the
           cbr1 m_cont: finite, no error, no end_failure) of min(raw mass, m_cont); a design without a valid m_cont is
           left out, never valued by raw. A gain counts when (F_start - F_branch) / s_P > 2e-4 (pkval.CBR1_TOL),
           s_P = design #0's raw mass.
    T1pub  L_full = t1tree.value, the installed one-pass full-dimension continuous operator with the integer multipliers
           M held fixed (OPERATOR_VERSION op1p); F_branch = O(d_end) when the branch's end incumbent d_end beats the
           stage's start incumbent d_s on raw FOM, else O(d_s); higher is better; a gain counts when O(d_end) > O(d_s).
  crossing mode (no raw-feasible design in the start state; all T1pub roots, the T4 repair boards, infeasible T3 frames):
    X = w(c_feas) q_join(raw objective of the first raw-feasible design of the branch), c_feas its absolute counted call,
    w(c) = .3 + .7 (41 - c) / 40, q_join = t1tree.q_join on the frozen record levels configs/q_table_fcr1.json (Q_FEAS
    = .5 for a problem without levels); X = 0 for a branch that stays infeasible. A gain counts when X > 0.
  Winner: the best oracle value; ties by the higher raw partial S_40 (dopt.score.s_at over the branch's per-call q with
  q_join's record levels in place of witnesses_private, which is never read), then the least total violation of the
  branch's leader, then the lower branch index.
Stop (natural basin arrival, 12-10): the root ends when its state has used 40 calls (or the episode ended), or when a
  basin-mode stage brings no gain on any of its 3 branches; the state then stays at the stage's start (all 3 branches are
  kept as losing branches). A crossing-mode stage with no crossing advances on the tie-break winner (an infeasible state
  holds no basin, so the basin stop applies from the first feasible state on).
Output (OUT/roots/<root_id>/): s<r>_b<k>.jsonl (branch logs, harness format), stage_<r>.json (oracle of every branch,
  winner, gain), DONE.json (final state = the winning trajectory, its oracle value, stop reason). OUT/progress.jsonl gets
  one line per stage (single writer: this process). A rerun resumes after the last completed stage of each root.
usage (bundle python, PYTHONPATH=<harness_rs1>:<impl>:<this dir>; imported, so the worker processes pickle
beam_collect.run_branch by module name):
  python -c "import beam_collect; beam_collect.main()" --roots roots.json --starts DIR --out OUT --base-url URL --tokenizer SNAP [--conc-roots 8]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import multiprocessing as mp

W = 3
B = 40
H_OF = {"T4": 4, "T3": 4, "T1pub": 6}
T3_TOL = 2.0e-4
METHOD = "cbd1_s1_27b"
ACTOR_ID = "Qwen/Qwen3.8-27B@1d4bf0f2"
SAMPLING = dict(answer_cap=1024, max_model_len=131072, temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5)
_TOK = {}


def w_call(c: int) -> float:
    return 0.3 + 0.7 * (41 - int(c)) / 40.0


def _fam(problem: dict) -> str:
    from dopt.families import family_of
    return str(family_of(problem["family"]))


def _feas(n) -> bool:
    return bool(n.result.feasible) and n.result.objective is not None


def _viol(n) -> float:
    return float(n.result.total_violation())


def _first_feasible_call(ep, n0: int):
    """(node, absolute call) of the first raw-feasible design created after the start tree, in call order."""
    for n in ep.nodes[n0:]:
        if _feas(n):
            return n, int(n.call)
    return None, None


def _partial_s40(ep) -> float:
    """Raw partial S_40 of the episode held: q per counted call = t1tree.q_join of the raw incumbent (record levels)."""
    from dopt.score import s_at
    from dopt_rl import t1tree
    mx = ep.direction == "max"
    best = None
    for n in ep.nodes:
        if n.source == "supplied" and _feas(n):
            o = float(n.result.objective)
            best = o if best is None or (o > best if mx else o < best) else best
    by_call = {}
    for n in ep.nodes:
        if n.source != "supplied" and _feas(n):
            by_call.setdefault(int(n.call), []).append(float(n.result.objective))
    q = [t1tree.q_join(ep.problem, best) if best is not None else 0.0]
    for c in range(1, B + 1):
        for o in by_call.get(c, []):
            best = o if best is None or (o > best if mx else o < best) else best
        q.append(t1tree.q_join(ep.problem, best) if best is not None else 0.0)
    return float(s_at(q, B))


def _t4_value(ep) -> dict:
    from dopt_rl import t4val
    first, fin, val = {}, {}, {}
    miss = 0
    for n in ep.nodes:
        if not _feas(n):
            continue
        k = t4val.class_key(n.design)
        raw = float(n.result.objective)
        if k not in first:
            first[k] = n.id
            fin[k] = t4val.finished(ep.problem, n)
            fh = fin[k].get("objective")
            miss += int(fh is None)
            val[k] = raw if fh is None else min(float(fh), raw)
        else:
            val[k] = min(val[k], raw)
    if not val:
        return {"value": None}
    kb = min(val, key=lambda k: val[k])
    return {"value": float(val[kb]), "best_class": kb, "best_class_first": first[kb],
            "residual": fin[kb].get("residual"), "classes": len(val), "fin_missing": miss}


def _t3_value(ep) -> dict:
    from dopt_rl import pkval, t3val
    best, arg, valid, miss = None, None, 0, 0
    for n in ep.nodes:
        if not _feas(n):
            continue
        m = pkval.t3_cont(ep.problem, n)
        if m is None:
            miss += 1
            continue
        valid += 1
        v = min(float(n.result.objective), m)
        if best is None or v < best:
            best, arg = v, n
    if best is None:
        return {"value": None, "fin_missing": miss}
    s = abs(float(ep.nodes[0].result.objective or 0.0))
    return {"value": float(best), "best_node": arg.id, "best_class": t3val.class_key(arg.design), "s_P": s,
            "valid": valid, "fin_missing": miss}


def _t1_O(ep, n) -> float:
    from dopt_rl import t1tree
    o = t1tree.value(ep.env, ep.problem, n.design, n.result, design_key=n.key)
    b = o.get("best_obj")
    raw = float(n.result.objective)
    return raw if b is None else max(raw, float(b))


def _better_raw(ep, a, b) -> bool:
    return a > b if ep.direction == "max" else a < b


def oracle(ep, n0: int, inc_start_id) -> dict:
    """Oracle of the tree held by ep (start tree = ep.nodes[:n0], start incumbent inc_start_id or None)."""
    fam = _fam(ep.problem)
    out = {"family": fam, "calls": int(ep.calls), "n0": int(n0), "partial_s40": _partial_s40(ep)}
    lead = ep.leader()
    out["leader_violation"] = _viol(lead)
    inc = ep.incumbent()
    out["incumbent_raw"] = float(inc.result.objective) if inc is not None else None
    if inc_start_id is None:                                       # crossing mode
        n, c = _first_feasible_call(ep, n0)
        if n is None:
            out.update(mode="crossing", value=0.0, crossed=False)
        else:
            from dopt_rl import t1tree
            q = t1tree.q_join(ep.problem, float(n.result.objective))
            out.update(mode="crossing", value=float(w_call(c) * q), crossed=True, c_feas=c, q_join=q,
                       feas_node=n.id)
        return out
    out["mode"] = "basin"
    if fam == "T4":
        out.update(_t4_value(ep))
    elif fam == "T3":
        out.update(_t3_value(ep))
    elif fam == "T1pub":
        ds = ep.nodes[inc_start_id]
        Os = _t1_O(ep, ds)
        out.update(O_start=Os, d_start=ds.id)
        if inc is not None and inc.id != ds.id and _better_raw(ep, float(inc.result.objective), float(ds.result.objective)):
            Oe = _t1_O(ep, inc)
            out.update(value=Oe, d_end=inc.id, raw_gain=True)
        else:
            out.update(value=Os, d_end=ds.id, raw_gain=False)
    else:
        raise RuntimeError(f"family {fam} is not in Stream 1")
    return out


# ── one branch (worker process) ───────────────────────────────────────────────────────────────────────────────────

def _tok(path):
    if path not in _TOK:
        from dopt.llm import load_tokenizer
        _TOK[path] = load_tokenizer(path)
    return _TOK[path]


def run_branch(task: dict) -> dict:
    """Restore the state's log as a branch, drive up to H counted calls with the 27B actor, write the branch log,
    value it. Also values the start tree (cached by the oracles' own caches)."""
    t0 = time.time()
    from dopt.episode import Episode
    from dopt.families import make_env
    from dopt.llm import LLMActor, run_llm_episode
    from dopt.replay import read_log
    recs = read_log(task["state_log"])[0]
    h = recs[0]
    assert h.get("split") == "train", f"{task['state_log']}: split {h.get('split')}"
    actor = LLMActor(task["base_url"], "rl9b", _tok(task["tokenizer"]), seed=int(task["actor_seed"]),
                     actor_id=ACTOR_ID, checkpoint=f"base model, no adapter ({task['tokenizer']})",
                     keep_token_ids=False, **SAMPLING)
    env = make_env(h["problem"]["family"])
    ep, mism = Episode.from_log(recs, env, resolve=False, branch=True, method=METHOD, actor=actor.meta)
    if mism:
        return {"ok": False, "error": f"prefix mismatch {mism[:3]}", "branch": task["branch"]}
    if int(ep.think_budget) != 8000 or (ep.context_cfg or {}).get("k_recent") != 3:
        return {"ok": False, "error": f"contract: think {ep.think_budget} ctx {ep.context_cfg}", "branch": task["branch"]}
    n0, c0, d0 = len(ep.nodes), int(ep.calls), len(ep.records)
    inc0 = ep.incumbent()
    inc0_id = inc0.id if inc0 is not None else None
    part = task["out_log"] + ".partial"
    err = None
    try:
        run_llm_episode(ep, actor, max_new_calls=int(task["H"]), on_decision=lambda r: ep.write(part))
    except Exception:                                               # noqa: BLE001
        ep.fail("harness exception: " + traceback.format_exc()[-2000:])
    ep.write(task["out_log"])
    if os.path.exists(part):
        os.remove(part)
    if ep.failed:
        err = str(ep.failed)[-1000:]
    decs = []
    for r in ep.records[d0:]:
        rp = r.get("reply") or {}
        decs.append({"kind": r["outcome"]["kind"], "call": r["outcome"].get("call"),
                     "think_tokens": rp.get("think_tokens"), "forced_close": rp.get("forced_close"),
                     "answer_tokens": rp.get("answer_tokens"), "prompt_tokens": rp.get("prompt_tokens"),
                     "latency_s": rp.get("latency_s")})
    t1 = time.time()
    try:
        orc = oracle(ep, n0, inc0_id) if err is None else None
    except Exception:                                               # noqa: BLE001
        orc, err = None, "oracle exception: " + traceback.format_exc()[-2000:]
    return {"ok": err is None, "error": err, "branch": task["branch"], "log": task["out_log"],
            "episode_id": ep.episode_id, "c0": c0, "c_end": int(ep.calls), "n0": n0, "nodes": len(ep.nodes),
            "done": bool(ep.done), "stopped": bool(ep.stopped), "inc0": inc0_id, "oracle": orc, "decisions": decs,
            "gen_s": round(t1 - t0, 1), "oracle_s": round(time.time() - t1, 1)}


# ── one root (thread of the main process) ─────────────────────────────────────────────────────────────────────────

_PLOCK = threading.Lock()


def _progress(out: str, rec: dict):
    with _PLOCK:
        with open(os.path.join(out, "progress.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


def _gain(fam: str, mode: str, start: dict, br: dict) -> bool:
    v = br.get("value")
    if v is None:
        return False
    if mode == "crossing":
        return bool(br.get("crossed"))
    if fam == "T1pub":
        return v > float(br["O_start"])
    sv = start.get("value")
    if sv is None:
        return True                                     # start tree had no valued design: any valued branch gains
    if fam == "T4":
        r = br.get("residual")
        return (sv - v) > (float(r) if r is not None else 0.0)
    s = float(br.get("s_P") or 0.0)
    return s > 0.0 and (sv - v) / s > T3_TOL


def _rank(fam: str, mode: str, br: dict) -> tuple:
    v = br.get("value")
    if v is None:
        v = -math.inf if (mode == "crossing" or fam == "T1pub") else math.inf
    primary = v if (mode == "crossing" or fam == "T1pub") else -v
    return (primary, br["partial_s40"], -br["leader_violation"])


def run_root(root: dict, a, pool) -> dict:
    rd = os.path.join(a.out, "roots", root["root_id"])
    os.makedirs(rd, exist_ok=True)
    done_p = os.path.join(rd, "DONE.json")
    if os.path.exists(done_p):
        return json.load(open(done_p))
    fam, H = root["family"], H_OF[root["family"]]
    state = os.path.join(a.starts, root["log"])
    r, stages = 1, []
    while os.path.exists(os.path.join(rd, f"stage_{r}.json")):        # resume after the last completed stage
        st = json.load(open(os.path.join(rd, f"stage_{r}.json")))
        stages.append(st)
        state = st["state_after"]
        r += 1
    t_root = time.time()
    stop = stages[-1].get("stop") if stages else None
    start_or = None                                     # basin oracle of the current state's own tree (T4 / T3)
    fails = 0
    while stop is None:
        tasks = [{"state_log": state, "out_log": os.path.join(rd, f"s{r}_b{k}.jsonl"), "H": H, "branch": k,
                  "actor_seed": int(root["seed"]) * 1000 + r * 10 + k, "base_url": a.base_url,
                  "tokenizer": a.tokenizer} for k in range(W)]
        ts = time.time()
        res = list(pool.map(run_branch, tasks))
        ok = [x for x in res if x["ok"] and x["oracle"] is not None]
        if not ok:
            fails += 1
            _progress(a.out, {"t": time.time(), "root": root["root_id"], "stage": r,
                              "error": [str(x["error"])[-300:] for x in res]})
            if fails < 3:
                continue
            stop = "failed"
            st = {"stage": r, "stop": stop, "state_before": state, "state_after": state, "winner": None,
                  "branches": res, "wall_s": round(time.time() - ts, 1)}
            json.dump(st, open(os.path.join(rd, f"stage_{r}.json"), "w"), indent=1)
            stages.append(st)
            break
        fails = 0
        mode = ok[0]["oracle"]["mode"]
        if mode == "basin" and fam != "T1pub" and (start_or is None or start_or.get("mode") != "basin"):
            start_or = pool.submit(start_value, {"state_log": state}).result()
        sref = start_or if (mode == "basin" and fam != "T1pub") else {}
        gains = {x["branch"]: _gain(fam, mode, sref, x["oracle"]) for x in ok}
        best = max(ok, key=lambda x: (_rank(fam, mode, x["oracle"]), -x["branch"]))
        any_gain = any(gains.values())
        if mode == "basin" and not any_gain:
            stop, state_after, winner = "no_gain", state, None
        else:
            state_after, winner = best["log"], best["branch"]
            if best["c_end"] >= B or best["done"]:
                stop = "budget" if best["c_end"] >= B else "episode_ended"
        st = {"stage": r, "mode": mode, "H": H, "state_before": state, "state_after": state_after, "winner": winner,
              "gains": gains, "any_gain": any_gain, "start_value": sref or None, "stop": stop, "branches": res,
              "wall_s": round(time.time() - ts, 1)}
        json.dump(st, open(os.path.join(rd, f"stage_{r}.json"), "w"), indent=1)
        stages.append(st)
        _progress(a.out, {"t": time.time(), "root": root["root_id"], "family": fam, "stage": r, "mode": mode,
                          "winner": winner, "gain": any_gain, "c_end": best["c_end"], "stop": stop,
                          "values": {x["branch"]: x["oracle"].get("value") for x in ok},
                          "start_value": (sref or {}).get("value"), "wall_s": st["wall_s"],
                          "gen_s": [x.get("gen_s") for x in res], "oracle_s": [x.get("oracle_s") for x in res],
                          "think": [d["think_tokens"] for x in res for d in x.get("decisions", [])],
                          "forced": [d["forced_close"] for x in res for d in x.get("decisions", [])]})
        if winner is not None:                          # the winner's tree is the next state: its oracle is that
            start_or = best["oracle"] if best["oracle"]["mode"] == "basin" else None   # state's own value
        state = state_after
        r += 1
    final = stages[-1]["state_after"] if stages else state
    fin_or = None
    for st in reversed(stages):
        if st.get("winner") is not None:
            fin_or = next(x["oracle"] for x in st["branches"] if x["branch"] == st["winner"])
            break
    d = {"root": root, "stop": stop, "stages": len(stages), "trajectory": final, "oracle": fin_or,
         "wall_s_this_run": round(time.time() - t_root, 1), "time": time.time()}
    json.dump(d, open(done_p, "w"), indent=1)
    return d


def start_value(task: dict) -> dict:
    """Oracle of a state's own tree (basin mode, T4 / T3): the value its branches are compared against."""
    from dopt.episode import Episode
    from dopt.families import make_env
    from dopt.replay import read_log
    recs = read_log(task["state_log"])[0]
    env = make_env(recs[0]["problem"]["family"])
    ep, mism = Episode.from_log(recs, env, resolve=False)
    if mism:
        raise RuntimeError(f"start mismatch {mism[:3]}")
    inc = ep.incumbent()
    return oracle(ep, len(ep.nodes), inc.id if inc is not None else None)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--roots", required=True)
    p.add_argument("--starts", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--base-url", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--conc-roots", type=int, default=8)
    p.add_argument("--only", default="", help="comma-separated root ids (default: all)")
    a = p.parse_args(argv)
    roots = json.load(open(a.roots))["roots"]
    if a.only:
        keep = set(a.only.split(","))
        roots = [r for r in roots if r["root_id"] in keep]
    by = {}
    for r in roots:
        by.setdefault(r["family"], []).append(r)
    order = []                                          # round-robin over the families: every family starts early
    while any(by.values()):
        for f in ("T4", "T3", "T1pub"):
            if by.get(f):
                order.append(by[f].pop(0))
    os.makedirs(os.path.join(a.out, "roots"), exist_ok=True)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=W * a.conc_roots + 2, mp_context=ctx) as pool, \
            ThreadPoolExecutor(a.conc_roots) as th:
        futs = {th.submit(run_root, r, a, pool): r for r in order}
        for f in as_completed(futs):
            r = futs[f]
            try:
                d = f.result()
                print(json.dumps({"root": r["root_id"], "stop": d["stop"], "stages": d["stages"],
                                  "wall_s": d["wall_s_this_run"]}), flush=True)
            except Exception:                           # noqa: BLE001
                print("ERROR", r["root_id"], traceback.format_exc(), flush=True)


if __name__ == "__main__":
    main()
