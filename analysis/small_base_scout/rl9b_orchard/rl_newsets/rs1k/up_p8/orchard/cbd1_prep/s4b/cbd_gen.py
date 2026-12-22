"""cbd1 Gates 2, 4 and 5 on the turns of cbd_gates.py (SFT_GEMINI.md 3.3 with the coordinator gate, amendments 1-8), and
the pair file the CBD trainer reads. Re-runnable: every unit writes its own result file and a rerun skips it.

Amendment 10 (coordinator 12-22 08:35; stage 98v4b_cbd1data, directory cbd1_s4b): Gate 4 redone, everything else reused
(mrl --reuse DIR: the gates, digests and paired rollouts of stage 98v4, and of every finished turn unit its x, y- and
Gate 5 drop). Gate 4 checks now: think closed within L_cap(f); no hint reference (cbd_common.hint_reference, think and
rationale); no hint / action / digest text copied; the think names every verb of a+ and an element; non-empty rationale;
the reply's own parsed action is a+ (cbd_common.same_action) with a+'s PARENT. A numeric forecast no longer rejects: at
assembly every token of a forecast sentence (think and rationale, cbd_common.forecast_mask) gets mask 0 on y+ and y- of
every stream's pairs, Stream 3 included. The trainer takes each token's loss weight from the side's mask (trainer.py
_cbd_coefficients: span lengths, DPO sums, LUFFY weights), so these tokens stay in the context with weight 0. Every
candidate's think and answer are stored.

Phases (each its own command; the stage 98v4_cbd1gen runs them in this order):
  digest    (base 27B server, non-thinking) per turn of Streams 1-2: a digest of the physical mechanism in z_27B, then every
            sentence with a numeric forecast of a solver output removed (cbd_common.forecast_spans). Sampling: the Qwen3
            model card's non-thinking setting (temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5).
  mrl       (M_RL = merged_fcr1g17 servers; M_RL's RL sampling: temperature 1.0, top_p 0.95, top_k 20, presence 1.5, think
            budget 8,000, answer cap 1,024)
            Gate 2, Stream 1 roots: M_RL's paired rollout from the root's start state for the same number of counted
            calls as the 27B trajectory, valued by Stream 1's oracle (beam_collect.oracle, imported unchanged): crossing
            X = w(c_feas) q_join; basin: the oracle in basin mode from the start incumbent (on a crossing root from the
            run's own first raw-feasible design). Stream 2 starts are gated in cbd_gates.py / s2_prep.py against M_RL's
            stored siblings at the same state.
            Gate 5, every turn: y- = M_RL's own reply at the exact harness prompt x_t of the turn's state (the prefix of
            the 27B trajectory up to decision t, rendered by M_RL's harness context: fit_messages / render_ids), applied
            by the simulator. The turn is dropped when y- matches a+'s quality: the same action and PARENT, or a raw-
            feasible design valued at least as well as v+ (crossing: X; basin: V(d*), cbd_common.basin_value).
            Gate 4 (amendment 2), every turn: M_RL writes candidates under x_t with the target decision appended to the
            last user message (HINT_TAG block), think budget L_cap(f) = min(6,400, q75 of M_RL's own valid think lengths,
            cbd_lcap.py): two with the target decision, two with the target and the stripped digest; then z_27B itself
            (M_RL tokens). Checks, deterministic only: the think closed naturally within L_cap(f); no numeric forecast
            (think and answer rationale); no hint or target text copied (the request marker, an ACTION / PARENT line, the
            full action string, a whole digest sentence); the think names every verb of a+ and one element / parameter
            it edits; the answer has a non-empty rationale (format v2). The first passing candidate in that order is
            kept; none passing drops the turn.
  assemble  (CPU) admitted turns -> pairs: x = render_ids(M_RL tokenizer, x_t messages); y+ = the candidate's think ids,
            '</think>', its answer (verbatim token ids when its ACTION / PARENT are a+'s, else its rationale with a+'s
            canonical ACTION / PARENT lines, cbd_common.side); y- = M_RL's reply ids as served. Stream 3 pairs
            (s3_build.py) are appended. Writes pairs.jsonl and counts.json (per family, per gate).
usage:
  python cbd_gen.py digest   --turns T --out OUT --base-url URL --tokenizer TOK27 [--conc 32]
  python cbd_gen.py mrl      --turns T --roots R --out OUT --base-url URLS --tokenizer TOK9 --lcap LCAP [--conc 48]
                             [--reuse GEN_98V4]
  python cbd_gen.py assemble --turns T --roots R --out OUT --tokenizer TOK9 [--s3 PAIRS_S3]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import traceback
from collections import Counter, defaultdict

from cbd_common import (HINT_TAG, answer_lead, at_least_as_good, basin_value, copies_hint, fam_of, feas,
                        forecast_mask, forecast_spans, hint_reference, names_action, read_jsonl, same_action, side,
                        span_tokens, x_value)

M_SAMPLING = dict(answer_cap=1024, max_model_len=131072, temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5)
M_THINK = 8000
METHOD = "cbd1_gen_mrl"
M_ACTOR = "M_RL merged_fcr1g17"
D_SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5)
N_ACTION, N_DIGEST = 2, 2
_TOK = {}


def _tok(path):
    if path not in _TOK:
        from dopt.llm import load_tokenizer
        _TOK[path] = load_tokenizer(path)
    return _TOK[path]


def _key(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def _write(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def _restore(path, upto=None, branch=False, actor=None):
    from dopt.episode import Episode
    from dopt.families import make_env
    from dopt.replay import read_log
    recs = read_log(path)[0]
    env = make_env(recs[0]["problem"]["family"])
    ep, mism = Episode.from_log(recs, env, upto=upto, resolve=False, branch=branch, method=METHOD if branch else None,
                                actor=actor)
    if mism:
        raise RuntimeError(f"replay mismatch {mism[:2]}")
    return ep, recs


# ── digest (27B) ──────────────────────────────────────────────────────────────────────────────────────────────────
DIGEST_PROMPT = (
    "Below is the private reasoning an engineer wrote before choosing the next design change in a simulator-driven "
    "design optimisation. Write a short digest of the physical mechanism it relies on: which elements or parameters "
    "matter, how they act on the constraints and the objective, and why the chosen change should help. Write plain "
    "prose in a few sentences. Do not state any predicted number for a simulator output, and do not write the action "
    "itself.\n\nREASONING:\n")


def _sentences(t: str):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", t or "") if s.strip()]


def digest_one(turn, base_url, model):
    from dopt.llm import auth_headers, post_json
    body = {"model": model, "messages": [{"role": "user", "content": DIGEST_PROMPT + (turn.get("reasoning") or "")}],
            "max_tokens": 1024, "seed": int(_key(turn["turn_id"]), 16) & 0x7FFFFFFF, **D_SAMPLING,
            "chat_template_kwargs": {"enable_thinking": False}}
    r = post_json(base_url.rstrip("/") + "/chat/completions", body, auth_headers(), 1800.0, 3600.0)
    raw = (r["choices"][0]["message"].get("content") or "").strip()
    fam = turn["family"]
    keep, drop = [], []
    for s in _sentences(raw):
        (drop if forecast_spans(fam, s) or copies_hint(s, turn.get("action_text") or "") else keep).append(s)
    return {"turn_id": turn["turn_id"], "raw": raw, "digest": " ".join(keep), "dropped": drop}


def run_digest(a):
    from concurrent.futures import ThreadPoolExecutor
    T = [t for t in read_jsonl(a.turns) if t.get("stream") in ("s1", "s2") and t.get("reasoning")]
    od = os.path.join(a.out, "digest")
    os.makedirs(od, exist_ok=True)
    model = os.environ.get("CBD_DIGEST_MODEL", "rl9b")    # the served model name of the 27B servers (98v2's form)
    todo = [t for t in T if not os.path.exists(os.path.join(od, _key(t["turn_id"]) + ".json"))]
    print(f"digest: {len(T)} turns, {len(todo)} to do", flush=True)

    urls = a.base_url.split(",")                            # one URL per server, turns spread round-robin
    url_of = {t["turn_id"]: urls[i % len(urls)] for i, t in enumerate(todo)}

    def one(t):
        try:
            _write(os.path.join(od, _key(t["turn_id"]) + ".json"), digest_one(t, url_of[t["turn_id"]], model))
            return True
        except Exception:                                   # noqa: BLE001
            print("digest error", t["turn_id"], traceback.format_exc()[-800:], flush=True)
            return False
    with ThreadPoolExecutor(a.conc) as ex:
        ok = sum(ex.map(one, todo))
    print(f"digest: {ok} written", flush=True)


# ── M_RL units (worker processes) ─────────────────────────────────────────────────────────────────────────────────
def _actor(base_url, tokp, seed):
    from dopt.llm import LLMActor
    return LLMActor(base_url, "rl9b", _tok(tokp), seed=int(seed), actor_id=M_ACTOR, checkpoint="merged_fcr1g17",
                    keep_token_ids=True, **M_SAMPLING)


def _basin_oracle(ep, n0, inc0):
    """Stream 1's oracle in basin mode: from the start incumbent, or (a crossing start) from the run's own first
    raw-feasible new design; None when the run has no raw-feasible design."""
    import beam_collect as BC
    if inc0 is None:
        cand = sorted((n for n in ep.nodes[n0:] if feas(n)), key=lambda n: (int(n.call), n.id))
        if not cand:
            return None
        inc0 = cand[0].id
    return BC.oracle(ep, n0, inc0)


def paired_unit(task):
    """Gate 2, Stream 1 root: M_RL from the root's start for the 27B trajectory's number of counted calls."""
    import beam_collect as BC
    from dopt.llm import run_llm_episode
    t0 = time.time()
    root = task["root"]
    try:
        actor = _actor(task["base_url"], task["tokenizer"], 700000 + int(task["i"]))
        ep, _ = _restore(root["start_log"], branch=True, actor=actor.meta)
        n0, c0 = len(ep.nodes), int(ep.calls)
        inc0 = root.get("inc0")
        H = int(root["calls_end"]) - int(root["calls_start"])
        if ep.think_budget != M_THINK:
            raise RuntimeError(f"think budget {ep.think_budget}")
        part = task["log"] + ".partial"
        try:
            run_llm_episode(ep, actor, max_new_calls=H, on_decision=lambda r: ep.write(part))
        except Exception:                                   # noqa: BLE001
            ep.fail("harness exception: " + traceback.format_exc()[-1500:])
        ep.write(task["log"])
        if os.path.exists(part):
            os.remove(part)
        if ep.failed:
            return {"root": root["root"], "ok": False, "error": str(ep.failed)[-800:]}
        ep27, _ = _restore(root["traj"])
        out = {"root": root["root"], "ok": True, "family": root["family"], "calls_mrl": int(ep.calls) - c0, "H": H,
               "log": task["log"], "wall_s": round(time.time() - t0, 1)}
        out["X_mrl"] = BC.oracle(ep, n0, None).get("value") if inc0 is None else None
        out["X_27b"] = BC.oracle(ep27, n0, None).get("value") if inc0 is None else None
        out["basin_mrl"] = _basin_oracle(ep, n0, inc0)
        out["basin_27b"] = _basin_oracle(ep27, n0, inc0)
        return out
    except Exception:                                       # noqa: BLE001
        return {"root": root["root"], "ok": False, "error": traceback.format_exc()[-1500:]}


def _hint_messages(msgs, action_text, parent, digest):
    m = [dict(x) for x in msgs]
    i = max(j for j, x in enumerate(m) if x.get("role") == "user")
    block = (f"\n\n{HINT_TAG}\nThe next decision has already been chosen:\nACTION: {action_text}\nPARENT: #{parent}\n")
    if digest:
        block += f"Notes on the physical mechanism behind it:\n{digest}\n"
    block += ("Reason from the design state, the simulator readings and the physics to this decision as if you were "
              "choosing it yourself, then give your answer in the usual format.")
    m[i]["content"] = (m[i].get("content") or "") + block
    return m


def _checks(fam, think_text, think_end, think_n, cap, rationale, action_text, digest, cand_action, cand_parent,
            cand_err, parent, grammar):
    """Every failing check of a candidate, in the order of amendment 10 (empty: the candidate passes)."""
    f = []
    if think_end != "closed":
        f.append(f"think not closed ({think_end})")
    elif think_n > cap:
        f.append(f"think {think_n} > L_cap {cap}")
    for t in (think_text, rationale or ""):
        h = hint_reference(t)
        if h:
            f.append(f"hint reference ({h})")
            break
    for t in (think_text, rationale or ""):
        if copies_hint(t, action_text):
            f.append("hint copied")
            break
        if digest and any(len(s.split()) > 1 and s in t for s in _sentences(digest)):
            f.append("digest sentence copied")
            break
    if not names_action(fam, think_text, action_text):
        f.append("does not name the verb and an element of a+")
    if not (rationale or "").strip():
        f.append("no rationale")
    if cand_err or cand_parent != parent or not same_action(cand_action, action_text, grammar):
        f.append("reply action is not a+")
    return f


def turn_unit(task):
    """Gates 5 and 4 for one turn; with task['reuse'] (a unit file of stage 98v4) its x, y- and Gate 5 drop are kept
    and only Gate 4 runs."""
    from dopt.context import context_record, fit_messages, render_ids
    from dopt.llm import decision_seed
    from dopt.parse import canonical_answer, parse_answer
    turn, tokp = task["turn"], task["tokenizer"]
    tok = _tok(tokp)
    fam = turn["family"]
    out = {"turn_id": turn["turn_id"], "family": fam, "stream": turn["stream"], "phase": turn["phase"],
           "label": turn["label"], "root": turn["root"]}
    try:
        actor = _actor(task["base_url"], tokp, 0)
        ep, _ = _restore(turn["traj"], upto=int(turn["t"]), branch=True, actor=actor.meta)
        if len(ep.records) != int(turn["t"]) or ep.think_budget != M_THINK:
            raise RuntimeError(f"prefix {len(ep.records)} != t {turn['t']} or think budget {ep.think_budget}")
        seed = decision_seed(ep, 0)
        u0 = None
        if task.get("reuse") and os.path.exists(task["reuse"]):
            u0 = json.load(open(task["reuse"]))
            if u0.get("error") or "neg" not in u0 or "x" not in u0:
                u0 = None
        if u0 is not None:
            out["reused"] = True
            out["x"], out["neg"] = u0["x"], u0["neg"]
            msgs = u0["x"]["messages"]
            rep = {"token_ids": u0["neg"]["token_ids"], "think_end": u0["neg"]["think_end"]}
            if (u0.get("drop") or "").startswith("gate5"):
                out["drop"] = u0["drop"]
                return out
        else:
            msgs, k, n = fit_messages(ep, actor.count, actor.max_model_len, ep.think_budget,
                                      actor.answer_cap + len(actor.close_ids))
            ctx = context_record(msgs, k, n)
            # Gate 5: y- = M_RL's reply at x_t, applied by the simulator
            rep = actor.reply(msgs, ep.think_budget, seed)
            rec = ep.step_reply(rep, context=ctx, actor=actor.meta)
            oc = rec.get("outcome") or {}
            neg = {"kind": oc.get("kind"), "action_text": oc.get("action_text"), "parent": oc.get("parent"),
                   "think_end": rep["think_end"], "think_tokens": rep["think_tokens"], "answer": rep["answer"],
                   "reasoning": rep["reasoning"], "token_ids": rep["token_ids"]}
            nd = oc.get("node")
            v_minus, same = None, False
            if oc.get("kind") == "solve" and nd is not None:
                node = ep.nodes[int(nd)]
                neg["feasible"] = feas(node)
                if feas(node):
                    v_minus = x_value(ep, node) if turn["phase"] == "crossing" else basin_value(ep, fam, node)
                same = (oc.get("action_text") or "").strip() == (turn.get("action_text") or "").strip() and \
                    oc.get("parent") == turn.get("parent")
            neg["value"] = v_minus
            out["neg"] = neg
            out["x"] = {"messages": msgs, "k_used": k, "prompt_len": n, "hash": ctx["hash"],
                        "prompt_ids": render_ids(tok, msgs)}
            if same:
                out["drop"] = "gate5 y- is a+ (same action and PARENT)"
                return out
            if v_minus is not None and at_least_as_good(fam, v_minus, turn.get("v_plus")):
                out["drop"] = "gate5 y- reaches a+'s quality"
                return out
        grammar = ep.grammar
        # Gate 4: candidates in sampling order
        cap = int(task["lcap"])
        lead = answer_lead(list(rep["token_ids"]["think"]) + list(rep["token_ids"]["close"]) +
                           list(rep["token_ids"]["answer"]),
                           len(rep["token_ids"]["think"]) + len(rep["token_ids"]["close"]), tok) \
            if rep["think_end"] == "closed" else []
        if not lead:
            lead = tok.encode("\n\n", add_special_tokens=False)
        a_txt, par = turn["action_text"], turn["parent"]
        digest = task.get("digest") or ""
        cands = []
        plan = [("action", None)] * N_ACTION + [("digest", digest)] * N_DIGEST + [("z27b", None)]
        for j, (kind, dg) in enumerate(plan):
            c = {"j": j, "kind": kind}
            if kind == "digest" and not dg:
                c["fail"] = "no digest"
                cands.append(c)
                continue
            if kind == "z27b":
                th = turn.get("reasoning") or ""
                tids = tok.encode(th, add_special_tokens=False)
                pa = parse_answer(turn.get("answer") or "")
                rat = pa.get("rationale") or ""
                c.update(think_tokens=len(tids), think_end=turn.get("think_end"), rationale=rat)
                c["fails"] = _checks(fam, th, turn.get("think_end"), len(tids), cap, rat, a_txt, None,
                                     pa.get("action_text"), pa.get("parent"), pa.get("error"), par, grammar)
                c["fail"] = c["fails"][0] if c["fails"] else None
                if c["fail"] is None:
                    ans = lead + tok.encode(canonical_answer(rat, a_txt, par), add_special_tokens=False) + \
                        [actor.im_end]
                    c["pos"] = side(tids, True, actor.close_ids, actor.think_end, ans)
                cands.append(c)
                if c["fail"] is None:
                    break
                continue
            hm = _hint_messages(msgs, a_txt, par, dg)
            r2 = actor.reply(hm, cap, seed + 1000 + 2 * j)
            pa = parse_answer(r2["answer"])
            rat = pa.get("rationale") or ""
            c.update(think_tokens=r2["think_tokens"], think_end=r2["think_end"], answer=r2["answer"],
                     think=r2["reasoning"], action=pa.get("action_text"), parent=pa.get("parent"),
                     parse_error=pa.get("error"))
            c["fails"] = _checks(fam, r2["reasoning"], r2["think_end"], r2["think_tokens"], cap, rat, a_txt, dg,
                                 pa.get("action_text"), pa.get("parent"), pa.get("error"), par, grammar)
            c["fail"] = c["fails"][0] if c["fails"] else None
            if c["fail"] is None:
                ti = r2["token_ids"]
                if (pa.get("action_text") or "").strip() == a_txt.strip() and pa.get("parent") == par \
                        and not pa.get("error"):
                    ans, c["answer_form"] = list(ti["answer"]), "verbatim"
                else:
                    ans = answer_lead(list(ti["think"]) + list(ti["close"]) + list(ti["answer"]),
                                      len(ti["think"]) + len(ti["close"]), tok) or lead
                    ans = ans + tok.encode(canonical_answer(rat, a_txt, par), add_special_tokens=False) + [actor.im_end]
                    c["answer_form"] = "rationale + canonical a+"
                c["pos"] = side(list(ti["think"]), True, actor.close_ids, actor.think_end, ans)
            cands.append(c)
            if c["fail"] is None:
                break
        out["candidates"] = [{k2: v for k2, v in c.items() if k2 not in ("pos",)} for c in cands]
        win = next((c for c in cands if c.get("fail") is None), None)
        if win is None:
            out["drop"] = "gate4 no candidate passes"
            return out
        ti = rep["token_ids"]
        out["pos"] = win["pos"]
        out["pos_kind"] = win["kind"]
        out["neg_side"] = side(list(ti["think"]), rep["think_end"] == "closed", actor.close_ids, actor.think_end,
                               list(ti["answer"]))
        out["admit45"] = True
        return out
    except Exception:                                       # noqa: BLE001
        out["error"] = traceback.format_exc()[-1500:]
        return out


def run_mrl(a):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    lcap = {f: v["L_cap"] for f, v in json.load(open(a.lcap))["families"].items()}
    T = [t for t in read_jsonl(a.turns) if t.get("stream") in ("s1", "s2")]
    R = [r for r in read_jsonl(a.roots) if r.get("admitted") and r.get("stream") == "s1"]
    dg = {}
    for base in [x for x in (a.reuse, a.out) if x]:          # digests: stage 98v4's, then any written here
        dd = os.path.join(base, "digest")
        for p in (os.path.join(dd, f) for f in os.listdir(dd) if f.endswith(".json")) if os.path.isdir(dd) else []:
            d = json.load(open(p))
            dg[d["turn_id"]] = d.get("digest") or ""
    for sub in ("paired", "paired_logs", "turns"):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    jobs = []
    urls = a.base_url.split(",")                            # one URL per server, units spread round-robin
    import shutil
    n_reused = Counter()
    for i, r in enumerate(R):                               # Gate 2 rollouts first: the longest units
        fp = os.path.join(a.out, "paired", r["root"] + ".json")
        old = os.path.join(a.reuse, "paired", r["root"] + ".json") if a.reuse else None
        if not os.path.exists(fp) and old and os.path.exists(old):
            shutil.copyfile(old, fp + ".tmp")               # stage 98v4's paired rollout, kept as written
            os.replace(fp + ".tmp", fp)
            n_reused["paired"] += 1
        if not os.path.exists(fp):
            jobs.append(("paired", fp, {"root": r, "i": i, "base_url": urls[len(jobs) % len(urls)], "tokenizer": a.tokenizer,
                                        "log": os.path.join(a.out, "paired_logs", r["root"] + ".jsonl")}))
    for t in T:
        fp = os.path.join(a.out, "turns", _key(t["turn_id"]) + ".json")
        pp = os.path.join(a.out, "paired", t["root"] + ".json")
        if t["stream"] == "s1" and os.path.exists(pp):      # Gate 2 already decided against the turn: no unit
            pr = json.load(open(pp))
            if pr.get("ok") and not _gate2_ok(t, pr):
                n_reused["s1 turns failing Gate 2 (no unit)"] += 1
                continue
        if not os.path.exists(fp):
            old = os.path.join(a.reuse, "turns", _key(t["turn_id"]) + ".json") if a.reuse else None
            if old and os.path.exists(old):
                n_reused["turn units of 98v4"] += 1
            jobs.append(("turn", fp, {"turn": t, "base_url": urls[len(jobs) % len(urls)], "tokenizer": a.tokenizer,
                                      "lcap": lcap.get(t["family"], 6400), "digest": dg.get(t["turn_id"], ""),
                                      "reuse": old if old and os.path.exists(old) else None}))
    print(f"mrl: {len(R)} paired roots, {len(T)} turns; {len(jobs)} units to do; reused {dict(n_reused)}", flush=True)
    stop = os.environ.get("CBD_STOP_FILE")
    with ProcessPoolExecutor(a.conc, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(paired_unit if k == "paired" else turn_unit, task): (k, fp) for k, fp, task in jobs}
        done = 0
        for f in as_completed(futs):
            k, fp = futs[f]
            res = f.result()
            if (k == "paired" and res.get("ok")) or (k == "turn" and not res.get("error")):
                _write(fp, res)                         # failed units are not written: a rerun retries them
            if res.get("error"):
                print(k, "error", res.get("root") or res.get("turn_id"), str(res["error"])[-400:], flush=True)
            done += 1
            if done % 20 == 0:
                print(f"mrl: {done}/{len(jobs)} units", flush=True)
            if stop and os.path.exists(stop):
                print("mrl: stop file present, cancelling the rest", flush=True)
                for g in futs:
                    g.cancel()
                break
    print("mrl: end", flush=True)


# ── assemble (CPU) ────────────────────────────────────────────────────────────────────────────────────────────────
def _beats(fam, m, b):
    """Gate 2: the 27B value strictly beats M_RL's paired value (beam_collect's gain rule, M_RL as the reference)."""
    import beam_collect as BC
    if b is None or b.get("value") is None:
        return False
    if m is None or m.get("value") is None:
        return True
    mv, bv = float(m["value"]), float(b["value"])
    if fam == "T1pub":
        return bv > mv
    if fam == "T4":
        r = b.get("residual")
        return (mv - bv) > (float(r) if r is not None else 0.0)
    s = float(b.get("s_P") or 0.0)
    return s > 0.0 and (mv - bv) / s > BC.T3_TOL


def _mask_side(fam, sd, tok, st):
    """Amendment 10.1: forecast tokens get mask 0 (mask0 = the side's mask before, fmask = the forecast mask)."""
    fm = forecast_mask(fam, sd, tok)
    m0 = list(sd.get("mask0") or sd["mask"])
    sd["mask0"], sd["fmask"] = m0, fm
    sd["mask"] = [int(x) * int(y) for x, y in zip(m0, fm)]
    z = int(sd["z_len"])
    st["think tokens"] += sum(m0[:z])
    st["think tokens masked"] += sum(1 for x, y in zip(m0[:z], fm[:z]) if x and not y)
    st["answer tokens"] += sum(m0[z:])
    st["answer tokens masked"] += sum(1 for x, y in zip(m0[z:], fm[z:]) if x and not y)
    return sd


def _gate2_ok(t, p) -> bool:
    if t["phase"] == "crossing":
        return p.get("X_27b") is not None and float(p["X_27b"]) > float(p.get("X_mrl") or 0.0)
    return _beats(t["family"], p.get("basin_mrl"), p.get("basin_27b"))


def run_assemble(a):
    tok = _tok(a.tokenizer)
    msk = defaultdict(Counter)
    g4 = defaultdict(Counter)
    T = {t["turn_id"]: t for t in read_jsonl(a.turns) if t.get("stream") in ("s1", "s2")}
    roots = {r["root"]: r for r in read_jsonl(a.roots)}
    gate = defaultdict(Counter)
    pairs = []
    paired = {}
    for r in roots.values():
        fp = os.path.join(a.out, "paired", r["root"] + ".json")
        if os.path.exists(fp):
            paired[r["root"]] = json.load(open(fp))
    for tid, t in T.items():
        fam = t["family"]
        gate[fam]["gates1-3 turns"] += 1
        # Gate 2 (Stream 1 against M_RL's paired rollout)
        if t["stream"] == "s1":
            p = paired.get(t["root"])
            if p is None or not p.get("ok"):
                gate[fam]["gate2 paired rollout missing"] += 1
                continue
            if not _gate2_ok(t, p):
                gate[fam][f"gate2 {t['phase']} not above M_RL"] += 1
                continue
        gate[fam]["gate2 pass"] += 1
        fp = os.path.join(a.out, "turns", _key(tid) + ".json")
        if not os.path.exists(fp):
            gate[fam]["gates4-5 not run"] += 1
            continue
        u = json.load(open(fp))
        if u.get("error"):
            gate[fam]["gates4-5 error"] += 1
            continue
        if "candidates" in u:                               # Gate 4 ran on this turn
            g4[fam]["turns"] += 1
            g4[fam]["turns passed"] += 0 if u.get("drop") else 1
            for c in u.get("candidates") or []:
                g4[fam]["candidates"] += 1
                fs = c.get("fails") or ([c["fail"]] if c.get("fail") else [])
                if fs:
                    g4[fam]["first fail: " + fs[0].split(" (")[0].split(" >")[0]] += 1
                for x in fs:
                    g4[fam]["fails check: " + x.split(" (")[0].split(" >")[0]] += 1
        if u.get("drop"):
            gate[fam][u["drop"]] += 1
            continue
        pos = _mask_side(fam, u["pos"], tok, msk[f"{fam}|{t['stream']}|pos"])
        neg = _mask_side(fam, u["neg_side"], tok, msk[f"{fam}|{t['stream']}|neg"])
        zp, ap = span_tokens(pos)
        zn, an = span_tokens(neg)
        if min(zp, ap, an) <= 0:
            gate[fam]["empty span after the forecast mask"] += 1
            continue
        gate[fam][f"kept ({u['pos_kind']})"] += 1
        pairs.append({"pair_id": f"{t['stream']}|{tid}", "stream": t["stream"], "family": fam, "phase": t["phase"],
                      "label": t["label"], "root": t["root"], "prompt_ids": u["x"]["prompt_ids"], "pos": pos,
                      "neg": neg, "a_plus": ap,
                      "source": {"turn_id": tid, "pos_kind": u["pos_kind"], "ctx_hash": u["x"]["hash"],
                                 "action_text": t["action_text"], "parent": t["parent"],
                                 "neg_action": u["neg"].get("action_text"), "neg_kind": u["neg"].get("kind"),
                                 "neg_think_end": u["neg"].get("think_end")}})
    if a.s3 and os.path.exists(a.s3):
        for p in read_jsonl(a.s3):
            f = p["family"]
            p["pos"] = _mask_side(f, p["pos"], tok, msk[f"{f}|s3|pos"])
            p["neg"] = _mask_side(f, p["neg"], tok, msk[f"{f}|s3|neg"])
            zp, ap = span_tokens(p["pos"])
            zn, an = span_tokens(p["neg"])
            if min(zp, ap, an) <= 0:
                gate[f]["s3 empty span after the forecast mask"] += 1
                continue
            p["a_plus"] = ap
            gate[f]["s3 kept"] += 1
            pairs.append(p)
    tmp = os.path.join(a.out, "pairs.jsonl.tmp")
    with open(tmp, "w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    os.replace(tmp, os.path.join(a.out, "pairs.jsonl"))
    fam_n = Counter(p["family"] for p in pairs)
    st_n = Counter(f"{p['family']}|{p['stream']}" for p in pairs)
    summ = {"pairs": len(pairs), "by_family": dict(fam_n), "by_family_stream": dict(st_n),
            "gates": {f: dict(sorted(c.items())) for f, c in gate.items()},
            "gate4": {f: dict(sorted(c.items())) for f, c in g4.items()},
            "forecast_mask": {k: dict(c) for k, c in sorted(msk.items())}}
    _write(os.path.join(a.out, "counts.json"), summ)
    print(json.dumps(summ, indent=1))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["digest", "mrl", "assemble"])
    p.add_argument("--turns", required=True)
    p.add_argument("--roots")
    p.add_argument("--out", required=True)
    p.add_argument("--base-url")                            # comma-separated: one URL per server
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--lcap")
    p.add_argument("--s3")
    p.add_argument("--reuse")                               # stage 98v4's gen dir (amendment 10: Gate 4 redone only)
    p.add_argument("--conc", type=int, default=32)
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    {"digest": run_digest, "mrl": run_mrl, "assemble": run_assemble}[a.phase](a)


if __name__ == "__main__":
    sys.exit(main())
