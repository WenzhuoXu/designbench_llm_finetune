"""lab27 step 6, T1pub rows (coordinator 12-13 17:0x): the round-5 row builder (build_rows_s5.py; every screening step
unchanged: S both-rule states, P parent path, E1-E5, A1-A5, H context hash) with family T1pub, then the row-as-data
checks of binding rule 3 on every row that passed the screening.
P on repair states (--p-rule held, default): round 5's P follows the parent path to the continuation's end incumbent
(the feasible design held). A repair continuation that holds no feasible design at its window's end has no incumbent,
and lab27_reward's repair cell pays on the held state min V over the held designs; P then follows the parent path to
the first node attaining that minimum. Where an incumbent exists the rule is round 5's, unchanged (--p-rule incumbent
= round 5 literally: no row from a repair continuation that ends infeasible).
  R1 shipped prompt: the episode restored from the log up to the decision (Episode.from_log, resolve=False, no mismatch)
     with the shipped harness gives build_messages(ep, k_used) equal to the row's request messages, its hash equal to
     the context hash stored for that decision, and render_ids (9B template, preserve_thinking False) equal to the
     row's prompt_ids.
  R2 stored reply unchanged: the row's reasoning equals the stored reply's reasoning (stripped), its answer equals the
     stored shown answer (the harness's record of the turn: canonical_answer of the parsed reply), and completion_ids
     equal the 9B tokenization of reasoning + "\\n</think>\\n\\n" + answer + "<|im_end|>".
  R3 env accepts the action: parse_answer(stored answer) without error, the parent node exists in the restored state,
     parse_action(action_text, the env's grammar) without error, env.apply(parent design, action) gives a design, that
     design is new to the state (not a revisit), and canonical_answer(rationale, action.text(), parent) equals the
     stored shown answer.
  R4 no literal '/think' in any assistant turn of the row (history and target; content and reasoning).
  R5 one target per state: rows sharing a prompt (same prompt_ids) with different completion_ids: the first row
     (the --other-rows file first, then this builder's order) is kept and the later ones are dropped; a row identical
     to an --other-rows row (same prompt and completion) is dropped too.
A row failing a check is dropped and counted (drops.jsonl: the step that removed it). Rows keep their bytes from
lab27_score.py apart from the fields the round-5 builder sets (printout removed; source, lab27_round, domain last) and
t1c_phase / t1c_problem (the state's phase and circuit, information).

  PYTHONPATH=<harness with T1pub> $DOPT_PY build_rows_t1c.py --score DIR --states STATES_SCORE --out OUTDIR \
      --tokenizer 9B_DIR [--other-rows ROWS.jsonl]
Writes OUTDIR/rows_t1c.jsonl, drops.jsonl, report.json, report.md, heads.md.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os

KEEP_KINDS = ("solve", "divergence", "archive")
MAX_TOK = 65536
ANSWER_CAP = 1024
FAMS = ("T1pub",)
STEPS = ["S_both_rule_replies", "P_parent_path", "E1_kind", "E2_forced_close", "E3_empty", "A1_finish_reason",
         "A2_special_tokens", "A3_language_mixing", "A4_self_naming", "A5_9b_lengths", "E4_over_65536",
         "E5_duplicate", "H_context_hash", "R1_shipped_prompt", "R2_reply_unchanged", "R3_env_accepts",
         "R4_no_think_literal", "R5_one_target_per_state"]


def q(xs, p):
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(p * (len(s) - 1))))]


def msg_hash(msgs):
    return hashlib.sha256(json.dumps(msgs, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def ids_hash(ids):
    return hashlib.sha1(json.dumps(ids).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", required=True)
    ap.add_argument("--states", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--other-rows", default=None)
    ap.add_argument("--p-rule", choices=("held", "incumbent"), default="held")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from transformers import AutoTokenizer
    from dopt.accept import DEFAULT_SPECIAL, _SCRIPT, _SELF
    from dopt import context as dctx
    from dopt.context import build_messages, cfg_of, render_ids
    from dopt.episode import Episode
    from dopt.families import make_env
    from dopt.parse import canonical_answer, parse_action, parse_answer
    from dopt.replay import read_log
    from lab27_reward import design_violation
    dctx.TEMPLATE_KWARGS.clear()
    dctx.TEMPLATE_KWARGS.update({"preserve_thinking": False})        # lab27_score.py's row rendering
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    ntok = lambda s: len(tok.encode(s, add_special_tokens=False))

    S = {}
    for line in open(a.states, encoding="utf-8"):
        if line.strip():
            e = json.loads(line)
            S[e["sid"]] = e
    key_of = lambda sid: (S[sid]["problem_id"].replace("T1pub_", ""), S[sid]["phase"])
    cnt = {s: collections.Counter() for s in STEPS}                  # key (circuit, phase)
    st_n, st_both, st_either = collections.Counter(), collections.Counter(), collections.Counter()
    sd = a.score
    both = set()
    for line in open(os.path.join(sd, "states_scored.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        if r["family"] not in FAMS:
            continue
        k = key_of(r["sid"])
        st_n[k] += 1
        bu = max(r["U_cs3"])
        nw = sum(1 for x in r["U_g27"] if x > bu + 1e-12)
        st_either[k] += nw >= 1
        if nw == 2:
            both.add(r["sid"])
            st_both[k] += 1
    env = make_env("T1pub")
    cont, dinfo, logs = {}, {}, {}
    path_info = collections.Counter()
    for line in open(os.path.join(sd, "continuations.jsonl"), encoding="utf-8"):
        c = json.loads(line)
        if c.get("actor") == "g27" and c.get("sid") in both and not c.get("error"):
            cont[(c["sid"], c["sample"])] = c
    for (sid, j), c in cont.items():
        recs = read_log(c["path"])[0]
        logs[(sid, j)] = [dict(x) for x in recs]
        decs = [x for x in recs if x.get("type") == "decision"]
        ts = [x["t"] for x in c["replies"]]
        if not ts:
            continue
        creator = {}
        for t in ts:
            o = decs[t].get("outcome") or {}
            if o.get("node") is not None and o.get("kind") != "revisit":
                creator[o["node"]] = t
        end_inc = decs[max(ts)].get("incumbent")
        if end_inc is None and a.p_rule == "held":
            # repair cell: no feasible design held, the held state is min V over the held designs
            # (lab27_reward.held_state); its design is the first node attaining that minimum
            ep_end, _mm = Episode.from_log([dict(x) for x in recs], env, upto=max(ts) + 1, resolve=False)
            n_c = len(ep_end.problem.get("constraints") or [])
            vs = [design_violation(nd.result, n_c) for nd in ep_end.nodes]
            end_inc = ep_end.nodes[min(range(len(vs)), key=lambda i: (vs[i], i))].id
            path_info["end_held_design_by_min_V"] += 1
        on, n = set(), end_inc
        while n in creator:
            on.add(creator[n])
            n = (decs[creator[n]].get("outcome") or {}).get("parent")
        path_info["continuations"] += 1
        path_info["end_incumbent_made_in_window"] += end_inc in creator
        path_info["window_replies"] += len(ts)
        path_info["path_replies"] += len(on)
        tb = int(recs[0].get("think_budget_tokens") or 8000)
        for t in ts:
            rep = decs[t].get("reply") or {}
            ctx = decs[t].get("context") or {}
            dinfo[(sid, j, t)] = {"on_path": t in on, "finish_reason": rep.get("finish_reason"),
                                  "answer": rep.get("answer") or "", "reasoning": rep.get("reasoning") or "",
                                  "shown": decs[t].get("shown") or "", "hash": ctx.get("hash"),
                                  "k_used": ctx.get("k_used"), "think_budget": tb}
    # R5 reference: the other rows' prompts and targets
    other = {}
    if a.other_rows:
        with open(a.other_rows, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    other.setdefault(ids_hash(r["prompt_ids"]), set()).add(ids_hash(r["completion_ids"]))
    seen, kept_prompt = set(), {}
    kept = []
    shown_rewritten = collections.Counter()
    drops = open(os.path.join(a.out, "drops.jsonl"), "w", encoding="utf-8", newline="\n")
    with open(os.path.join(sd, "rows_g27_win.jsonl"), encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("family_id") not in FAMS or r.get("sid") not in both:
                continue
            key = key_of(r["sid"])
            di = dinfo.get((r["sid"], r["sample"], r["j"]))
            ident = {"sid": r["sid"], "sample": r["sample"], "j": r["j"], "circuit": key[0], "phase": key[1]}

            def drop(step, **kw):
                drops.write(json.dumps({**ident, "removed_by": step, **kw}) + "\n")
            cnt["S_both_rule_replies"][key] += 1
            if di is None:
                drop("P_parent_path", why="decision not in the window record")
                continue
            if not di["on_path"]:
                drop("P_parent_path")
                continue
            cnt["P_parent_path"][key] += 1
            if r.get("kind") not in KEEP_KINDS:
                drop("E1_kind", kind=r.get("kind"))
                continue
            cnt["E1_kind"][key] += 1
            if r.get("forced_close"):
                drop("E2_forced_close")
                continue
            cnt["E2_forced_close"][key] += 1
            asst = r["messages"][-1]
            rs = (asst.get("reasoning_content") or "").strip()
            shown = (asst.get("content") or "").strip()
            ans = di["answer"]
            if asst.get("role") != "assistant" or not rs or not shown:
                drop("E3_empty")
                continue
            cnt["E3_empty"][key] += 1
            if di["finish_reason"] != "stop":
                drop("A1_finish_reason", finish_reason=di["finish_reason"])
                continue
            cnt["A1_finish_reason"][key] += 1
            sp = next((s for s in DEFAULT_SPECIAL if s in rs or s in ans or s in shown), None)
            if sp is not None:
                drop("A2_special_tokens", string=sp)
                continue
            cnt["A2_special_tokens"][key] += 1
            if _SCRIPT.search(rs) or _SCRIPT.search(ans) or _SCRIPT.search(shown):
                drop("A3_language_mixing")
                continue
            cnt["A3_language_mixing"][key] += 1
            if _SELF.search(rs) or _SELF.search(ans) or _SELF.search(shown):
                drop("A4_self_naming")
                continue
            cnt["A4_self_naming"][key] += 1
            t9, a9 = ntok(rs + "\n</think>"), ntok(ans.strip() + "<|im_end|>")
            if t9 > di["think_budget"] or a9 > ANSWER_CAP:
                drop("A5_9b_lengths", think_9b=t9, answer_9b=a9)
                continue
            cnt["A5_9b_lengths"][key] += 1
            pl, cl = len(r["prompt_ids"]), len(r["completion_ids"])
            if pl + cl > MAX_TOK:
                drop("E4_over_65536", tokens=pl + cl)
                continue
            cnt["E4_over_65536"][key] += 1
            h = hashlib.sha1((json.dumps(r["prompt_ids"]) + "|" + json.dumps(r["completion_ids"])).encode()).hexdigest()
            if h in seen:
                drop("E5_duplicate")
                continue
            seen.add(h)
            cnt["E5_duplicate"][key] += 1
            req = r["messages"][:-1]
            if di["hash"] is None or msg_hash(req) != di["hash"]:
                drop("H_context_hash", stored_hash=di["hash"] is not None, stored_k_used=di["k_used"])
                continue
            cnt["H_context_hash"][key] += 1
            # R1 shipped prompt
            recs = logs[(r["sid"], r["sample"])]
            ep_t, mm = Episode.from_log([dict(x) for x in recs], env, upto=r["j"], resolve=False)
            k = int(di["k_used"]) if di["k_used"] is not None else int(cfg_of(ep_t)["k_recent"])
            msgs = build_messages(ep_t, k)
            why = ("restore mismatch" if mm else "messages differ" if msg_hash(msgs) != msg_hash(req) else
                   "hash differs" if msg_hash(msgs) != di["hash"] else
                   "prompt_ids differ" if render_ids(tok, msgs) != r["prompt_ids"] else None)
            if why:
                drop("R1_shipped_prompt", why=why)
                continue
            cnt["R1_shipped_prompt"][key] += 1
            # R2 stored reply unchanged
            comp = tok.encode(rs + "\n</think>\n\n" + shown + "<|im_end|>", add_special_tokens=False)
            why = ("reasoning differs" if rs != di["reasoning"].strip() else
                   "answer differs from the stored shown answer" if shown != di["shown"].strip() else
                   "completion_ids differ" if comp != r["completion_ids"] else None)
            if why:
                drop("R2_reply_unchanged", why=why)
                continue
            cnt["R2_reply_unchanged"][key] += 1
            # R3 env accepts the action from that state
            parsed = parse_answer(ans)
            why = None
            if parsed["error"]:
                why = "parse_answer: %s" % parsed["error"]
            elif not isinstance(parsed["parent"], int) or not 0 <= parsed["parent"] < len(ep_t.nodes):
                why = "parent #%s not in the state" % parsed["parent"]
            else:
                act, err = parse_action(parsed["action_text"], ep_t.grammar)
                if err:
                    why = "parse_action: %s" % err
                else:
                    design, w = env.apply(ep_t.nodes[parsed["parent"]].design, act)
                    if design is None:
                        why = "env.apply refused: %s" % w
                    elif env.key(design) in ep_t.by_key:
                        why = "design already in the state (revisit)"
                    elif canonical_answer(parsed["rationale"], act.text(), parsed["parent"]).strip() != shown:
                        why = "shown answer is not the canonical render of the accepted action"
            if why:
                drop("R3_env_accepts", why=str(why)[:300])
                continue
            cnt["R3_env_accepts"][key] += 1
            shown_rewritten[key] += shown != ans.strip()
            # R4 no literal '/think' in an assistant turn
            if any(m.get("role") == "assistant" and ("/think" in (m.get("content") or "")
                                                     or "/think" in (m.get("reasoning_content") or ""))
                   for m in r["messages"]):
                drop("R4_no_think_literal")
                continue
            cnt["R4_no_think_literal"][key] += 1
            kept.append((key, r, t9, pl, cl, ident))
    # R5 one target per state (the --other-rows file first, then this builder's order)
    out_g = open(os.path.join(a.out, "rows_t1c.jsonl"), "w", encoding="utf-8", newline="\n")
    pl_k, cl_k = collections.defaultdict(list), collections.defaultdict(list)
    heads = []
    for key, r, t9, pl, cl, ident in kept:
        ph, ch = ids_hash(r["prompt_ids"]), ids_hash(r["completion_ids"])
        if ph in other:
            drops.write(json.dumps({**ident, "removed_by": "R5_one_target_per_state",
                                    "why": "same prompt as an --other-rows row" + (
                                        " with the same target" if ch in other[ph] else " with a different target")}) + "\n")
            continue
        if ph in kept_prompt and kept_prompt[ph] != ch:
            drops.write(json.dumps({**ident, "removed_by": "R5_one_target_per_state",
                                    "why": "same prompt as an earlier T1pub row with a different target"}) + "\n")
            continue
        kept_prompt[ph] = ch
        cnt["R5_one_target_per_state"][key] += 1
        drops.write(json.dumps({**ident, "removed_by": "kept"}) + "\n")
        if len(r["mask"]) != cl or not cl:
            raise SystemExit("row %s j %s: mask/completion length mismatch" % (r.get("sid"), r.get("j")))
        if not tok.decode(r["prompt_ids"][-4:]).endswith("<think>\n"):
            raise SystemExit("row %s j %s: prompt does not end with '<think>\\n'" % (r.get("sid"), r.get("j")))
        r.pop("printout", None)
        d = r.pop("domain", r["family_id"])
        r["source"] = "lab27_g27_both_path"
        r["lab27_round"] = "t1c"
        r["t1c_problem"] = S[r["sid"]]["problem_id"]
        r["t1c_phase"] = S[r["sid"]]["phase"]
        r["domain"] = d                                       # last key: sft_rows.RowFile reads the last "domain"
        out_g.write(json.dumps(r) + "\n")
        pl_k[key].append(pl)
        cl_k[key].append(cl)
        if len(heads) < 2:
            msgs = r["messages"]
            users = [m for m in msgs if m["role"] == "user"]
            heads.append({"sid": r["sid"], "sample": r["sample"], "j": r["j"], "key": key, "prompt_tokens": pl,
                          "completion_tokens": cl, "system_head": msgs[0]["content"][:400],
                          "last_user_tail": users[-1]["content"][-500:] if users else None,
                          "reasoning_head": msgs[-1]["reasoning_content"][:500], "content": msgs[-1]["content"][:600]})
    out_g.close()
    drops.close()
    keys = sorted(set(st_n) | set(k for c in cnt.values() for k in c))
    n_rows = sum(len(v) for v in pl_k.values())
    tok_all = sum(sum(v) for v in pl_k.values()) + sum(sum(v) for v in cl_k.values())
    rep = {"score": sd, "states": {"%s|%s" % k: {"scored": st_n[k], "both_rule": st_both[k], "either": st_either[k]}
                                   for k in keys},
           "path": dict(path_info),
           "after_step": {s: {"%s|%s" % k: v for k, v in sorted(cnt[s].items())} for s in STEPS},
           "dropped_by_step": {s: sum(cnt[STEPS[i - 1]].values()) - sum(cnt[s].values())
                               for i, s in enumerate(STEPS) if i > 0},
           "shown_differs_from_raw_answer_kept": {"%s|%s" % k: v for k, v in sorted(shown_rewritten.items())},
           "rows": n_rows, "tokens": tok_all, "supervised_tokens": sum(sum(v) for v in cl_k.values()),
           "rows_by_cell": {"%s|%s" % k: len(pl_k[k]) for k in keys if pl_k[k]},
           "tokens_by_cell": {"%s|%s" % k: sum(pl_k[k]) + sum(cl_k[k]) for k in keys if pl_k[k]},
           "prompt_p50": q([x for v in pl_k.values() for x in v], .5),
           "completion_p50": q([x for v in cl_k.values() for x in v], .5)}
    json.dump(rep, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    L = ["# lab27 step 6, T1pub rows: report", "", "Score dir: %s" % sd, "",
         "| circuit | phase | states scored | both rule | either sample | rows kept | tokens |", "|---|---|---|---|---|---|---|"]
    for k in keys:
        L.append("| %s | %s | %d | %d | %d | %d | %d |" % (k[0], k[1], st_n[k], st_both[k], st_either[k], len(pl_k[k]),
                                                         sum(pl_k[k]) + sum(cl_k[k])))
    L.append("| all | | %d | %d | %d | %d | %d |" % (sum(st_n.values()), sum(st_both.values()), sum(st_either.values()),
                                                      n_rows, tok_all))
    L += ["", "P rule: %s. Continuations %d; end held design taken as the min-V node (no incumbent) %d; end held design "
          "made inside the window %d; window replies %d; on the PARENT path %d." % (
        a.p_rule, path_info["continuations"], path_info["end_held_design_by_min_V"],
        path_info["end_incumbent_made_in_window"], path_info["window_replies"],
        path_info["path_replies"]), "", "## Rows after each step", "", "| step | rows after | dropped by the step |",
        "|---|---|---|"]
    for i, s in enumerate(STEPS):
        L.append("| %s | %d | %s |" % (s, sum(cnt[s].values()), "" if i == 0 else rep["dropped_by_step"][s]))
    L += ["", "Kept rows whose shown answer (the harness's canonical render) differs from the raw answer text: %d." %
          sum(shown_rewritten.values())]
    open(os.path.join(a.out, "report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    H = ["# First two T1pub rows", ""]
    for h in heads:
        H += ["## %s sample %s decision %s (%s %s; prompt %d tok, completion %d tok)" % (
            h["sid"], h["sample"], h["j"], h["key"][0], h["key"][1], h["prompt_tokens"], h["completion_tokens"]), "",
            "System head:", "```", h["system_head"], "```", "Last user turn, tail:", "```", h["last_user_tail"] or "",
            "```", "Target, reasoning head:", "```", h["reasoning_head"], "```", "Target, answer:", "```", h["content"],
            "```", ""]
    open(os.path.join(a.out, "heads.md"), "w", encoding="utf-8").write("\n".join(H) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
