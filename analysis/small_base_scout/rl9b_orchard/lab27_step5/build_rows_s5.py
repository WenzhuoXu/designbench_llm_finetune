"""lab27 step 5, group A (coordinator 12-13): build_rows_s2.py with the families T4 and T2pub (round 5 on rev2 and
T2pub), the step counts and state table keyed by family, and no mix-in (--rows-r3 optional; groups B and C come from
s5_rows_bc.py). Every rule below unchanged.

lab27 step 2 rows, amended (coordinator 12-12 after the independent reading analysis/b27_eval_20261207/
attack_lab27_step2_20261212.md, section F; recipe lab27_step2_recipe_20261211.md sections 1-2). CPU only, no solver.

Screened rows, T4 only. Per score dir (one lab27 round: states_scored.jsonl, continuations.jsonl, rows_g27_win.jsonl of
lab27_score.py, and the continuations' episode logs named in continuations.jsonl):
  S  states: the T4 states where BOTH 27B continuations end strictly above every cs3 sibling
     (U_g27[j] > max(U_cs3) + 1e-12 for j = 0 and 1: lab27_score.py's own win test, applied to both samples).
  P  row unit: the replies of those continuations on the PARENT path to the continuation's end incumbent (the incumbent
     recorded after the last decision of its 6-call / 12-decision window): the decision that created the end incumbent
     and the decisions that created each of its ancestors inside the window. The continuation's other replies are not
     rows (their misses stay in the history the kept replies answer).
  then, in this order:
  E1 kind not in {solve, divergence, archive}                       (dopt/episode.py _record eligibility)
  E2 forced close                                                    (dopt/rows.py: natural closes only)
  E3 empty reasoning or empty shown answer
  A1 answer finish_reason not "stop"                                 (dopt/accept.py:5)
  A2 a think tag or Qwen special-token string in the reasoning, the raw answer or the shown answer   (accept.py:12-13)
  A3 language mixing: CJK, kana, Hangul, Cyrillic, Arabic, Hebrew, Thai or Devanagari characters     (accept.py:14)
  A4 teacher self-naming                                                                             (accept.py:14-15)
  A5 9B-tokenizer length of reasoning.strip()+"\\n</think>" over the episode's think budget (8,000), or of
     answer.strip()+"<|im_end|>" over the answer cap (1,024, lab27_collect.py:173)                   (accept.py:16-18)
  E4 prompt + completion over 65,536 tokens                          (cs3 rounds' length rule)
  E5 duplicate (same prompt_ids and completion_ids; first kept)
  H  sha256 of the rebuilt request messages (the row's messages without the target, json.dumps(ensure_ascii=False,
     sort_keys=True), dopt/context.py context_record) differs from the context hash stored in the log for that decision.
     For each such row the rebuild is repeated at k = 0..3 (Episode.from_log + build_messages) to state why.
  The regexes and special-token list are the harness's own (dopt.accept _SCRIPT, _SELF, DEFAULT_SPECIAL).
Mix-in (coordinator 12-12, final): every rows_r3.jsonl line (13,578, bytes unchanged), T4 improve included; the screened
rows are added to round 3's row set (round 2's precedent: every earlier row retrained together with the new rows).

  PYTHONPATH=<harness 55159df> $DOPT_PY build_rows_s2.py --score DIR[,DIR2] --rows-r3 rows_r3.jsonl --out OUTDIR \
      --tokenizer 9B_DIR
Writes OUTDIR/rows_s2.jsonl (screened rows, then mix-in; the trainer shuffles), rows_s2_g27.jsonl, rows_s2_mix.jsonl,
drops.jsonl (one line per screened candidate reply: step that removed it, or "kept"), report.json, report.md, heads.md.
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
FAMS = ("T4", "T2pub")
BINS = ("6-10", "11-20", "21-30", "31-39")
STEPS = ["S_both_rule_replies", "P_parent_path", "E1_kind", "E2_forced_close", "E3_empty", "A1_finish_reason",
         "A2_special_tokens", "A3_language_mixing", "A4_self_naming", "A5_9b_lengths", "E4_over_65536",
         "E5_duplicate", "H_context_hash"]


def cbin(x):
    x = int(x)
    return "6-10" if x <= 10 else "11-20" if x <= 20 else "21-30" if x <= 30 else "31-39"


def q(xs, p):
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(p * (len(s) - 1))))]


def lstats(pl, cl):
    tot = [a + b for a, b in zip(pl, cl)]
    return {"rows": len(pl), "prompt_p50": q(pl, .5), "prompt_p90": q(pl, .9), "prompt_max": max(pl, default=None),
            "completion_p50": q(cl, .5), "completion_p90": q(cl, .9), "completion_max": max(cl, default=None),
            "total_p50": q(tot, .5), "total_max": max(tot, default=None), "tokens": sum(tot),
            "supervised_tokens": sum(cl)}


def tstats(xs):
    return {"n": len(xs), "p25": q(xs, .25), "p50": q(xs, .5), "p75": q(xs, .75),
            "mean": (sum(xs) / len(xs)) if xs else None}


def msg_hash(msgs):
    return hashlib.sha256(json.dumps(msgs, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", required=True)
    ap.add_argument("--rows-r3", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from transformers import AutoTokenizer
    from dopt.accept import DEFAULT_SPECIAL, _SCRIPT, _SELF
    from dopt.replay import read_log
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    ntok = lambda s: len(tok.encode(s, add_special_tokens=False))

    cnt = {s: collections.Counter() for s in STEPS}          # key (round, bin)
    states_info = {}
    hash_fail = []
    path_info = collections.Counter()
    think_kept, think9_kept, fc_start, fc_path = [], [], [], []
    seen = set()
    heads = []
    g_pl, g_cl = [], []
    out_g = open(os.path.join(a.out, "rows_s2_g27.jsonl"), "w", encoding="utf-8", newline="\n")
    drops = open(os.path.join(a.out, "drops.jsonl"), "w", encoding="utf-8", newline="\n")
    rounds = [x for x in a.score.split(",") if x]
    for ri, sd in enumerate(rounds):
        rn = "r%d" % (ri + 5)
        # S: states
        both, either, n_t4 = set(), 0, 0
        fam_n, fam_both, fam_either = collections.Counter(), collections.Counter(), collections.Counter()
        for line in open(os.path.join(sd, "states_scored.jsonl"), encoding="utf-8"):
            r = json.loads(line)
            if r["family"] not in FAMS:
                continue
            n_t4 += 1
            fam_n[r["family"]] += 1
            bu = max(r["U_cs3"])
            nw = sum(1 for x in r["U_g27"] if x > bu + 1e-12)
            either += nw >= 1
            fam_either[r["family"]] += nw >= 1
            if nw == 2:
                both.add(r["sid"])
                fam_both[r["family"]] += 1
        for fm in FAMS:
            states_info[fm] = {"dir": sd, "T4_states": fam_n[fm], "both_rule": fam_both[fm], "either_rule": fam_either[fm],
                               "no_difference_expectation_both": round(fam_n[fm] / 15.0, 1)}
        # P: parent path per continuation, from the episode logs
        cont = {}
        for line in open(os.path.join(sd, "continuations.jsonl"), encoding="utf-8"):
            c = json.loads(line)
            if c.get("actor") == "g27" and c.get("sid") in both and not c.get("error"):
                cont[(c["sid"], c["sample"])] = c
        dinfo = {}                                            # (sid, sample, t) -> per-decision facts from the log
        logs = {}
        for (sid, j), c in cont.items():
            recs = read_log(c["path"])[0]
            logs[(sid, j)] = c["path"]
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
                                      "answer": rep.get("answer") or "", "hash": ctx.get("hash"),
                                      "k_used": ctx.get("k_used"), "think_budget": tb}
        # rows
        with open(os.path.join(sd, "rows_g27_win.jsonl"), encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("family_id") not in FAMS or r.get("sid") not in both:
                    continue
                key = (r["family_id"], cbin(r["remaining0"]))
                di = dinfo.get((r["sid"], r["sample"], r["j"]))
                ident = {"round": rn, "sid": r["sid"], "sample": r["sample"], "j": r["j"]}

                def drop(step, **kw):
                    drops.write(json.dumps({**ident, "removed_by": step, **kw}) + "\n")
                cnt["S_both_rule_replies"][key] += 1
                fc_start.append(bool(r.get("forced_close")))
                if di is None:
                    drop("P_parent_path", why="decision not in the window record")
                    continue
                if not di["on_path"]:
                    drop("P_parent_path")
                    continue
                cnt["P_parent_path"][key] += 1
                fc_path.append(bool(r.get("forced_close")))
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
                    why = {"stored_hash": di["hash"] is not None, "stored_k_used": di["k_used"],
                           "row_k_used": r.get("k_used"), "n_messages": len(req)}
                    if di["hash"] is not None:
                        try:
                            from dopt.context import build_messages
                            from dopt.episode import Episode
                            from dopt.families import make_env
                            recs = read_log(logs[(r["sid"], r["sample"])])[0]
                            ep_t, _m = Episode.from_log([dict(x) for x in recs], make_env(r["family_id"]), upto=r["j"],
                                                        resolve=False)
                            why["k_matching"] = [k for k in range(4) if msg_hash(build_messages(ep_t, k)) == di["hash"]]
                            why["replay_mismatch"] = bool(_m)
                        except Exception as e:                # report, never stop the build
                            why["rebuild_error"] = repr(e)[:200]
                    hash_fail.append({**ident, **why})
                    drop("H_context_hash", **why)
                    continue
                cnt["H_context_hash"][key] += 1
                if len(r["mask"]) != cl or not cl:
                    raise SystemExit("row %s j %s: mask/completion length mismatch" % (r.get("sid"), r.get("j")))
                if not tok.decode(r["prompt_ids"][-4:]).endswith("<think>\n"):
                    raise SystemExit("row %s j %s: prompt does not end with '<think>\\n'" % (r.get("sid"), r.get("j")))
                drop("kept")
                think_kept.append(int(r.get("think_tokens") or 0))
                think9_kept.append(t9)
                r.pop("printout", None)
                d = r.pop("domain", r["family_id"])
                r["source"] = "lab27_g27_both_path"
                r["lab27_round"] = rn
                r["domain"] = d                                  # last key: sft_rows.RowFile reads the last "domain"
                out_g.write(json.dumps(r) + "\n")
                g_pl.append(pl)
                g_cl.append(cl)
                if len(heads) < 2:
                    msgs = r["messages"]
                    users = [m for m in msgs if m["role"] == "user"]
                    heads.append({"sid": r["sid"], "sample": r["sample"], "j": r["j"], "round": rn,
                                  "remaining0": r["remaining0"], "kind": r["kind"], "prompt_tokens": pl,
                                  "completion_tokens": cl, "system_head": msgs[0]["content"][:400],
                                  "last_user_tail": users[-1]["content"][-500:] if users else None,
                                  "reasoning_head": asst["reasoning_content"][:500], "content": asst["content"][:600]})
    out_g.close()
    drops.close()
    # mix-in: every rows_r3 row (bytes unchanged)
    mix_cnt = collections.Counter()
    m_pl, m_cl = collections.defaultdict(list), collections.defaultdict(list)
    with open(a.rows_r3 or os.devnull, "rb") as f, open(os.path.join(a.out, "rows_s2_mix.jsonl"), "wb") as fo:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            fam = r.get("family_id") or r.get("domain")
            ph = r.get("phase")
            mix_cnt[("supply", fam, ph)] += 1
            if True:                                         # all of round 3's rows
                fo.write(line if line.endswith(b"\n") else line + b"\n")
                mix_cnt[("kept", fam, ph)] += 1
                m_pl["%s %s" % (fam, ph)].append(len(r["prompt_ids"]))
                m_cl["%s %s" % (fam, ph)].append(len(r["completion_ids"]))
    with open(os.path.join(a.out, "rows_s2.jsonl"), "wb") as fo:
        for p in ("rows_s2_g27.jsonl", "rows_s2_mix.jsonl"):
            with open(os.path.join(a.out, p), "rb") as f:
                for chunk in iter(lambda: f.read(1 << 24), b""):
                    fo.write(chunk)
    n_g = len(g_pl)
    n_m = sum(v for k, v in mix_cnt.items() if k[0] == "kept")
    tok_g = sum(g_pl) + sum(g_cl)
    tok_m = sum(sum(v) for v in m_pl.values()) + sum(sum(v) for v in m_cl.values())
    sup_g = sum(g_cl)
    sup_m = sum(sum(v) for v in m_cl.values())
    rep = {"states": states_info, "path": dict(path_info),
           "exclusions": {s: {"%s|%s" % k: v for k, v in sorted(cnt[s].items())} for s in STEPS},
           "hash_failures": hash_fail,
           "think_tokens_kept_27b_count": tstats(think_kept), "think_tokens_kept_9b_count": tstats(think9_kept),
           "forced_close_share": {"both_rule_replies": (sum(fc_start) / len(fc_start)) if fc_start else None,
                                  "after_parent_path": (sum(fc_path) / len(fc_path)) if fc_path else None},
           "screened_lengths": lstats(g_pl, g_cl),
           "mix": {"%s|%s|%s" % k: v for k, v in sorted(mix_cnt.items())},
           "mix_lengths": {k: lstats(m_pl[k], m_cl[k]) for k in sorted(m_pl)},
           "round": {"rows": n_g + n_m, "screened_rows": n_g, "mix_rows": n_m, "tokens": tok_g + tok_m,
                     "supervised_tokens": sup_g + sup_m,
                     "screened_share_rows": (n_g / (n_g + n_m)) if n_g + n_m else None,
                     "T4_improve_cell_share_rows": ((n_g + len(m_pl.get("T4 improve", []))) / (n_g + n_m)) if n_g + n_m else None,
                     "screened_share_tokens": (tok_g / (tok_g + tok_m)) if tok_g + tok_m else None,
                     "screened_share_supervised": (sup_g / (sup_g + sup_m)) if sup_g + sup_m else None,
                     "steps_of_16": (n_g + n_m + 15) // 16}}
    json.dump(rep, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    # markdown
    L = ["# lab27 step 5 rows, group A (round 5): report", "", "## States by family", "",
         "| family | states | both 27B continuations above every cs3 sibling | either sample (information) | "
         "no-difference expectation, both rule (1/15) |", "|---|---|---|---|---|"]
    for rn, s in states_info.items():
        L.append("| %s | %d | %d | %d | %.1f |" % (rn, s["T4_states"], s["both_rule"], s["either_rule"],
                                                   s["no_difference_expectation_both"]))
    L += ["", "Continuations %d; end incumbent made inside the window: %d; window replies %d; on the PARENT path %d." % (
        path_info["continuations"], path_info["end_incumbent_made_in_window"], path_info["window_replies"],
        path_info["path_replies"]), "", "## Screened T4 rows after each step (round x calls left)", "",
        "| step | " + " | ".join("%s %s" % (rn, b) for rn in states_info for b in BINS) + " | " +
        " | ".join(states_info) + " | all |", "|---|" + "---|" * (len(states_info) * (len(BINS) + 1) + 1)]
    for s in STEPS:
        c = cnt[s]
        row = [str(c[(rn, b)]) for rn in states_info for b in BINS]
        tr = [sum(c[(rn, b)] for b in BINS) for rn in states_info]
        L.append("| %s | %s | %s | %d |" % (s, " | ".join(row), " | ".join(str(x) for x in tr), sum(tr)))
    L += ["", "Rows failing the context-hash rule: %d" % len(hash_fail)]
    for h in hash_fail[:30]:
        L.append("- %s" % json.dumps(h))
    tk, t9 = rep["think_tokens_kept_27b_count"], rep["think_tokens_kept_9b_count"]
    fc = rep["forced_close_share"]
    L += ["", "## Thinking length of the kept rows", "",
          "27B token count: p25 %s / median %s / p75 %s (mean %s); 9B token count: p25 %s / median %s / p75 %s (mean %s)."
          % (tk["p25"], tk["p50"], tk["p75"], None if tk["mean"] is None else round(tk["mean"]), t9["p25"], t9["p50"],
             t9["p75"], None if t9["mean"] is None else round(t9["mean"])),
          "Forced-close share before exclusion: %s of the both-rule replies, %s after the PARENT-path rule." % (
              None if fc["both_rule_replies"] is None else round(fc["both_rule_replies"], 3),
              None if fc["after_parent_path"] is None else round(fc["after_parent_path"], 3)),
          "", "## Round composition", "", "| cell | rows | tokens | supervised tokens |", "|---|---|---|---|"]
    s = rep["screened_lengths"]
    L.append("| T4 improve (screened 27B) | %d | %.1f M | %.2f M |" % (s["rows"], s["tokens"] / 1e6,
                                                                     s["supervised_tokens"] / 1e6))
    for k, s in rep["mix_lengths"].items():
        L.append("| %s (rows_r3) | %d | %.1f M | %.2f M |" % (k, s["rows"], s["tokens"] / 1e6, s["supervised_tokens"] / 1e6))
    R = rep["round"]
    L += ["| all | %d | %.1f M | %.2f M |" % (R["rows"], R["tokens"] / 1e6, R["supervised_tokens"] / 1e6), "",
          "Screened rows: %.3f of rows, %.3f of tokens, %.3f of supervised tokens; T4 improve cell (screened + rows_r3): %.3f of rows; %d steps of 16." % (
              R["screened_share_rows"] or 0, R["screened_share_tokens"] or 0, R["screened_share_supervised"] or 0,
              R["T4_improve_cell_share_rows"] or 0,
              R["steps_of_16"]),
          "", "rows_r3 supply (family|phase): " + ", ".join("%s|%s %d" % (k[1], k[2], v) for k, v in sorted(
              mix_cnt.items()) if k[0] == "supply")]
    open(os.path.join(a.out, "report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    H = ["# First two screened rows of rows_s2.jsonl", ""]
    for h in heads:
        H += ["## %s %s sample %s decision %s (%s calls left, %s; prompt %d tok, completion %d tok)" % (
            h["round"], h["sid"], h["sample"], h["j"], h["remaining0"], h["kind"], h["prompt_tokens"],
            h["completion_tokens"]), "", "System head:", "```", h["system_head"], "```", "Last user turn, tail:", "```",
            h["last_user_tail"] or "", "```", "Target, reasoning head:", "```", h["reasoning_head"], "```",
            "Target, answer:", "```", h["content"], "```", ""]
    open(os.path.join(a.out, "heads.md"), "w", encoding="utf-8").write("\n".join(H) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
