"""GPT teacher rows, format v1 (R) sample (coordinator A3 addendum 12-03; analysis/dopt_gpt_teacher/format_v1.md
on the coordinator's PC): rationalization in the STaR style.

For one GPT decision: its exact harness context (the stored request messages) plus one final user paragraph,
used at generation only, that shows GPT's visible output and asks for reasoning that reaches the same edit.
The base model writes the thinking with the measurement's sampling (T 0.6 / top-p 0.95 / top-k 20 / min-p 0,
template-default effort) and the 8,000-token think budget; only the thinking is kept (no answer is generated).

Row: prompt = the stored messages without the paragraph, rendered as rows.py does (preserve_thinking False);
target = thinking + '\\n</think>\\n\\n' + GPT's visible output verbatim (rationale, ACTION, PARENT) + '<|im_end|>'
(the rendered generation prompt already opens the think block, as in rows.py).
Dropped when: the thinking was force-closed; it mentions the hint (HINT_PHRASES, case-insensitive); its last
stated edit (the last BUNDLE[...] or VERB(...) of the family grammar written in the thinking) has a different
verb, or a different parameter set, from GPT's ACTION; or it states no edit at all. Parameter set = per edit,
the verb with its selector arguments (int and enum arguments, e.g. MOVE_CP side and control point); float
values may differ.

Decisions: n per episode, repair decisions (before any feasible design is held) first, spread over j; the rest
spread over the improve decisions.

  python -m dopt.sample_rows_v1 --episodes DIR --tokenizer TOK --base-url http://127.0.0.1:PORT/v1 --model base
                                --out OUT_PREFIX [--per-episode 5] [--concurrency 4] [--think-budget 8000]
writes OUT_PREFIX.jsonl (kept rows), OUT_PREFIX_all.jsonl (every generation with its checks), OUT_PREFIX.md.
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import re
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

from .context import TEMPLATE_KWARGS, render_ids
from .env import Bundle
from .families import family_of, make_env
from .llm import post_json
from .parse import _split_top, parse_action, parse_answer
from .replay import read_log

PARAGRAPH = ("A stronger optimizer chose the next edit for this state. Its reply was:\n<<<\n{out}\n>>>\n"
             "Reason about the design state yourself, from the readings above, until you reach this same edit. "
             "Write your thinking as if no reply had been shown: never mention another optimizer, a given, "
             "suggested or proposed edit, or this instruction.")
HINT_PHRASES = ("stronger optimizer", "the reply", "given edit", "given move", "suggested", "proposed",
                "as shown", "the instruction")
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}


# ── decision choice ─────────────────────────────────────────────────────

def _phases(records: List[dict]) -> Dict[int, str]:
    p = records[0]["problem"]
    d = p["objective"]["direction"]
    better = lambda a, b: b is None or (a < b if d == "min" else a > b)
    inc = None
    for r in records:
        if r["type"] == "supplied":
            res = r["node"]["result"]
            if res["feasible"] and res["objective"] is not None and better(res["objective"], inc):
                inc = res["objective"]
    held, out = inc is not None, {}
    for r in records:
        if r["type"] != "decision":
            continue
        out[r["t"]] = "improve" if held else "repair"
        res = (r.get("node") or {}).get("result")
        if res and res["feasible"] and res["objective"] is not None and better(res["objective"], inc):
            inc, held = res["objective"], True
    return out


def _spread(xs: list, m: int) -> list:
    if m <= 0:
        return []
    if len(xs) <= m:
        return list(xs)
    if m == 1:
        return [xs[len(xs) // 2]]
    return [xs[round(k * (len(xs) - 1) / (m - 1))] for k in range(m)]


def choose(records: List[dict], n: int) -> List[Tuple[dict, str]]:
    ph = _phases(records)
    decs = [r for r in records if r["type"] == "decision" and r.get("reply") and r.get("executed_draw") is not None
            and r.get("accepted") and (r.get("context") or {}).get("messages")]
    rep = [r for r in decs if ph.get(r["t"]) == "repair"]
    imp = [r for r in decs if ph.get(r["t"]) != "repair"]
    pick = _spread(rep, n)
    pick += _spread(imp, n - len(pick))
    return [(r, ph[r["t"]]) for r in sorted(pick, key=lambda r: r["t"])]


# ── edit identity ───────────────────────────────────────────────────────

def _selectors(verb: str, args: tuple, grammar) -> tuple:
    spec = {v.name.upper(): v for v in grammar}.get(verb.upper())
    if spec is None:
        return (verb.upper(),)
    sel = []
    for a, s in zip(args, spec.args):
        if s.kind == "enum":
            sel.append(str(a).strip().lower())
        elif s.kind == "int":
            try:
                sel.append(int(float(str(a).strip())))
            except ValueError:
                sel.append(str(a).strip())
    return (spec.name, *sel)


def _lenient(text: str, grammar) -> Optional[List[tuple]]:
    """(verb, selector args) per edit, without range or type checks: keyword 'name=' prefixes dropped."""
    t = text.strip()
    m = re.match(r"^BUNDLE\s*\[(.*)\]$", t, re.S | re.I)
    items = _split_top(m.group(1), ";") if m else [t]
    if m and len(items) == 1:
        items = _split_top(m.group(1), ",")
    out = []
    for it in items:
        e = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*\((.*)\)\s*$", it.strip(), re.S)
        if not e:
            return None
        args = [re.sub(r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*=\s*", "", x).strip() for x in _split_top(e.group(2), ",")]
        out.append(_selectors(e.group(1), tuple(args), grammar))
    return out


def identity(text: str, grammar) -> Optional[dict]:
    a, err = parse_action(text, grammar, check_range=False)
    if a is not None:
        edits = a.edits if isinstance(a, Bundle) else (a,)
        ids = [_selectors(e.verb, e.args, grammar) for e in edits]
    else:
        ids = _lenient(text, grammar)
        if ids is None:
            return None
    return {"verbs": sorted({i[0] for i in ids}), "params": sorted(set(ids), key=str)}


def last_stated_edit(thinking: str, grammar) -> Optional[str]:
    """The last BUNDLE[...] or VERB(...) of the grammar written in the thinking (bracket-matched)."""
    names = sorted({v.name for v in grammar}, key=len, reverse=True)
    pat = re.compile(r"\b(BUNDLE\s*\[|(?:%s)\s*\()" % "|".join(map(re.escape, names)), re.I)
    spans = []
    for m in pat.finditer(thinking):
        open_ch = "[" if m.group(0).rstrip().endswith("[") else "("
        close_ch = "]" if open_ch == "[" else ")"
        depth, i = 0, m.end() - 1
        while i < len(thinking):
            c = thinking[i]
            if c in "([":
                depth += 1
            elif c in ")]":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        if i < len(thinking) and thinking[i] == close_ch:
            spans.append((m.start(), i + 1))
    if not spans:
        return None
    outer = [s for s in spans if not any(o[0] < s[0] and s[1] <= o[1] for o in spans)]   # a bundle's edits
    s = max(outer, key=lambda x: x[0])
    return thinking[s[0]:s[1]]


# ── generation ──────────────────────────────────────────────────────────

def _gen_messages(msgs: List[dict], gpt_out: str) -> List[dict]:
    g = copy.deepcopy(msgs)
    para = PARAGRAPH.format(out=gpt_out)
    if g and g[-1].get("role") == "user":
        g[-1]["content"] = (g[-1].get("content") or "").rstrip() + "\n\n" + para
    else:
        g.append({"role": "user", "content": para})
    return g


def generate(item: dict, tok, base_url: str, model: str, budget: int) -> dict:
    root = base_url.rstrip("/")
    root = root[:-3] if root.endswith("/v1") else root
    think_end = tok.convert_tokens_to_ids("</think>")
    P = render_ids(tok, item["gen_messages"])
    body = {"model": model, "prompt": P, "max_tokens": budget, "seed": item["seed"], **SAMPLING,
            "stop_token_ids": [think_end], "skip_special_tokens": False, "include_stop_str_in_output": True,
            "return_token_ids": True}
    t0 = time.time()
    r = post_json(root + "/v1/completions", body, {}, 1800.0, 3600.0)
    ch = r["choices"][0]
    ids = list(ch.get("token_ids") or tok.encode(ch.get("text") or "", add_special_tokens=False))
    closed = bool(ids and ids[-1] == think_end) or (ch.get("finish_reason") == "stop"
                                                     and ch.get("stop_reason") == think_end)
    text = ch.get("text") or ""
    if text.endswith("</think>"):
        text = text[: -len("</think>")]
    if ids and ids[-1] == think_end:
        ids = ids[:-1]
    return {"thinking": text, "think_tokens": len(ids), "closed": closed, "finish": ch.get("finish_reason"),
            "gen_prompt_tokens": len(P), "latency_s": round(time.time() - t0, 2)}


def checks(thinking: str, closed: bool, gpt_action: str, grammar) -> dict:
    low = thinking.lower()
    hints = [h for h in HINT_PHRASES if h in low]
    stated = last_stated_edit(thinking, grammar)
    gid, sid = identity(gpt_action, grammar), (identity(stated, grammar) if stated else None)
    reasons = []
    if not closed:
        reasons.append("force-closed")
    if hints:
        reasons.append("mentions the hint")
    if stated is None:
        reasons.append("no edit stated")
    elif sid is None or gid is None or sid["verbs"] != gid["verbs"]:
        reasons.append("different verb")
    elif sid["params"] != gid["params"]:
        reasons.append("different parameter set")
    return {"hint_phrases": hints, "last_stated_edit": stated, "stated_identity": sid, "gpt_identity": gid,
            "drop_reasons": reasons, "kept": not reasons}


def _q(xs: List[int], p: float):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(round(p * (len(xs) - 1)))))]


def run(episodes: str, tokenizer: str, base_url: str, model: str, out: str, per_episode: int = 5,
        concurrency: int = 4, budget: int = 8000) -> dict:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer)
    items = []
    grammars = {}
    for path in sorted(glob.glob(os.path.join(episodes, "*.jsonl"))):
        recs = read_log(path)[0]
        h = recs[0]
        fam = family_of(h["problem"]["family"])
        env = make_env(h["problem"]["family"])
        env.load(h["problem"])                    # the grammar depends on the problem (stations, members)
        grammars[h["episode_id"]] = env.grammar()
        for r, ph in choose(recs, per_episode):
            draw = r["reply"]["draws"][r["executed_draw"]]
            gpt_out = (draw.get("content") or "").strip()
            pa = parse_answer(gpt_out)
            msgs = r["context"]["messages"]
            items.append({"episode_id": h["episode_id"], "problem": h["problem"], "family_id": fam, "j": r["t"],
                          "call": (r.get("outcome") or {}).get("call"), "phase": ph, "msgs": msgs,
                          "gen_messages": _gen_messages(msgs, gpt_out), "gpt_out": gpt_out,
                          "gpt_action": pa["action_text"] or "", "gpt_model": draw.get("model"),
                          "seed": zlib.crc32(f"{h['episode_id']}|{r['t']}|gpt_v1".encode()) & 0x7FFFFFFF})
    print(json.dumps({"decisions": len(items), "episodes": len({i["episode_id"] for i in items}),
                      "repair": sum(i["phase"] == "repair" for i in items)}), flush=True)

    def one(it):
        try:
            g = generate(it, tok, base_url, model, budget)
        except Exception as e:                    # endpoint failure: recorded, the row is not kept
            return dict(it, gen={"error": f"{type(e).__name__}: {str(e)[:300]}"},
                        check={"kept": False, "drop_reasons": ["generation error"]})
        return dict(it, gen=g, check=checks(g["thinking"], g["closed"], it["gpt_action"],
                                            grammars[it["episode_id"]]))

    with ThreadPoolExecutor(concurrency) as ex:
        res = list(ex.map(one, items))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    kept_rows = []
    with open(out + "_all.jsonl", "w", encoding="utf-8") as fa:
        for r in res:
            p = r["problem"]
            th = (r["gen"].get("thinking") or "").strip()
            row = {"problem_id": p["problem_id"], "family": p["family"], "family_id": r["family_id"],
                   "split": p.get("split"), "start": p.get("start"), "group_id": p.get("group_id"),
                   "episode_id": r["episode_id"], "j": r["j"], "call": r["call"], "phase": r["phase"],
                   "format": "gpt_v1_R", "teacher_model": r["gpt_model"], "thinking_model": model,
                   "thinking_sampling": SAMPLING, "think_budget": budget, "seed": r["seed"],
                   "chat_template_kwargs": dict(TEMPLATE_KWARGS),
                   "messages": r["msgs"] + [{"role": "assistant", "reasoning_content": th, "content": r["gpt_out"]}],
                   "gpt_output": r["gpt_out"], "gpt_action": r["gpt_action"],
                   "think_tokens": r["gen"].get("think_tokens"), "forced_close": not r["gen"].get("closed", False),
                   "gen": {k: v for k, v in r["gen"].items() if k != "thinking"}, "check": r["check"]}
            if r["check"].get("kept"):
                comp = tok.encode(th + "\n</think>\n\n" + r["gpt_out"] + "<|im_end|>", add_special_tokens=False)
                row.update(supervise="token_ids", prompt_ids=render_ids(tok, r["msgs"]), completion_ids=comp,
                           mask=[1.0] * len(comp), domain=r["family_id"])
                kept_rows.append(row)
            fa.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(out + ".jsonl", "w", encoding="utf-8") as fk:
        for row in kept_rows:
            fk.write(json.dumps(row, ensure_ascii=False) + "\n")
    # readable report
    reasons: Dict[str, int] = {}
    for r in res:
        for x in r["check"].get("drop_reasons", []):
            reasons[x] = reasons.get(x, 0) + 1
    tt_all = [r["gen"]["think_tokens"] for r in res if r["gen"].get("think_tokens") is not None]
    tt_kept = [r["gen"]["think_tokens"] for r in res if r["check"].get("kept")]
    primary: Dict[str, int] = {}
    for r in res:
        if not r["check"].get("kept"):
            k = r["check"]["drop_reasons"][0]
            primary[k] = primary.get(k, 0) + 1
    summ = {"generated": len(res), "kept": len(kept_rows), "dropped": len(res) - len(kept_rows),
            "dropped_by_first_reason": primary, "drop_reasons_any": reasons,
            "think_tokens_all": {"median": _q(tt_all, 0.5), "p90": _q(tt_all, 0.9)},
            "think_tokens_kept": {"median": _q(tt_kept, 0.5), "p90": _q(tt_kept, 0.9)},
            "repair_generated": sum(r["phase"] == "repair" for r in res),
            "repair_kept": sum(r["phase"] == "repair" and r["check"].get("kept") for r in res)}
    L = ["# GPT teacher rows, format v1 (R): sample from the 12 A2 T2 episodes", "",
         "Thinking: base model `%s` (T 0.6, top-p 0.95, top-k 20, template-default effort), budget %d; target "
         "= thinking + GPT's visible output verbatim." % (model, budget), "",
         "- generated %d, kept %d, dropped %d" % (summ["generated"], summ["kept"], summ["dropped"]),
         "- dropped by first reason: %s" % (json.dumps(primary) if primary else "none"),
         "- any reason (a row can have several): %s" % (json.dumps(reasons) if reasons else "none"),
         "- thinking tokens, all: median %s, p90 %s; kept: median %s, p90 %s" % (
             summ["think_tokens_all"]["median"], summ["think_tokens_all"]["p90"],
             summ["think_tokens_kept"]["median"], summ["think_tokens_kept"]["p90"]),
         "- repair decisions: %d generated, %d kept" % (summ["repair_generated"], summ["repair_kept"]), ""]
    for r in res:
        c, g = r["check"], r["gen"]
        th = g.get("thinking") or ""
        L += ["---", "", "## %s j=%d (%s) - %s" % (r["episode_id"], r["j"], r["phase"],
                                                  "KEPT" if c.get("kept") else "DROPPED: " + "; ".join(
                                                      c.get("drop_reasons", []))), "",
              "think tokens %s, %s; last stated edit: `%s`; GPT ACTION: `%s`" % (
                  g.get("think_tokens"), "closed" if g.get("closed") else "force-closed",
                  c.get("last_stated_edit"), r["gpt_action"])]
        if c.get("hint_phrases"):
            L.append("hint phrases: %s" % ", ".join(c["hint_phrases"]))
        if g.get("error"):
            L.append("generation error: %s" % g["error"])
        L += ["", "**Thinking (first 600 characters):**", "", "```", th[:600], "```", ""]
        if len(th) > 1000:
            L += ["**Thinking (last 400 characters):**", "", "```", th[-400:], "```", ""]
        elif len(th) > 600:
            L += ["**Thinking (rest):**", "", "```", th[600:], "```", ""]
        L += ["**GPT output:**", "", "```", r["gpt_out"], "```", ""]
    with open(out + ".md", "w", encoding="utf-8") as fm:
        fm.write("\n".join(L) + "\n")
    with open(out + ".summary.json", "w", encoding="utf-8") as fs:
        json.dump(summ, fs, indent=1)
    print(json.dumps(summ), flush=True)
    return summ


def main(argv=None):
    p = argparse.ArgumentParser(prog="dopt.sample_rows_v1")
    p.add_argument("--episodes", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", default="base")
    p.add_argument("--out", required=True)
    p.add_argument("--per-episode", type=int, default=5)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--think-budget", type=int, default=8000)
    a = p.parse_args(argv)
    run(a.episodes, a.tokenizer, a.base_url, a.model, a.out, a.per_episode, a.concurrency, a.think_budget)


if __name__ == "__main__":
    main()
