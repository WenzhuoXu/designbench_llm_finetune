"""GPT teacher rows, format v2 sample: plan-first continuation (coordinator 12-03 ~14:00; v1 (R) rejected,
52 of 60 thinkings talked about the hint).

No instruction is added: the harness context is exactly the measurement's. The assistant turn's thinking is
prefilled with GPT's visible rationale, in the first person, as the model's own plan:
    <think>\\nPlan for this step: {GPT rationale} (edit: {GPT ACTION}, from #{GPT PARENT}).\\nChecking this
    against the readings:
(the rendered generation prompt already ends in '<think>\\n'). The base model continues by raw completion
with the measurement sampling (T 0.6 / top-p 0.95 / top-k 20 / min-p 0, template-default effort); the think
budget (8,000) counts from the start of the think block, prefill included, with the measurement's forced close;
it then writes its own answer (answer cap 1,024), exactly as llm.LLMActor does.

Kept only if: the thinking was not force-closed; the continuation contains none of HINT_PHRASES; the base
model's own ACTION parses and uses the same verbs with the same targets (selector arguments: side, index,
region, component, member, ...) as GPT's ACTION, with the same sign for each numeric change: additive float
arguments by sign, multiplicative ones (legal range spanning 1, lower bound > 0) by the sign of ln v, SET-style
verbs by the direction of the set value against the PARENT design's current value (T2: SET_CAMBER m, p against
camber_max, x_camber_max; SET_LE_RADIUS r against le_radius, from the parent node's native geometry). Each
action is read against its own PARENT. Per row also: continuation think tokens, and whether every numeric change
of the base model is within x2 of GPT's (magnitudes |v|, |ln v|, |v - current|).

Row (rows.py form): prompt = the stored messages; target = prefill + continuation + '\\n</think>\\n\\n' + GPT's
visible output verbatim + '<|im_end|>'. The base model's own answer is dropped.

  python -m dopt.sample_rows_v2 --episodes DIR --tokenizer TOK --base-url http://127.0.0.1:PORT/v1 --model base
                                --out OUT_PREFIX [--per-episode 5] [--concurrency 4] [--think-budget 8000]
                                [--same-as V1_ALL.jsonl]
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

from .context import CLOSE_TEXT, TEMPLATE_KWARGS, render_ids
from .env import Bundle
from .families import family_of, make_env
from .llm import post_json
from .parse import parse_action, parse_answer
from .replay import read_log
from .sample_rows_v1 import SAMPLING, _q, _selectors, choose

HINT_PHRASES = ("prefill", "plan was given", "stronger optimizer", "suggested", "the instruction", "the reply")
PREFILL = "Plan for this step: {rationale} (edit: {action}, from #{parent}).\nChecking this against the readings:"
SET_BASELINE = {"T2": {"SET_CAMBER": {"m": "camber_max", "p": "x_camber_max"}, "SET_LE_RADIUS": {"r": "le_radius"}}}
ANSWER_CAP = 1024


# ── action comparison ───────────────────────────────────────────────────

def _geometry(node: Optional[dict]) -> dict:
    try:
        return node["result"]["diagnostics"]["native"]["geometry"] or {}
    except (KeyError, TypeError):
        return {}


def _features(text: str, parent: Optional[int], nodes: Dict[int, dict], grammar, fam: str):
    a, err = parse_action(text or "", grammar, check_range=False)
    if a is None:
        return None, err
    specs = {v.name.upper(): v for v in grammar}
    geom = _geometry(nodes.get(parent)) if parent is not None else {}
    out = []
    for e in (a.edits if isinstance(a, Bundle) else (a,)):
        sp = specs[e.verb.upper()]
        fl = []
        for v, s in zip(e.args, sp.args):
            if s.kind != "float":
                continue
            v = float(v)
            if sp.name.upper().startswith("SET_"):
                key = SET_BASELINE.get(fam, {}).get(sp.name, {}).get(s.name)
                cur = geom.get(key) if key else None
                ch = None if cur is None else v - float(cur)
            elif s.lo is not None and s.hi is not None and s.lo > 0 and s.lo < 1 < s.hi:
                ch = math.log(v) if v > 0 else float("-inf")
            else:
                ch = v
            sg = None if ch is None else (0 if abs(ch) <= 1e-12 else (1 if ch > 0 else -1))
            fl.append({"arg": s.name, "value": v, "change": ch, "sign": sg})
        out.append({"id": _selectors(e.verb, e.args, grammar), "floats": fl})
    return sorted(out, key=lambda x: str(x["id"])), None


def compare(own: Optional[list], gpt: list) -> dict:
    if own is None:
        return {"match": False, "why": "own ACTION does not parse"}
    if [x["id"] for x in own] != [x["id"] for x in gpt]:
        vo, vg = sorted({x["id"][0] for x in own}), sorted({x["id"][0] for x in gpt})
        return {"match": False, "why": "different verbs" if vo != vg else "different targets"}
    signs_ok, unknown, ratios = True, 0, []
    for o, g in zip(own, gpt):
        for fo, fg in zip(o["floats"], g["floats"]):
            if fo["sign"] is None or fg["sign"] is None:
                unknown += 1
                continue
            if fo["sign"] != fg["sign"]:
                signs_ok = False
            mo, mg = abs(fo["change"]), abs(fg["change"])
            ratios.append(1.0 if mo == mg else (mo / mg if mg > 0 else float("inf")))
    within2 = all(0.5 <= r <= 2.0 for r in ratios) if ratios else None
    return {"match": signs_ok, "why": None if signs_ok else "different sign of change", "unknown_signs": unknown,
            "magnitude_ratios": [round(r, 4) if math.isfinite(r) else None for r in ratios],
            "within_x2": within2}


# ── generation ──────────────────────────────────────────────────────────

def _complete(root, model, prompt_ids, max_tokens, seed, stop_ids):
    body = {"model": model, "prompt": prompt_ids, "max_tokens": max_tokens, "seed": seed, **SAMPLING,
            "stop_token_ids": stop_ids, "skip_special_tokens": False, "include_stop_str_in_output": True,
            "return_token_ids": True}
    r = post_json(root + "/v1/completions", body, {}, 1800.0, 3600.0)
    ch = r["choices"][0]
    return ch.get("text") or "", list(ch.get("token_ids") or []), ch.get("finish_reason"), ch.get("stop_reason")


def generate(it: dict, tok, base_url: str, model: str, budget: int) -> dict:
    root = base_url.rstrip("/")
    root = root[:-3] if root.endswith("/v1") else root
    think_end, im_end = tok.convert_tokens_to_ids("</think>"), tok.convert_tokens_to_ids("<|im_end|>")
    P = render_ids(tok, it["msgs"])
    pre = tok.encode(it["prefill"], add_special_tokens=False)
    room = budget - len(pre)
    t0 = time.time()
    if room > 0:
        text, ids, fin, stop = _complete(root, model, P + pre, room, it["seed"], [think_end])
    else:
        text, ids, fin, stop = "", [], "length", None
    if ids and ids[-1] == think_end:
        end, ids, close = "closed", ids[:-1], [think_end]
    elif fin == "stop" and stop == think_end:
        end, close = "closed", [think_end]
    elif fin == "length":
        end, close = "budget", tok.encode(CLOSE_TEXT, add_special_tokens=False)
    else:
        end, close = "im_end", tok.encode(CLOSE_TEXT, add_special_tokens=False)
        if ids and ids[-1] == im_end:
            ids = ids[:-1]
    for s in ("</think>", "<|im_end|>"):
        if text.endswith(s):
            text = text[: -len(s)]
    atext, aids, afin, _ = _complete(root, model, P + pre + ids + close, ANSWER_CAP, it["seed"] + 1, [im_end])
    return {"continuation": text, "continuation_tokens": len(ids), "prefill_tokens": len(pre),
            "think_tokens": len(pre) + len(ids), "think_end": end, "closed": end == "closed",
            "answer": atext.replace("<|im_end|>", "").strip(), "answer_finish": afin,
            "latency_s": round(time.time() - t0, 2)}


def run(episodes: str, tokenizer: str, base_url: str, model: str, out: str, per_episode: int = 5,
        concurrency: int = 4, budget: int = 8000, same_as: Optional[str] = None) -> dict:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer)
    items, ctx = [], {}
    for path in sorted(glob.glob(os.path.join(episodes, "*.jsonl"))):
        recs = read_log(path)[0]
        h = recs[0]
        env = make_env(h["problem"]["family"])
        env.load(h["problem"])
        nodes = {}
        for r in recs:
            if r.get("type") in ("supplied", "decision") and r.get("node"):
                nodes[r["node"]["id"]] = r["node"]
        ctx[h["episode_id"]] = {"grammar": env.grammar(), "nodes": nodes, "fam": family_of(h["problem"]["family"])}
        for r, ph in choose(recs, per_episode):
            draw = r["reply"]["draws"][r["executed_draw"]]
            gpt_out = (draw.get("content") or "").strip()
            pa = parse_answer(gpt_out)
            items.append({"episode_id": h["episode_id"], "problem": h["problem"], "j": r["t"], "phase": ph,
                          "call": (r.get("outcome") or {}).get("call"), "msgs": r["context"]["messages"],
                          "gpt_out": gpt_out, "gpt_action": pa["action_text"] or "", "gpt_parent": pa["parent"],
                          "gpt_model": draw.get("model"),
                          "prefill": PREFILL.format(rationale=pa["rationale"].strip(), action=pa["action_text"],
                                                    parent=pa["parent"]),
                          "seed": zlib.crc32(f"{h['episode_id']}|{r['t']}|gpt_v2".encode()) & 0x7FFFFFFF})
    same = None
    if same_as:
        v1 = {(json.loads(l)["episode_id"], json.loads(l)["j"]) for l in open(same_as, encoding="utf-8") if l.strip()}
        same = sum((i["episode_id"], i["j"]) in v1 for i in items)
    print(json.dumps({"decisions": len(items), "repair": sum(i["phase"] == "repair" for i in items),
                      "same_as_v1": same}), flush=True)

    def one(it):
        c = ctx[it["episode_id"]]
        try:
            g = generate(it, tok, base_url, model, budget)
        except Exception as e:
            return dict(it, gen={"error": f"{type(e).__name__}: {str(e)[:300]}"},
                        check={"kept": False, "drop_reasons": ["generation error"]})
        own = parse_answer(g["answer"])
        gf, _ = _features(it["gpt_action"], it["gpt_parent"], c["nodes"], c["grammar"], c["fam"])
        of, oerr = (_features(own["action_text"], own["parent"], c["nodes"], c["grammar"], c["fam"])
                    if not own["error"] else (None, own["error"]))
        cmp = compare(of, gf or [])
        low = g["continuation"].lower()
        hints = [h for h in HINT_PHRASES if h in low]
        reasons = []
        if not g["closed"]:
            reasons.append("force-closed")
        if hints:
            reasons.append("mentions the hint")
        if not cmp["match"]:
            reasons.append(cmp["why"] if of is not None else "own ACTION does not parse")
        return dict(it, gen=g, check={"kept": not reasons, "drop_reasons": reasons, "hint_phrases": hints,
                                      "own_action": own["action_text"], "own_parent": own["parent"],
                                      "own_parse_error": own["error"] or oerr, "compare": cmp})

    with ThreadPoolExecutor(concurrency) as ex:
        res = list(ex.map(one, items))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    kept = []
    with open(out + "_all.jsonl", "w", encoding="utf-8") as fa:
        for r in res:
            p, g, c = r["problem"], r["gen"], r["check"]
            think = r["prefill"] + (g.get("continuation") or "")
            row = {"problem_id": p["problem_id"], "family": p["family"], "family_id": family_of(p["family"]),
                   "split": p.get("split"), "start": p.get("start"), "group_id": p.get("group_id"),
                   "episode_id": r["episode_id"], "j": r["j"], "call": r["call"], "phase": r["phase"],
                   "format": "gpt_v2_plan_first", "teacher_model": r["gpt_model"], "thinking_model": model,
                   "thinking_sampling": SAMPLING, "think_budget": budget, "seed": r["seed"],
                   "chat_template_kwargs": dict(TEMPLATE_KWARGS),
                   "messages": r["msgs"] + [{"role": "assistant", "reasoning_content": think, "content": r["gpt_out"]}],
                   "prefill": r["prefill"], "gpt_output": r["gpt_out"], "gpt_action": r["gpt_action"],
                   "continuation_tokens": g.get("continuation_tokens"), "think_tokens": g.get("think_tokens"),
                   "forced_close": not g.get("closed", False), "own_answer": g.get("answer"),
                   "within_x2": (c.get("compare") or {}).get("within_x2"),
                   "gen": {k: v for k, v in g.items() if k not in ("continuation", "answer")}, "check": c}
            if c.get("kept"):
                comp = tok.encode(think.strip() + "\n</think>\n\n" + r["gpt_out"] + "<|im_end|>",
                                  add_special_tokens=False)
                row.update(supervise="token_ids", prompt_ids=render_ids(tok, r["msgs"]), completion_ids=comp,
                           mask=[1.0] * len(comp), domain=row["family_id"])
                kept.append(row)
            fa.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(out + ".jsonl", "w", encoding="utf-8") as fk:
        for row in kept:
            fk.write(json.dumps(row, ensure_ascii=False) + "\n")
    first, anyr = {}, {}
    for r in res:
        rs = r["check"].get("drop_reasons") or []
        for x in rs:
            anyr[x] = anyr.get(x, 0) + 1
        if rs:
            first[rs[0]] = first.get(rs[0], 0) + 1
    ct_all = [r["gen"]["continuation_tokens"] for r in res if r["gen"].get("continuation_tokens") is not None]
    ct_kept = [r["gen"]["continuation_tokens"] for r in res if r["check"].get("kept")]
    w2 = [r["check"].get("compare", {}).get("within_x2") for r in res if r["check"].get("compare", {}).get("match")]
    summ = {"generated": len(res), "kept": len(kept), "dropped": len(res) - len(kept),
            "dropped_by_first_reason": first, "drop_reasons_any": anyr,
            "continuation_tokens_all": {"median": _q(ct_all, 0.5), "p90": _q(ct_all, 0.9)},
            "continuation_tokens_kept": {"median": _q(ct_kept, 0.5), "p90": _q(ct_kept, 0.9)},
            "own_action_matches": sum(bool(r["check"].get("compare", {}).get("match")) for r in res),
            "matches_within_x2": sum(x is True for x in w2), "matches_outside_x2": sum(x is False for x in w2),
            "repair_generated": sum(r["phase"] == "repair" for r in res),
            "repair_kept": sum(r["phase"] == "repair" and r["check"].get("kept") for r in res),
            "same_as_v1": same}
    L = ["# GPT teacher rows, format v2 (plan-first continuation): the v1 decisions of the 12 A2 T2 episodes", "",
         "Prefill: GPT's rationale as the model's own plan, then 'Checking this against the readings:'; base model "
         "`%s` continues (T 0.6, top-p 0.95, top-k 20, template-default effort), think budget %d from the start "
         "of the think block, then writes its own answer (dropped from the row)." % (model, budget), "",
         "- generated %d, kept %d, dropped %d" % (summ["generated"], summ["kept"], summ["dropped"]),
         "- dropped by first reason: %s" % (json.dumps(first) if first else "none"),
         "- any reason: %s" % (json.dumps(anyr) if anyr else "none"),
         "- own ACTION matches GPT's (verbs, targets, signs): %d; of these within x2 of GPT's magnitudes: %d, "
         "outside: %d" % (summ["own_action_matches"], summ["matches_within_x2"], summ["matches_outside_x2"]),
         "- continuation tokens, all: median %s, p90 %s; kept: median %s, p90 %s" % (
             summ["continuation_tokens_all"]["median"], summ["continuation_tokens_all"]["p90"],
             summ["continuation_tokens_kept"]["median"], summ["continuation_tokens_kept"]["p90"]),
         "- repair decisions: %d generated, %d kept" % (summ["repair_generated"], summ["repair_kept"]), ""]
    for r in res:
        g, c = r["gen"], r["check"]
        cont = g.get("continuation") or ""
        cm = c.get("compare") or {}
        L += ["---", "", "## %s j=%d (%s) - %s" % (r["episode_id"], r["j"], r["phase"], "KEPT" if c.get("kept")
                                                  else "DROPPED: " + "; ".join(c.get("drop_reasons", []))), "",
              "continuation tokens %s (think %s), %s; own ACTION: `%s` (PARENT #%s); GPT ACTION: `%s` (PARENT #%s); "
              "magnitudes within x2: %s %s" % (g.get("continuation_tokens"), g.get("think_tokens"),
                                              g.get("think_end"), c.get("own_action"), c.get("own_parent"),
                                              r["gpt_action"], r["gpt_parent"], cm.get("within_x2"),
                                              cm.get("magnitude_ratios") or "")]
        if c.get("hint_phrases"):
            L.append("hint phrases: %s" % ", ".join(c["hint_phrases"]))
        if g.get("error"):
            L.append("generation error: %s" % g["error"])
        L += ["", "**Continuation (first 600 characters):**", "", "```", cont[:600], "```", ""]
        if len(cont) > 1000:
            L += ["**Continuation (last 400 characters):**", "", "```", cont[-400:], "```", ""]
        elif len(cont) > 600:
            L += ["**Continuation (rest):**", "", "```", cont[600:], "```", ""]
        L += ["**GPT output:**", "", "```", r["gpt_out"], "```", ""]
    with open(out + ".md", "w", encoding="utf-8") as fm:
        fm.write("\n".join(L) + "\n")
    with open(out + ".summary.json", "w", encoding="utf-8") as fs:
        json.dump(summ, fs, indent=1)
    print(json.dumps(summ), flush=True)
    return summ


def main(argv=None):
    p = argparse.ArgumentParser(prog="dopt.sample_rows_v2")
    p.add_argument("--episodes", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", default="base")
    p.add_argument("--out", required=True)
    p.add_argument("--per-episode", type=int, default=5)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--think-budget", type=int, default=8000)
    p.add_argument("--same-as", default=None, help="v1 _all.jsonl: count of the same (episode, j) decisions")
    a = p.parse_args(argv)
    run(a.episodes, a.tokenizer, a.base_url, a.model, a.out, a.per_episode, a.concurrency, a.think_budget,
        a.same_as)


if __name__ == "__main__":
    main()
