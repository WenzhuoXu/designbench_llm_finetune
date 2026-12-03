"""Teacher reply acceptance (coldstart_format_v1 §3). Pure functions of the
logged draw, so replay re-derives which draw was executed.

A draw is accepted only if:
  - finish_reason is 'stop';
  - its reasoning is non-empty plain reasoning text (no summary or encrypted
    reasoning blocks);
  - its content parses exactly (parse.parse_answer), PARENT names an
    existing design, and the ACTION passes parse.parse_action's syntax and
    argument-type checks (format v2 #3; range errors and illegal states stay
    charged apply refusals, so recovery is still taught);
  - neither reasoning nor content holds a think tag or any string of a Qwen
    special token;
  - no language mixing (no CJK, kana, Hangul, Cyrillic, Arabic, Hebrew, Thai
    or Devanagari characters) and no teacher self-naming;
  - len(Qwen ids of reasoning.strip()+'\\n</think>') <= think budget and
    len(Qwen ids of content.strip()+'<|im_end|>') <= answer cap (both counted
    by the actor with the student tokenizer and logged with the draw).

A reply may carry `acceptance` (evaluation-only actors, teacher.py eval_only):
reasoning_text False drops the two reasoning-text checks; think_count
'usage.reasoning_tokens' counts the think budget on the draw's
think_usage_tokens (the endpoint's usage) instead of the Qwen count.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

from .parse import parse_action, parse_answer

DEFAULT_SPECIAL = ("<think>", "</think>", "<|im_start|>", "<|im_end|>", "<|endoftext|>",
                   "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>")
_SCRIPT = re.compile(r"[\u0400-\u04ff\u0590-\u05ff\u0600-\u06ff\u0900-\u097f\u0e00-\u0e7f"
                     r"\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff66-\uff9f]")
_SELF = re.compile(r"deep\s*-?\s*seek", re.I)
OVER_BUDGET = "thinking "          # prefix of the over-budget failure text below


def draw_parse(draw: dict, n_nodes: int, grammar=None) -> dict:
    p = parse_answer(draw.get("content") or "")
    if p["error"] is None and not (0 <= p["parent"] < n_nodes):
        p = dict(p, error=f"PARENT #{p['parent']} does not exist")
    if p["error"] is None and grammar is not None:
        _a, err = parse_action(p["action_text"], grammar, check_range=False)
        if err:
            p = dict(p, error=f"ACTION: {err}")
    return p


def over_budget_only(failures: List[str]) -> bool:
    """The draw failed only because its thinking ran over the budget (format v2 #7)."""
    return bool(failures) and all(f.startswith(OVER_BUDGET) for f in failures)


def draw_failures(draw: dict, parsed: dict, think_budget: int, answer_cap: int,
                  special: Optional[List[str]] = None, acceptance: Optional[dict] = None) -> List[str]:
    acc = acceptance or {}
    f = []
    if draw.get("error"):
        f.append(f"endpoint error: {draw['error']}")
    if draw.get("finish_reason") != "stop":
        f.append(f"finish_reason {draw.get('finish_reason')!r}")
    rs = (draw.get("reasoning") or "").strip()
    if acc.get("reasoning_text", True):
        if not rs:
            f.append("empty reasoning")
        bad_types = [t for t in (draw.get("reasoning_types") or []) if t != "reasoning.text"]
        if bad_types:
            f.append(f"reasoning blocks of type {sorted(set(bad_types))}")
    if parsed.get("error"):
        f.append(f"parse: {parsed['error']}")
    content = draw.get("content") or ""
    for s in (special or DEFAULT_SPECIAL):
        if s in rs or s in content:
            f.append(f"special-token string {s!r}")
            break
    if _SCRIPT.search(rs) or _SCRIPT.search(content):
        f.append("language mixing")
    if _SELF.search(rs) or _SELF.search(content):
        f.append("teacher self-naming")
    tt, at = draw.get("think_qwen_tokens"), draw.get("answer_qwen_tokens")
    if acc.get("think_count") == "usage.reasoning_tokens":
        ut = draw.get("think_usage_tokens")
        if ut is None or ut > think_budget:
            f.append(f"thinking {ut} reasoning tokens (usage) > budget {think_budget}")
    elif tt is None or tt > think_budget:
        f.append(f"thinking {tt} Qwen tokens > budget {think_budget}")
    if at is None or at > answer_cap:
        f.append(f"answer {at} Qwen tokens > cap {answer_cap}")
    return f


def choose_draw(reply: dict, n_nodes: int, think_budget: int,
                grammar=None) -> Tuple[Optional[int], bool, List[dict]]:
    """(index of the draw to execute or None, accepted, per-draw verdicts).
    The first accepted draw is executed (accepted=True). Otherwise the latest
    draw that parses is executed without a row (accepted=False). If none
    parses: None (a format refusal, charged one call)."""
    cap = int(reply.get("answer_cap", 1024))
    special = reply.get("special_strings")
    verdicts = []
    for d in reply["draws"]:
        p = draw_parse(d, n_nodes, grammar)
        fails = draw_failures(d, p, think_budget, cap, special, reply.get("acceptance"))
        verdicts.append({"parses": p["error"] is None, "accepted": not fails, "failures": fails, "parsed": p})
    for i, v in enumerate(verdicts):
        if v["accepted"]:
            return i, True, verdicts
    for i in range(len(verdicts) - 1, -1, -1):
        if verdicts[i]["parses"]:
            return i, False, verdicts
    return None, False, verdicts
