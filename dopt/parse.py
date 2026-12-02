"""Reply and action parsing (spec_v1 §4).

A reply is: thinking (within think_budget_tokens), then a rationale, then

    ACTION: VERB(arg, ...)        or   ACTION: BUNDLE[VERB(...); VERB(...)]
    PARENT: #id

`ACTION: STOP` ends the episode early (free; the score carries the incumbent
forward). Every function here is a pure function of logged fields, so replay
re-derives the same classification from the log.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from .env import ArgSpec, Bundle, Edit, VerbSpec

_ACTION_RE = re.compile(r"(?im)^[\s>*_`#-]*ACTION[\s*_`]*:[\s*_`]*")
_PARENT_RE = re.compile(r"(?i)PARENT[\s*_`]*:[\s*_`]*#?\s*(\d+)")
_EDIT_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*\((.*)\)\s*$", re.S)
_BUNDLE_RE = re.compile(r"^\s*BUNDLE\s*\[(.*)\]\s*$", re.S | re.I)


def split_thinking(reasoning: Optional[str], content: Optional[str]) -> Tuple[str, str, bool]:
    """Return (thinking, answer, closed). vLLM with a reasoning parser returns the
    thinking in `reasoning`; without one it is inline as <think>...</think>."""
    content = content or ""
    if reasoning is not None and reasoning != "":
        # The parser only puts text into `content` once </think> was emitted.
        return reasoning, content, bool(content.strip()) or "</think>" in content
    if "</think>" in content:
        head, tail = content.split("</think>", 1)
        return head.replace("<think>", "", 1).strip("\n"), tail, True
    if "<think>" in content:
        return content.replace("<think>", "", 1), "", False
    return "", content, True       # a non-thinking reply


def classify_reply(reply: dict, think_budget: int) -> Tuple[str, Optional[str]]:
    """'ok' or 'unfinished' (spec: a reply that does not finish costs one call
    and produces no action)."""
    if reply.get("error"):
        return "unfinished", f"endpoint error: {reply['error']}"
    if reply.get("finish_reason") == "length":
        return "unfinished", "reply cut at the token limit"
    if not reply.get("think_closed", True):
        return "unfinished", "thinking never closed"
    tt = reply.get("think_tokens")
    if tt is not None and tt > think_budget:
        return "unfinished", f"thinking used {tt} tokens > budget {think_budget}"
    if not (reply.get("answer") or "").strip():
        return "unfinished", "no answer after thinking"
    return "ok", None


def parse_answer(answer: str) -> Dict:
    """Split the post-thinking answer into rationale, action text and parent.
    Returns {'rationale', 'action_text', 'parent', 'stop', 'error'}."""
    out = {"rationale": "", "action_text": None, "parent": None, "stop": False, "error": None}
    matches = list(_ACTION_RE.finditer(answer))
    if not matches:
        out["error"] = "no ACTION: line"
        return out
    m = matches[-1]
    out["rationale"] = answer[:m.start()].strip()
    rest = answer[m.end():]
    pm = None
    for pm_ in _PARENT_RE.finditer(rest):
        pm = pm_
    if pm is not None:
        act = rest[:pm.start()]
        out["parent"] = int(pm.group(1))
    else:
        act = rest
    act = act.strip().strip("`*_ ").strip()
    # keep a bundle that spans lines; a single edit ends at its line
    if not act.upper().startswith("BUNDLE"):
        act = act.splitlines()[0].strip().strip("`*_ ") if act else ""
    act = re.sub(r"\s+", " ", act).strip()
    out["action_text"] = act
    if act.upper().rstrip(".") == "STOP":
        out["stop"] = True
        return out
    if not out["rationale"]:
        out["error"] = "no rationale before ACTION:"
    elif pm is None:
        out["error"] = "no PARENT: #id after ACTION:"
    elif not act:
        out["error"] = "empty ACTION:"
    return out


def _split_top(s: str, seps: str) -> List[str]:
    parts, depth, cur, quote = [], 0, [], None
    for ch in s:
        if quote:
            cur.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in "'\"":
            quote = ch
            cur.append(ch)
        elif ch in "([{":
            depth += 1
            cur.append(ch)
        elif ch in ")]}":
            depth -= 1
            cur.append(ch)
        elif ch in seps and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return [p.strip() for p in parts if p.strip()]


def _coerce(tok: str, spec: ArgSpec):
    t = tok.strip().strip("'\"").strip()
    if spec.kind == "enum":
        for c in spec.choices or ():
            if t.lower() == c.lower():
                return c, None
        return None, f"{spec.name} must be one of {', '.join(spec.choices or ())}, got '{t}'"
    t2 = t.lstrip("#")
    # allow a trailing unit the grammar names, e.g. 0.03 m
    if spec.unit and t2.lower().endswith(spec.unit.lower()):
        t2 = t2[: -len(spec.unit)].strip()
    try:
        v = float(t2)
    except ValueError:
        return None, f"{spec.name} must be a number, got '{t}'"
    if spec.kind == "int":
        if v != int(v):
            return None, f"{spec.name} must be an integer, got '{t}'"
        v = int(v)
    if spec.lo is not None and v < spec.lo:
        return None, f"{spec.name}={t} below the legal range [{spec.lo}, {spec.hi}]"
    if spec.hi is not None and v > spec.hi:
        return None, f"{spec.name}={t} above the legal range [{spec.lo}, {spec.hi}]"
    return v, None


def parse_edit(text: str, verbs: Dict[str, VerbSpec]) -> Tuple[Optional[Edit], Optional[str]]:
    m = _EDIT_RE.match(text)
    if not m:
        return None, f"not a VERB(args) edit: '{text}'"
    name = m.group(1).upper()
    vs = verbs.get(name)
    if vs is None:
        return None, f"unknown verb {m.group(1)}"
    toks = _split_top(m.group(2), ",")
    if len(toks) != len(vs.args):
        return None, f"{name} takes {len(vs.args)} argument(s) ({vs.signature()}), got {len(toks)}"
    args = []
    for tok, sp in zip(toks, vs.args):
        v, err = _coerce(tok, sp)
        if err:
            return None, f"{name}: {err}"
        args.append(v)
    return Edit(name, tuple(args)), None


def parse_action(text: str, grammar: List[VerbSpec]):
    """Edit | Bundle, or (None, reason)."""
    verbs = {v.name.upper(): v for v in grammar}
    bm = _BUNDLE_RE.match(text)
    if bm:
        items = _split_top(bm.group(1), ";")
        if len(items) == 1:          # tolerate comma-separated bundles (calls stay whole)
            items = _split_top(bm.group(1), ",")
        edits = []
        for i, it in enumerate(items):
            e, err = parse_edit(it, verbs)
            if err:
                return None, f"bundle element [{i + 1}]: {err}"
            edits.append(e)
        if not edits:
            return None, "empty bundle"
        return Bundle(tuple(edits)), None
    return parse_edit(text, verbs)
