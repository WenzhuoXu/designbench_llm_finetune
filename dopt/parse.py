"""Reply and action parsing (spec_v1 §4).

A reply is: thinking (force-closed at think_budget_tokens), then a rationale, then

    ACTION: VERB(arg, ...)        or   ACTION: BUNDLE[VERB(...); VERB(...)]
    PARENT: #id

Format v2 (roundtable P6): there is no STOP reply. A reply reading 'ACTION: STOP'
is an ordinary malformed reply; episodes end only at the budget B or at
max_decisions, with the incumbent carried forward. Every function here is a pure
function of logged fields, so replay re-derives the same classification.
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Tuple

from .env import ArgSpec, Bundle, Edit, VerbSpec

_EDIT_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*\((.*)\)\s*$", re.S)
_BUNDLE_RE = re.compile(r"^\s*BUNDLE\s*\[(.*)\]\s*$", re.S | re.I)


def classify_reply(reply: dict, think_budget: int) -> Tuple[str, Optional[str]]:
    """Thinking is force-closed at the budget (spec_v1 §10), so every reply has
    an answer phase. 'unfinished' remains only for a reply record without one
    (charged); an answer without a valid ACTION/PARENT is 'malformed'."""
    if reply.get("answer") is None:
        return "unfinished", "no answer phase in the reply"
    return "ok", None


_PARENT_FULL = re.compile(r"PARENT:[ \t]*#(\d+)")


def parse_answer(answer: str) -> Dict:
    """Exact parse (coldstart_format_v1 §3), the same for every actor: a
    non-empty rationale, then exactly one line 'ACTION: ...', then exactly one
    line 'PARENT: #id' (blank lines allowed between them), with nothing after.
    Returns {'rationale', 'action_text', 'parent', 'stop' (always False in
    format v2), 'error'}."""
    out = {"rationale": "", "action_text": None, "parent": None, "stop": False, "error": None}
    lines = (answer or "").strip().split("\n")
    a_idx = [i for i, l in enumerate(lines) if l.strip().startswith("ACTION:")]
    p_idx = [i for i, l in enumerate(lines) if l.strip().startswith("PARENT:")]
    if len(a_idx) != 1:
        out["error"] = f"expected exactly one 'ACTION:' line, found {len(a_idx)}"
        return out
    ai = a_idx[0]
    act = lines[ai].strip()[len("ACTION:"):].strip()
    out["action_text"] = act
    out["rationale"] = "\n".join(lines[:ai]).strip()
    if not out["rationale"]:
        out["error"] = "no rationale before the ACTION line"
    elif not act:
        out["error"] = "empty ACTION line"
    elif len(p_idx) != 1:
        out["error"] = f"expected exactly one 'PARENT:' line, found {len(p_idx)}"
    elif p_idx[0] < ai:
        out["error"] = "the PARENT line comes before the ACTION line"
    elif any(l.strip() for l in lines[ai + 1:p_idx[0]]):
        out["error"] = "text between the ACTION and PARENT lines"
    elif any(l.strip() for l in lines[p_idx[0] + 1:]):
        out["error"] = "text after the PARENT line"
    else:
        m = _PARENT_FULL.fullmatch(lines[p_idx[0]].strip())
        if not m:
            out["error"] = "PARENT line is not 'PARENT: #id'"
        else:
            out["parent"] = int(m.group(1))
    return out


def canonical_answer(rationale: str, action_text: str, parent: Optional[int]) -> str:
    """History and target form: the rationale verbatim, then the canonical
    ACTION and PARENT lines."""
    s = f"{rationale.strip()}\nACTION: {action_text}"
    return s + (f"\nPARENT: #{parent}" if parent is not None else "")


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


def _coerce(tok: str, spec: ArgSpec, check_range: bool = True):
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
    if not math.isfinite(v):
        return None, f"{spec.name} must be a finite number, got '{t}'"
    if spec.kind == "int":
        if v != int(v):
            return None, f"{spec.name} must be an integer, got '{t}'"
        v = int(v)
    if not check_range:
        return v, None
    if spec.lo is not None and v < spec.lo:
        return None, f"{spec.name}={t} below the legal range [{spec.lo}, {spec.hi}]"
    if spec.hi is not None and v > spec.hi:
        return None, f"{spec.name}={t} above the legal range [{spec.lo}, {spec.hi}]"
    return v, None


def parse_edit(text: str, verbs: Dict[str, VerbSpec],
               check_range: bool = True) -> Tuple[Optional[Edit], Optional[str]]:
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
        v, err = _coerce(tok, sp, check_range)
        if err:
            return None, f"{name}: {err}"
        args.append(v)
    return Edit(name, tuple(args)), None


def parse_action(text: str, grammar: List[VerbSpec], check_range: bool = True):
    """Edit | Bundle, or (None, reason). With check_range=False only syntax and
    argument types are checked (the teacher's parse test, format v2 #3); range
    errors stay charged apply refusals."""
    verbs = {v.name.upper(): v for v in grammar}
    bm = _BUNDLE_RE.match(text)
    if bm:
        items = _split_top(bm.group(1), ";")
        if len(items) == 1:          # tolerate comma-separated bundles (calls stay whole)
            items = _split_top(bm.group(1), ",")
        edits = []
        for i, it in enumerate(items):
            e, err = parse_edit(it, verbs, check_range)
            if err:
                return None, f"bundle element [{i + 1}]: {err}"
            edits.append(e)
        if not edits:
            return None, "empty bundle"
        return Bundle(tuple(edits)), None
    return parse_edit(text, verbs, check_range)
