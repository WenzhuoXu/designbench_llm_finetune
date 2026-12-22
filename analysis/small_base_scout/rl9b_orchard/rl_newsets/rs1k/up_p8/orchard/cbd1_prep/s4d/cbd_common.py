"""cbd1 (SFT_GEMINI.md 3.3 with the coordinator gate of 12-21/22, amendments 1-8): helpers shared by the gate scripts.

Scope: method and data only.

Values (the same oracles as beam_collect.py, Stream 1's own value function):
  crossing value  X(n) = w(c) q_join(raw objective of n), w(c) = .3 + .7 (41 - c) / 40, q_join on configs/q_table_fcr1.json;
                  0 for an infeasible n.
  basin value     T3  V(n) = min(raw mass, m_cont(n)) (pkval.t3_cont, fin_t3f unrounded; None without a valid m_cont);
                      lower is better.
                  T4  V(n) = min(raw cost, fin_t4d1 hw finish of n) (t4val.finished); lower is better.
                  T1pub O(n) = max(raw FOM, t1tree.value best_obj) (L_full holding M fixed); higher is better.
Classes: T3 t3val.class_key, T4 t4val.class_key, T1pub pkval.m_class (the integer multipliers M).
Deterministic text checks of Gate 4 (amendment 2): copies_hint, names_action; amendment 10 (cbd1_s4b, stage 98v4b):
hint_reference rejects a candidate that speaks of the given decision; same_action requires the reply's own action to be a+;
forecast sentences (forecast_char_spans) no longer reject: forecast_mask gives their tokens loss weight 0 on y+ and y-.
Amendment 11 (cbd1_s4c, stage 98v4c): COND_REF (amendment 10's pattern plus the condenser's own input names),
names_all (capped turns: every verb and every edited element), Grounding (a number found in none of a side's inputs after
rounding) and sentence_mask (forecast or ungrounded sentences of the think and the rationale at mask 0).
"""
from __future__ import annotations

import json
import math
import os
import re
from typing import Dict, List, Optional, Tuple

B = 40
HINT_TAG = "DECISION TO EXPLAIN"          # marker of the rationalisation request (cbd_gen.py); never in a kept text


def w_call(c: int) -> float:
    return 0.3 + 0.7 * (41 - int(c)) / 40.0


def fam_of(problem: dict) -> str:
    from dopt.families import family_of
    return str(family_of(problem["family"]))


def feas(n) -> bool:
    return bool(n.result.feasible) and n.result.objective is not None


def failed(n) -> bool:
    return bool(getattr(n.result, "failure", None))


def class_of(fam: str, design: dict) -> Optional[str]:
    if fam == "T3":
        from dopt_rl import t3val
        return t3val.class_key(design)
    if fam == "T4":
        from dopt_rl import t4val
        return str(t4val.class_key(design))
    if fam == "T1pub":
        from dopt_rl import pkval
        return str(pkval.m_class(design))
    return None


def x_value(ep, n) -> float:
    if n is None or not feas(n):
        return 0.0
    from dopt_rl import t1tree
    return float(w_call(int(n.call)) * t1tree.q_join(ep.problem, float(n.result.objective)))


def basin_value(ep, fam: str, n) -> Optional[float]:
    """V(n) (T3, T4: lower is better) or O(n) (T1pub: higher is better); None when n is infeasible or unvalued."""
    if n is None or not feas(n):
        return None
    raw = float(n.result.objective)
    if fam == "T3":
        from dopt_rl import pkval
        m = pkval.t3_cont(ep.problem, n)
        return None if m is None else min(raw, float(m))
    if fam == "T4":
        from dopt_rl import t4val
        fh = (t4val.finished(ep.problem, n) or {}).get("objective")
        return raw if fh is None else min(raw, float(fh))
    if fam == "T1pub":
        from dopt_rl import t1tree
        o = t1tree.value(ep.env, ep.problem, n.design, n.result, design_key=n.key)
        b = o.get("best_obj")
        return raw if b is None else max(raw, float(b))
    raise RuntimeError(f"family {fam} has no basin value in cbd1")


def at_least_as_good(fam: str, a: Optional[float], b: Optional[float]) -> bool:
    """a is at least as good as b (T1pub: higher is better; T3 / T4: lower)."""
    if a is None:
        return False
    if b is None:
        return True
    return a >= b if fam == "T1pub" else a <= b


# ── action text: verbs and the elements / parameters it names ────────────────────────────────────────────────────
_CALL = re.compile(r"([A-Z][A-Z0-9_]{2,})\(([^()]*)\)")


def action_parts(action_text: str) -> List[Tuple[str, str]]:
    """[(VERB, first argument)] of every edit in an action (a BUNDLE[...] or one edit)."""
    return [(m.group(1), m.group(2).split(",")[0].strip()) for m in _CALL.finditer(action_text or "")
            if m.group(1) != "BUNDLE"]


def _verb_forms(v: str) -> List[str]:
    return [v.lower(), v.lower().replace("_", " ")]


def _elem_forms(fam: str, e: str) -> List[str]:
    e = e.strip().strip("'\"")
    if not e:
        return []
    if re.fullmatch(r"\d+", e):
        if fam == "T3":                 # members are written m<k>, joints n<k> in the T3 brief
            return [f"m{e}", f"member {e}", f"members {e}", f"n{e}", f"node {e}", f"joint {e}", f"#{e}"]
        return [e]
    return [e.lower()]


def names_action(fam: str, text: str, action_text: str) -> bool:
    """Amendment 2: the text names every verb of a_t^+ and at least one element / parameter it edits."""
    parts = action_parts(action_text)
    if not parts:
        return False
    t = (text or "").lower()
    for v in sorted({p[0] for p in parts}):
        if not any(f in t for f in _verb_forms(v)):
            return False
    for _, e in parts:
        for f in _elem_forms(fam, e):
            if re.search(r"(?<![a-z0-9_])" + re.escape(f) + r"(?![a-z0-9_])", t):
                return True
    return False


# numeric forecast of a solver output: a prediction marker and a number with a solver-output quantity in one sentence
_PRED = re.compile(r"\b(will|would|should|expect\w*|predict\w*|estimat\w*|likely|probably|anticipat\w*|project\w*|"
                   r"becomes?|end up|result in|bring\w* (?:it|the \w+) (?:to|down to|up to)|drop\w* to|ris\w* to|"
                   r"fall\w* to|go(?:es)? (?:down|up) to)\b|≈|~", re.I)
_QTY = {
    "T3": r"(kg|mass|fos|factor of safety|stress|mpa|gpa|deflection|mm\b|displacement|buckling|yield)",
    "T4": r"(°c|degc|\bc\b|temperature|tj\b|t_j|kelvin|\bk\b|cost|thermal resistance|k/w|w/mk|hot ?spot)",
    "T1pub": r"(db|gain|mhz|ghz|khz|hz|phase margin|pm\b|°|deg|μw|uw|mw|power|v/μs|v/us|slew|fom|ugf|ugbw|bandwidth|"
             r"settling|ns\b|μs|us\b|swing|offset|cmrr|psrr|noise)",
}
_NUM = r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?"


def _sentence_spans(text: str) -> List[Tuple[int, int]]:
    """(start, end) of every sentence, split as before (after . ! ? ; or a newline), surrounding whitespace excluded."""
    out, i = [], 0
    cuts = [(m.start(), m.end()) for m in re.finditer(r"(?<=[.!?;\n])\s+", text or "")] + [(len(text or ""),) * 2]
    for a, b in cuts:
        seg = text[i:a]
        if seg.strip():
            lo = i + len(seg) - len(seg.lstrip())
            out.append((lo, lo + len(seg.strip())))
        i = b
    return out


def _is_forecast(q, s: str) -> bool:
    for m in _PRED.finditer(s):
        tail = s[m.start():]
        if re.search(_NUM, tail) and q.search(tail):
            return True
    return False


def forecast_char_spans(fam: str, text: str) -> List[Tuple[int, int]]:
    """Exact character spans of the sentences that put a number on a solver output after a prediction marker."""
    q = re.compile(_QTY.get(fam, r"$^"), re.I)
    return [(a, b) for a, b in _sentence_spans(text or "") if _is_forecast(q, text[a:b])]


def forecast_spans(fam: str, text: str) -> List[str]:
    """The forecast sentences themselves, whole (amendment 10: masked, not a reason to reject)."""
    return [text[a:b] for a, b in forecast_char_spans(fam, text)]


# amendment 10.2: a candidate that speaks of the given decision is rejected (coordinator's pattern, case-insensitive)
HINT_REF = re.compile(
    r"\b(already|been|was|is) (?:already )?(?:been )?(?:chosen|decided|selected|prescribed|dictated)\b"
    r"|\b(?:chosen|given|target|provided|specified|prescribed|requested|intended|suggested|stated) "
    r"(?:action|decision|bundle|edit|move)s?\b"
    r"|\b(?:the|this) (?:prompt|user|system|note|notes|digest|instructions?|request|message)(?:\W+\w+){0,3}?\W+"
    r"(?:says?|said|asks?|asked|wants?|tells?|told|gives?|gave|states?|shows?|requests?|includes?)\b"
    r"|\b(?:prompt|user|note|digest)'s\b"
    r"|\basked to (?:explain|justify|reason|rationali)"
    r"|\b(?:explain|justify|rationali[sz]e) (?:it|this|the (?:decision|action|choice))\b"
    r"|decision to explain|as if I", re.I)


def hint_reference(text: str) -> Optional[str]:
    m = HINT_REF.search(text or "")
    return m.group(0) if m else None


def same_action(a: Optional[str], b: Optional[str], grammar) -> bool:
    """Amendment 10.3: the same set of edits with the same values (dopt.parse.parse_action, ranges unchecked)."""
    if a is None or b is None:
        return False
    if a.strip() == b.strip():
        return True
    from dopt.parse import parse_action
    x, e1 = parse_action(a.strip(), grammar, check_range=False)
    y, e2 = parse_action(b.strip(), grammar, check_range=False)
    if e1 or e2 or x is None or y is None:
        return False
    key = lambda e: (e.verb.upper(), repr(tuple(e.args)))          # noqa: E731
    ex = x.edits if hasattr(x, "edits") else (x,)
    ey = y.edits if hasattr(y, "edits") else (y,)
    return sorted(map(key, ex)) == sorted(map(key, ey))


# ── token offsets of a byte-level BPE id sequence (the Qwen tokenizers: ByteLevel decoder) ─────────────────────────
_BD = None


def _byte_decoder() -> Dict[str, int]:
    global _BD
    if _BD is None:
        bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\u00a1"), ord("\u00ac") + 1)) + \
            list(range(ord("\u00ae"), ord("\u00ff") + 1))
        cs, n = bs[:], 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        _BD = {chr(c): b for b, c in zip(bs, cs)}
    return _BD


def token_char_ranges(tok, ids: List[int]) -> Tuple[str, List[Tuple[int, int]]]:
    """(text, [(char start, char end) per token]) with text = the bytes of the ids (invalid UTF-8 bytes kept as lone
    surrogates, so offsets stay exact)."""
    bd = _byte_decoder()
    pieces = []
    for i, t in zip(ids, tok.convert_ids_to_tokens(list(ids))):
        try:
            pieces.append(bytes(bd[c] for c in t))
        except (KeyError, TypeError):
            pieces.append(tok.decode([i]).encode("utf-8"))
    full = b"".join(pieces)
    text = full.decode("utf-8", "surrogateescape")
    c_at, bp = [0] * (len(full) + 1), 0
    for ci, ch in enumerate(text):
        nb = len(ch.encode("utf-8", "surrogateescape"))
        for k in range(nb):
            c_at[bp + k] = ci
        bp += nb
    c_at[len(full)] = len(text)
    out, bp = [], 0
    for p in pieces:
        out.append((c_at[bp], c_at[bp + len(p) - 1] + 1) if p else (c_at[bp], c_at[bp]))
        bp += len(p)
    return text, out


def forecast_mask(fam: str, sd: dict, tok) -> List[int]:
    """Amendment 10.1: 0 on every token of a forecast sentence of the think (the first z_len ids) or of the rationale
    (the answer ids before its ACTION line), 1 elsewhere."""
    ids, z = list(sd["ids"]), int(sd["z_len"])
    fm = [1] * len(ids)
    for lo, hi, ans in ((0, z, False), (z, len(ids), True)):
        if hi <= lo:
            continue
        text, rng = token_char_ranges(tok, ids[lo:hi])
        lim = len(text)
        if ans:
            k = text.find("ACTION:")
            lim = k if k >= 0 else lim
        mark = [0] * (len(text) + 1)
        for a, b in forecast_char_spans(fam, text[:lim]):
            for c in range(a, b):
                mark[c] = 1
        pre = [0]
        for v in mark:
            pre.append(pre[-1] + v)
        for j, (a, b) in enumerate(rng):
            if b > a and pre[b] - pre[a] > 0:
                fm[lo + j] = 0
    return fm


def copies_hint(text: str, action_text: str) -> bool:
    """Amendment 2: no hint or target text copied (the request marker, the ACTION line, the full action string)."""
    t = text or ""
    if HINT_TAG.lower() in t.lower() or "ACTION:" in t or "PARENT:" in t:
        return True
    a = (action_text or "").strip()
    return bool(a) and len(a) >= 12 and a in t


# ── think-length cap of Gate 4: L_cap(f) = min(6,400, q75 of M_RL's valid think lengths on family f) ─────────────
def l_cap(cap_table: Dict[str, float], fam: str) -> int:
    q = cap_table.get(fam)
    return int(min(6400, int(q))) if q is not None else 6400


# ── pair rows (the trainer's input; trainer.py _cbd_rows): one side = response ids, mask, z_len ──────────────────
# The response is laid out as the agent loop lays out a decision (agent_loop.py _decide): think ids, then '</think>' with
# mask 1 when the think closed naturally, or the forced close ids with mask 0; then the answer ids ending in <|im_end|>.
# z = the first z_len response tokens (think + close), a = the rest. Span weights (SFT_GEMINI.md 3.5) count masked tokens.
def side(think_ids: List[int], closed: bool, close_ids: List[int], think_end_id: int, ans_ids: List[int]) -> dict:
    t = list(think_ids)
    if closed:
        ids, mask = t + [think_end_id], [1] * (len(t) + 1)
    else:
        ids, mask = t + list(close_ids), [1] * len(t) + [0] * len(close_ids)
    z_len = len(ids)
    ids, mask = ids + list(ans_ids), mask + [1] * len(ans_ids)
    return {"ids": ids, "mask": mask, "z_len": z_len}


def span_tokens(s: dict) -> Tuple[int, int]:
    """(|z|, |a|) in loss tokens (the side's mask: forced-close ids and, amendment 10, forecast sentences at 0)."""
    z = sum(s["mask"][: s["z_len"]])
    return int(z), int(sum(s["mask"][s["z_len"]:]))


def answer_lead(resp_ids: List[int], z_len: int, tok) -> List[int]:
    """Leading whitespace tokens of an answer span (as the model writes them after '</think>')."""
    out = []
    for t in resp_ids[z_len:]:
        if tok.decode([t]).strip() == "":
            out.append(int(t))
        else:
            break
    return out


def local_path(p: Optional[str]) -> Optional[str]:
    """Paths written on another cluster (drc's Stream 1 roots, copied to Orchard): CBD_PATH_MAP='old=new[;old=new]'."""
    if not p:
        return p
    for kv in (os.environ.get("CBD_PATH_MAP") or "").split(";"):
        if "=" in kv:
            a, b = kv.split("=", 1)
            if p.startswith(a):
                return b + p[len(a):]
    return p


def read_jsonl(path: str) -> List[dict]:
    out = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    out.append(json.loads(line))
    return out


def append_jsonl(path: str, rec: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


# ── amendment 11 ────────────────────────────────────────────────────────────────────────────────────────────────────
COND_REF = re.compile(HINT_REF.pattern + r"|\bsource (?:thought|text|answer)s?\b|\boriginal reasoning\b|\breasoning trace\b"
                      r"|\bproblem[ _]prompt\b|PROBLEM_PROMPT|SOURCE_THOUGHT|SOURCE_ANSWER", re.I)


def cond_reference(text: str) -> Optional[str]:
    m = COND_REF.search(text or "")
    return m.group(0) if m else None


def _names_elem(fam: str, t: str, e: str) -> bool:
    return any(re.search(r"(?<![a-z0-9_])" + re.escape(f) + r"(?![a-z0-9_])", t) for f in _elem_forms(fam, e))


def names_all(fam: str, text: str, action_text: str) -> bool:
    """Amendment 11.4 (capped turns): the text names every verb and every edited element of the action."""
    parts = action_parts(action_text)
    if not parts:
        return False
    t = (text or "").lower()
    if not all(any(f in t for f in _verb_forms(v)) for v in {p[0] for p in parts}):
        return False
    return all(_names_elem(fam, t, e) for e in {p[1] for p in parts})


def names_parent(text: str, parent) -> bool:
    if parent is None:
        return True
    return bool(re.search(r"(?:#|\bdesign #?|\bparent #?)" + str(int(parent)) + r"(?!\d)", text or "", re.I))


_NUMTOK = re.compile(r"(?<![A-Za-z_\d.])(\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")
_SCALE = (1.0, 1e3, 1e6, 1e9, 1e12, 1e-3, 1e-6, 1e-9, 1e-12, 100.0, 0.01)


class Grounding:
    """Numbers of a side's inputs. A number n written with d decimals is grounded when some input value v (or v under
    an SI prefix or percent scaling) rounds to n at d decimals; one in e-notation when it agrees at n's significant
    figures."""

    def __init__(self, *texts: str):
        vals = set()
        for t in texts:
            for m in _NUMTOK.finditer(t or ""):
                try:
                    vals.add(float(m.group(1)))
                except ValueError:
                    pass
        self.vals = [v * k for v in vals for k in _SCALE]
        self._dec: Dict[int, set] = {}
        self._sig: Dict[int, set] = {}

    def ok(self, n: str) -> bool:
        try:
            x = float(n)
        except ValueError:
            return True
        if "e" in n.lower():
            mant = n.lower().split("e")[0].replace(".", "").lstrip("0") or "0"
            sf = max(1, min(12, len(mant)))
            if sf not in self._sig:
                self._sig[sf] = {float(f"{v:.{sf - 1}e}") for v in self.vals}
            return float(f"{x:.{sf - 1}e}") in self._sig[sf]
        d = len(n.split(".")[1]) if "." in n else 0
        d = min(d, 12)
        if d not in self._dec:
            self._dec[d] = {round(v, d) for v in self.vals}
        return round(x, d) in self._dec[d]

    def ungrounded(self, sentence: str) -> List[str]:
        return [m.group(1) for m in _NUMTOK.finditer(sentence or "") if not self.ok(m.group(1))]


def sentence_mask(fam: str, sd: dict, tok, grounding: Optional[Grounding] = None, st: Optional[dict] = None) -> List[int]:
    """0 on every token of a sentence of the think (first z_len ids) or the rationale (answer ids before ACTION:) that
    is a forecast (amendment 10) or, with grounding, carries a number found in none of the side's inputs (amendment 11.6)."""
    ids, z = list(sd["ids"]), int(sd["z_len"])
    q = re.compile(_QTY.get(fam, r"$^"), re.I)
    fm = [1] * len(ids)
    for lo, hi, ans in ((0, z, False), (z, len(ids), True)):
        if hi <= lo:
            continue
        text, rng = token_char_ranges(tok, ids[lo:hi])
        lim = len(text)
        if ans:
            k = text.find("ACTION:")
            lim = k if k >= 0 else lim
        mark = [0] * (len(text) + 1)
        for a, b in _sentence_spans(text[:lim]):
            sent = text[a:b]
            why = "forecast" if _is_forecast(q, sent) else \
                ("ungrounded" if grounding is not None and grounding.ungrounded(sent) else None)
            if why:
                if st is not None:
                    st[why + " sentences"] = st.get(why + " sentences", 0) + 1
                for c in range(a, b):
                    mark[c] = 1
        pre = [0]
        for v in mark:
            pre.append(pre[-1] + v)
        for j, (a, b) in enumerate(rng):
            if b > a and pre[b] - pre[a] > 0:
                fm[lo + j] = 0
    return fm


# ── amendment 12 ────────────────────────────────────────────────────────────────────────────────────────────────────
COND_REF_V2 = re.compile(
    r"\binstructions?\b|\bprompt\b|PROBLEM_PROMPT|SOURCE_THOUGHT|SOURCE_ANSWER|\bthe user\b|\buser's\b"
    r"|\bsource (?:thought|text|answer|reasoning)s?\b|\boriginal (?:reasoning|thought|text|trace)s?\b"
    r"|\balready (?:been )?(?:chosen|decided)\b", re.I)


def cond_reference_v2(text: str) -> Optional[str]:
    m = COND_REF_V2.search(text or "")
    return m.group(0) if m else None


def _edits(action_text: str) -> List[Tuple[str, List[str]]]:
    """[(VERB, [arguments])] of every edit of an action (a BUNDLE[...] or one edit)."""
    out = []
    for m in _CALL.finditer(action_text or ""):
        if m.group(1) == "BUNDLE":
            continue
        out.append((m.group(1), [x.strip() for x in m.group(2).split(",") if x.strip()]))
    return out


def _verb_any_form(v: str, t: str) -> bool:
    """The verb in any form: its full name (underscores or spaces), or its first word as a stem (MOVE_SINK -> moving,
    moved, moves; SET_REGION_K -> set, setting)."""
    if any(f in t for f in _verb_forms(v)):
        return True
    w = v.lower().split("_")[0]
    stem = w[:-1] if len(w) > 3 and w.endswith("e") else w
    return bool(re.search(r"\b" + re.escape(stem) + r"\w*", t))


def names_edit(fam: str, text: str, action_text: str) -> bool:
    """Amendment 12.2: the text names at least one edited element or parameter (a non-numeric argument, or the element
    id in the family's forms), and the verb (any form) or one target value (after rounding) of that edit."""
    t = (text or "").lower()
    g = None
    for verb, args in _edits(action_text):
        named = False
        for k, a in enumerate(args):
            if k == 0 or not _is_num(a):
                if _names_elem(fam, t, a):
                    named = True
                    break
        if not named:
            continue
        if _verb_any_form(verb, t):
            return True
        if g is None:
            g = Grounding(text)
        if any(_is_num(a) and g.ok(a.strip().strip("[]()")) for a in args[1:]):
            return True
    return False


def _is_num(a: str) -> bool:
    try:
        float(a.strip().strip("[]()"))
        return True
    except ValueError:
        return False

