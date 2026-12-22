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
Deterministic text checks of Gate 4 (amendment 2): forecast_spans, copies_hint, names_action.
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


def forecast_spans(fam: str, text: str) -> List[str]:
    """Sentences that put a number on a solver output after a prediction marker (amendment 2: none allowed)."""
    out = []
    q = re.compile(_QTY.get(fam, r"$^"), re.I)
    for s in re.split(r"(?<=[.!?;\n])\s+", text or ""):
        if not _PRED.search(s):
            continue
        for m in _PRED.finditer(s):
            tail = s[m.start():]
            if re.search(_NUM, tail) and q.search(tail):
                out.append(s.strip()[:200])
                break
    return out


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
    """(|z|, |a|) in masked tokens."""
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
