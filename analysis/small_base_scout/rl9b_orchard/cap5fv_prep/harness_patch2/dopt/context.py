"""The one shared prompt function (spec_v1 §4; coldstart_format_v1 §1). It serves
the teacher, the SFT rows, measurement, the base comparator and RL rollouts.

build_messages(ep, k) gives messages_j for the next decision, from the episode
state alone:
  system       brief_text (task data only), objective and constraints, the
               native grammar, the call-counting rules, and the one
               output-format instruction: think, then a rationale, then one
               ACTION line and one PARENT line. No hints, no effort or length
               instruction.
  user_0       the supplied designs (#0 and the shared prior evaluations) with
               their readings, the incumbent and the budget.
  (assistant_i, user_i) for every earlier LLM decision i:
    assistant_i  content only: the rationale verbatim plus the canonical
                 ACTION and PARENT lines (an unparseable reply is shown as
                 written). Never any reasoning.
    user_i       the solver's reply to that call, in the user role: the full
                 native printout for the last k decisions and for the
                 incumbent's, a one-line factual index entry for older ones.
                 The last user turn also carries the current design, the
                 incumbent and the remaining budget.
No tools, no tool_calls. Rendering (render_ids) is
tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
preserve_thinking=False) with enable_thinking and reasoning_effort unset, so
past assistant turns render as bare content and the prompt ends in
'<|im_start|>assistant\\n<think>\\n'.

fit_messages chooses the largest k <= k_recent for which prompt + think budget
+ answer cap fits the serving length; the k used is stored with the request so
replay rebuilds the same list.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Callable, List, Optional

from .env import fmt_num

DEFAULT_CFG = {"k_recent": 3, "version": "ctx3-format-v2"}

# One serving length for teacher k-fitting, measurement, RL and the SFT trainer (format v2 #4).
MAX_MODEL_LEN = 131072
# The forced-close text the student path appends after thinking (kshot3); its ids count when fitting k.
CLOSE_TEXT = "\n</think>\n\n"
MARGIN_LINE = ("In readings, margin = (value − limit)/|limit| for >=, (limit − value)/|limit| for <=: "
               "a fraction of the limit, positive = satisfied.")


def cfg_of(ep) -> dict:
    c = dict(DEFAULT_CFG)
    c.update(ep.context_cfg or {})
    return c


# ── system and user_0 ───────────────────────────────────────────────────

def _obj_line(p) -> str:
    o = p["objective"]
    s = f"OBJECTIVE: {'minimize' if o['direction'] == 'min' else 'maximize'} {o['name']}"
    if o.get("units"):
        s += f" [{o['units']}]"
    cons = "; ".join(f"{c['name']} {c['op']} {fmt_num(c['limit'])}" + (f" {c['units']}" if c.get("units") else "")
                     for c in p.get("constraints", []))
    return s + ("\nCONSTRAINTS: " + cons if cons else "")


RESULT_TEXT = ("- The episode runs until the budget is used. Your result is the best feasible design in the "
               "tree at that point.")
# cap5fv (stage 66 / 67, coordinator 12-11; PLAN_cap5fv_20261211.md method 6): T4 problems with context_cfg
# "t4_handoff_text" true (off by default; set by dopt_rl/harness_worker.py op_open and dopt.cli llm --t4-handoff-text)
# cap5fv2 (stage 68 / 69, coordinator 12-11 late morning; attack_cap5fv_fallback_20261211.md "Needs amending" 3): the
# sentence states the raw-incumbent fallback (dopt_vm/handoff.py u_step of impl_cap5fv2, the held-out score's rule)
T4_HANDOFF_TEXT = ("- The episode runs until the budget is used. At that point a numerical optimizer re-tunes only the "
                   "continuous variables of the best design in the tree that has the same discrete choices as your last "
                   "evaluated design. If it finds a feasible design, that design is your result, even when a better "
                   "feasible design is in the tree; if it finds none, the best feasible design in the tree is your "
                   "result. Discrete choices are held fixed.")


def _result_line(ep) -> str:
    if cfg_of(ep).get("t4_handoff_text") and str(ep.problem.get("family", ""))[:2] == "T4":
        return T4_HANDOFF_TEXT
    return RESULT_TEXT


def system_text(ep) -> str:
    p = ep.problem
    lines = [
        "You are the optimizer for an engineering design problem. You have the problem's "
        "simulator as a tool: each call evaluates one design and returns its native output.",
        "",
        p["brief_text"].strip(),
        "",
        _obj_line(p),
        MARGIN_LINE,
        "",
        "NATIVE EDITS",
    ]
    for v in ep.grammar:
        lines.append(f"- {v.signature()}: {v.doc}" if v.doc else f"- {v.signature()}")
        for a in v.args:
            lines.append(f"    {a.describe()}")
    lines += [
        "- BUNDLE[EDIT; EDIT; ...]: applies several edits in one call, all or none; if any "
        "element is refused the whole bundle is refused and the state of each element is reported.",
        "Values are applied exactly as written; a value outside its range is refused.",
        "",
        "CALLS",
        f"- You have a budget of {ep.B} simulator calls. Every reply costs one call: an evaluated "
        "design, a refused edit and a reply without a valid ACTION and PARENT all count.",
        "- An edit that reproduces a design already in the tree costs nothing; its stored reading is returned.",
        "- Any design in the tree (#ids) can be the PARENT of your next edit at no cost.",
        _result_line(ep),
        "",
        "REPLY FORMAT",
        "Think first. Then write your rationale for this call, then exactly one line",
        "ACTION: <one native edit, or BUNDLE[...]>",
        "and exactly one line",
        "PARENT: #<id of the design the edit applies to>",
        "with nothing after it.",
    ]
    return "\n".join(lines)


def _node_block(ep, n, label: str) -> str:
    return f"{label}\n{ep.env.describe(n.design)}\n{n.reading}"


def _obj_txt(ep, res) -> str:
    if res.objective is None:
        return "-"
    u = ep.problem["objective"].get("units", "")
    return f"{fmt_num(res.objective)}{(' ' + u) if u else ''}"


def _incumbent_line(ep) -> str:
    inc = ep.incumbent()
    if inc is None:
        return "INCUMBENT: no feasible design yet."
    return f"INCUMBENT: #{inc.id} (best feasible so far), {ep.problem['objective']['name']} {_obj_txt(ep, inc.result)}"


def _budget_line(ep) -> str:
    return f"BUDGET: {ep.calls} of {ep.B} calls used, {ep.remaining} remaining."


def user0_text(ep) -> str:
    """Fixed for the whole episode: the supplied designs, the call-0 incumbent
    and the full budget."""
    parts = ["SUPPLIED DESIGNS (already evaluated, free)"]
    sup = [n for n in ep.nodes if n.source == "supplied"]
    for n in sup:
        lab = "#0 (initial design)" if n.id == 0 else f"#{n.id} (shared prior evaluation)"
        parts += [_node_block(ep, n, lab), ""]
    inc = None
    for n in sup:
        if n.result.feasible and n.result.objective is not None and (inc is None or ep.better(n.result, inc.result)):
            inc = n
    parts.append("INCUMBENT: no feasible design yet." if inc is None else
                 f"INCUMBENT: #{inc.id} (best feasible so far), {ep.problem['objective']['name']} "
                 f"{_obj_txt(ep, inc.result)}")
    parts.append(f"BUDGET: 0 of {ep.B} calls used, {ep.B} remaining.")
    return "\n".join(parts)


# ── turns ───────────────────────────────────────────────────────────────

MISSING_ABS = 1e9          # families' sentinel magnitude for an unmeasured value (common.py MISSING)


def _measured(v) -> bool:
    return v is not None and math.isfinite(v) and abs(v) < MISSING_ABS


def _val(v) -> str:
    """A solver value, or 'n/a' when unmeasured (None, non-finite or the ±1e9 sentinel)."""
    return fmt_num(v) if _measured(v) else "n/a"


def _constraint_values(res) -> str:
    """Every constraint value of a reading (solver facts, format v2 #2)."""
    cs = list(res.constraints or [])
    return (" | " + ", ".join(f"{c.name} {_val(c.value)}" for c in cs)) if cs else ""


def _worst_txt(res) -> str:
    """The worst margin with its constraint's value and limit beside it (format v2 #1);
    an unmeasured worst constraint prints 'n/a' instead of the sentinel margin."""
    wn, wm = res.worst()
    if not wn:
        return ""
    c = next((c for c in res.constraints if c.name == wn), None)
    if c is not None and not _measured(c.value):
        return f" | worst margin {wn} n/a (limit {c.op} {_val(c.limit)})"
    vl = f" (value {_val(c.value)}, limit {c.op} {_val(c.limit)})" if c is not None else ""
    return f" | worst margin {wn} {wm:+.3f}{vl}"


def shown_answer(r) -> str:
    """assistant_i: canonical rationale + ACTION + PARENT, or the reply as written."""
    sh = r.get("shown")
    if sh is not None:
        return sh
    rep = r.get("reply") or {}
    return (rep.get("answer") or "").strip()


def _result_text(ep, r, full: bool) -> str:
    o = r["outcome"]
    k = o["kind"]
    if k in ("solve", "divergence", "archive"):
        n = ep.nodes[o["node"]]
        head = f"CALL {o['call']}: design #{n.id} = {o.get('action_text')} on #{o.get('parent')}"
        if k == "archive":
            head += " (answered from an archived measurement)"
        if full:
            return head + "\n" + n.reading
        fail = f" | solver failure: {n.result.failure}" if n.result.failure else ""
        return (f"{head} | feasible {'yes' if n.result.feasible else 'no'} | "
                f"{ep.problem['objective']['name']} {_obj_txt(ep, n.result)}"
                f"{_constraint_values(n.result)}{_worst_txt(n.result)}{fail}")
    if k == "revisit":
        return f"NO CALL: {o.get('action_text')} on #{o.get('parent')} gives a design identical to #{o['node']}; its reading is unchanged."
    if k == "refused":
        return f"CALL {o['call']}: refused: {o.get('reason')}"
    if k == "malformed":
        return f"CALL {o['call']}: no valid ACTION and PARENT: {o.get('reason')}"
    if k == "unfinished":
        return f"CALL {o['call']}: the reply had no answer."
    return f"{k}: {o.get('reason')}"


def build_messages(ep, k: Optional[int] = None) -> List[dict]:
    cfg = cfg_of(ep)
    k = int(cfg["k_recent"] if k is None else k)
    turns = [r for r in ep.records if r.get("reply") is not None and r["outcome"]["kind"] != "stop"]
    # (format v2 has no STOP reply; the filter keeps older logs replayable)
    msgs = [{"role": "system", "content": system_text(ep)},
            {"role": "user", "content": user0_text(ep)}]
    if not turns:
        return msgs
    inc = ep.incumbent()
    full_t = {r["t"] for r in turns[-k:]} if k > 0 else set()
    if inc is not None and inc.decision is not None:
        full_t.add(inc.decision)
    # readings already printed in full somewhere in the history are not repeated
    shown_full = {r["outcome"]["node"] for r in turns if r["t"] in full_t
                  and r["outcome"]["kind"] in ("solve", "divergence", "archive")}
    shown_full |= {n.id for n in ep.nodes if n.source == "supplied"}
    for i, r in enumerate(turns):
        msgs.append({"role": "assistant", "content": shown_answer(r)})
        txt = _result_text(ep, r, r["t"] in full_t)
        if i == len(turns) - 1:
            cur = ep.nodes[ep.current]
            tail = ["", _design_block(ep, cur, f"CURRENT DESIGN #{cur.id}", cur.id in shown_full)]
            if inc is not None and inc.id != cur.id:
                tail += ["", _design_block(ep, inc, f"INCUMBENT #{inc.id} (best feasible so far)", inc.id in shown_full)]
            else:
                tail += ["", _incumbent_line(ep)]
            tail.append(_budget_line(ep))
            txt = txt + "\n" + "\n".join(tail)
        msgs.append({"role": "user", "content": txt})
    return msgs


def _design_block(ep, n, label: str, reading_shown: bool) -> str:
    """The design state; its reading only when it is not printed in full elsewhere in the prompt."""
    if reading_shown:
        return f"{label} (its reading is shown above)\n{ep.env.describe(n.design)}"
    return _node_block(ep, n, label)


# ── rendering and fitting ───────────────────────────────────────────────

TEMPLATE_KWARGS = {"preserve_thinking": False}     # enable_thinking / reasoning_effort unset


def render_ids(tok, messages: List[dict]) -> List[int]:
    """The shared student-side render (coldstart_format_v1 §1)."""
    out = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, **TEMPLATE_KWARGS)
    # transformers >= 5 returns a BatchEncoding (a UserDict, not a dict) by default
    ids = out["input_ids"] if hasattr(out, "keys") and "input_ids" in out.keys() else out
    if len(ids) and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    ids = [int(x) for x in ids]
    if len(ids) < 8:
        raise ValueError(f"render_ids produced {len(ids)} ids; expected a full prompt")
    return ids


def fit_messages(ep, count: Optional[Callable[[List[dict]], int]], max_len: Optional[int],
                 think_budget: int, answer_cap: int):
    """Largest k <= k_recent whose prompt fits max_len with the think budget and
    answer cap. Returns (messages, k_used, prompt_len or None)."""
    k0 = int(cfg_of(ep)["k_recent"])
    last = None
    for k in range(k0, -1, -1):
        m = build_messages(ep, k)
        if count is None or max_len is None:
            return m, k, None
        n = count(m)
        last = (m, k, n)
        if n + think_budget + answer_cap <= max_len:
            return m, k, n
    return last


def context_record(messages: List[dict], k_used: Optional[int] = None, prompt_len: Optional[int] = None) -> dict:
    h = hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return {"hash": h, "messages": messages, "k_used": k_used, "prompt_len": prompt_len}
