"""Context builder (spec_v1 §4): the prompt at each decision is rebuilt from the
episode state alone, so any decision prefix in a log can be replayed exactly.

Order (static first, so the server's prefix cache is shared across decisions
of one problem):
  system:  brief, native grammar, call-counting rules, reply format
  user:    objective and constraints, supplied designs (#0 and the shared prior
           evaluations, with readings), then the dynamic part: compact factual
           call index, retained rationales, the last k full responses plus the
           incumbent's, the current and incumbent designs with readings, and
           the remaining budget.
Past thinking never enters the prompt; it stays in the log.
"""

from __future__ import annotations

import hashlib
import json
from typing import List, Optional

from .env import fmt_num

DEFAULT_CFG = {"k_recent": 3, "rationale_chars": 400, "version": "ctx1"}


def cfg_of(ep) -> dict:
    c = dict(DEFAULT_CFG)
    c.update(ep.context_cfg or {})
    return c


def system_text(ep) -> str:
    p = ep.problem
    lines = [
        "You are the optimizer for an engineering design problem. You have the problem's "
        "simulator as a tool: each call evaluates one design and returns its native output.",
        "",
        "DESIGN BRIEF",
        p["brief_text"].strip(),
        "",
        "NATIVE EDITS",
    ]
    for v in ep.grammar:
        lines.append(f"- {v.signature()}: {v.doc}".rstrip(": "))
        for a in v.args:
            lines.append(f"    {a.describe()}")
    lines += [
        "- BUNDLE[EDIT; EDIT; ...]: applies several edits in one call, all or none; "
        "if any element is refused the whole bundle is refused and the state of each "
        "element is reported.",
        "",
        "CALLS",
        f"- You have a budget of {ep.B} simulator calls. Every reply costs one call: an "
        "evaluated design, a refused edit, a reply without a valid ACTION/PARENT, and a "
        "reply whose thinking does not finish within the thinking budget all count.",
        "- An edit that reproduces a design already in the tree costs nothing; its stored "
        "reading is returned.",
        "- Any design in the tree (#ids below) can be the PARENT of your next edit at no cost.",
        "- Your result is the best feasible design in the tree when the budget ends. "
        "ACTION: STOP ends the episode early.",
        "",
        "REPLY FORMAT",
        f"Think first; thinking is limited to {ep.think_budget} tokens. After thinking, write "
        "your rationale for this call, then exactly:",
        "ACTION: <one native edit, or BUNDLE[...]>",
        "PARENT: #<id of the design the edit applies to>",
    ]
    return "\n".join(lines)


def _obj_line(p) -> str:
    o = p["objective"]
    s = f"OBJECTIVE: {'minimize' if o['direction'] == 'min' else 'maximize'} {o['name']}"
    if o.get("units"):
        s += f" [{o['units']}]"
    cons = "; ".join(f"{c['name']} {c['op']} {fmt_num(c['limit'])}" + (f" {c['units']}" if c.get("units") else "")
                     for c in p.get("constraints", []))
    return s + ("\nCONSTRAINTS: " + cons if cons else "")


def _node_block(ep, n, label: str) -> str:
    return f"{label}\n{ep.env.describe(n.design)}\n{n.reading}"


def static_user_text(ep) -> str:
    p = ep.problem
    parts = [_obj_line(p), "", "SUPPLIED DESIGNS (already evaluated, free)"]
    for n in ep.nodes:
        if n.source != "supplied":
            continue
        lab = "#0 (initial design)" if n.id == 0 else f"#{n.id} (shared prior evaluation)"
        parts.append(_node_block(ep, n, lab))
        parts.append("")
    return "\n".join(parts).rstrip()


def _obj_txt(ep, res) -> str:
    if res.objective is None:
        return "-"
    u = ep.problem["objective"].get("units", "")
    return f"{fmt_num(res.objective)}{(' ' + u) if u else ''}"


def call_index(ep) -> str:
    rows = ["call | id | parent | action | feasible | objective | worst margin | note"]
    for r in ep.records:
        o = r["outcome"]
        call = str(o["call"]) if o["charged"] else "free"
        act = o.get("action_text") or ((r.get("parsed") or {}).get("action_text")) or "-"
        par = f"#{o['parent']}" if o.get("parent") is not None else "-"
        if o["kind"] in ("solve", "divergence", "archive", "revisit") and o.get("node") is not None:
            n = ep.nodes[o["node"]]
            wn, wm = n.result.worst()
            wtxt = f"{wn} {wm:+.3f}" if wn else "-"
            note = {"solve": "", "archive": "archived measurement", "divergence": f"solver failure: {n.result.failure}",
                    "revisit": f"same design as #{n.id}"}[o["kind"]]
            rows.append(f"{call} | #{n.id} | {par} | {act} | {'yes' if n.result.feasible else 'no'} | "
                        f"{_obj_txt(ep, n.result)} | {wtxt} | {note}".rstrip(" |"))
        elif o["kind"] == "stop":
            continue
        else:
            rows.append(f"{call} | - | {par} | {act} | - | - | - | {o['kind']}: {o.get('reason')}")
    return "\n".join(rows)


def _answer_of(r) -> Optional[str]:
    rep = r.get("reply")
    if not rep:
        return None
    a = (rep.get("answer") or "").strip()
    return a or None


def dynamic_user_text(ep) -> str:
    cfg = cfg_of(ep)
    k = int(cfg["k_recent"])
    parts: List[str] = []
    if ep.records:
        parts += ["CALL INDEX", call_index(ep), ""]
    with_answer = [r for r in ep.records if _answer_of(r)]
    recent = with_answer[-k:] if k > 0 else []
    inc = ep.incumbent()
    inc_rec = None
    if inc is not None and inc.decision is not None:
        inc_rec = ep.records[inc.decision]
    full_ts = {r["t"] for r in recent} | ({inc_rec["t"]} if inc_rec is not None and _answer_of(inc_rec) else set())
    rats = []
    for r in ep.records:
        if r["t"] in full_ts:
            continue
        pr = r.get("parsed") or {}
        rat = (pr.get("rationale") or "").strip()
        if not rat:
            continue
        n = int(cfg["rationale_chars"])
        if len(rat) > n:
            rat = rat[:n].rstrip() + " ..."
        o = r["outcome"]
        tag = f"#{o['node']}" if o.get("node") is not None else o["kind"]
        rats.append(f"[call {o['call'] if o['charged'] else 'free'} -> {tag}] {rat}")
    if rats:
        parts += ["RATIONALES (earlier calls)", *rats, ""]

    def _full(r, title):
        o = r["outcome"]
        tag = f"#{o['node']}" if o.get("node") is not None else o["kind"]
        return f"{title} [call {o['call'] if o['charged'] else 'free'} -> {tag}]\n{_answer_of(r)}"

    if inc_rec is not None and _answer_of(inc_rec) and inc_rec["t"] not in {r["t"] for r in recent}:
        parts += [_full(inc_rec, "INCUMBENT'S RESPONSE"), ""]
    for r in recent:
        parts += [_full(r, "RECENT RESPONSE"), ""]

    cur = ep.nodes[ep.current]
    parts.append(_node_block(ep, cur, f"CURRENT DESIGN #{cur.id}"))
    parts.append("")
    if inc is None:
        parts.append("INCUMBENT: no feasible design yet.")
    elif inc.id != cur.id:
        parts.append(_node_block(ep, inc, f"INCUMBENT #{inc.id} (best feasible so far)"))
    else:
        parts.append(f"INCUMBENT: #{inc.id} (the current design)")
    parts += ["", f"BUDGET: {ep.calls} of {ep.B} calls used, {ep.remaining} remaining.",
              "Reply with your rationale, then ACTION: and PARENT: #id."]
    return "\n".join(parts)


def build_messages(ep) -> List[dict]:
    return [{"role": "system", "content": system_text(ep)},
            {"role": "user", "content": static_user_text(ep) + "\n\n" + dynamic_user_text(ep)}]


def context_record(messages: List[dict]) -> dict:
    h = hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return {"hash": h, "messages": messages}
