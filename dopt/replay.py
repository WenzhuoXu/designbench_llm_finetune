"""Replay verifier (spec_v1 §4: every episode is replay-verified).

For one episode log it checks, decision by decision, against a fresh Episode
fed the logged inputs (raw replies for the LLM, structured actions for the
gates, whole designs for the vector references):
  - the prompt rebuilt by the context builder from the state before the
    decision hashes to the logged context hash (LLM decisions);
  - the reply classification, parsed action, parent, refusal text, design key,
    call index and charge are identical;
  - every solve re-run live gives the logged objective, constraint values,
    feasibility and failure (relative tolerance 1e-9); archive answers come
    from the same archive row;
  - the ledger and the recomputed score equal the footer's.
"""

from __future__ import annotations

import json
from typing import Callable, List, Optional

from .context import build_messages, context_record
from .episode import Episode
from .score import episode_score


def read_log(path: str) -> List[List[dict]]:
    """A file may hold several episodes back to back (header ... footer)."""
    eps, cur = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["type"] == "header" and cur:
                eps.append(cur)
                cur = []
            cur.append(r)
    if cur:
        eps.append(cur)
    return eps


def verify(records: List[dict], env_factory: Callable, archive=None, resolve: bool = True) -> dict:
    h = records[0]
    errors: List[dict] = []
    ep, mism = _rerun_with_context_check(records, env_factory(h["family"]), archive, resolve, errors)
    errors.extend(mism)
    foot = records[-1] if records[-1]["type"] == "footer" else None
    if foot is None:
        errors.append({"t": None, "what": "no footer (episode not finished)"})
    else:
        if foot["ledger"] != ep.ledger():
            errors.append({"t": None, "what": f"ledger {foot['ledger']} != replay {ep.ledger()}"})
        if foot.get("score") is not None:
            s = episode_score(ep.log_records())
            for k in ("S_B", "S_20", "q_B"):
                if abs(s[k] - foot["score"][k]) > 1e-12:
                    errors.append({"t": None, "what": f"score {k} {foot['score'][k]} != replay {s[k]}"})
    return {"episode_id": h["episode_id"], "ok": not errors, "n_decisions": len(ep.records),
            "calls_used": ep.calls, "errors": errors[:50], "n_errors": len(errors)}


def _rerun_with_context_check(records, env, archive, resolve, errors):
    """Episode.from_log, plus the context hash check before each LLM decision."""
    h = records[0]
    decs = [r for r in records if r["type"] == "decision"]
    ep, mism = Episode.from_log(records, env, upto=0, resolve=resolve, archive=archive)
    from .episode import _compare
    from .env import action_from_json
    for r in decs:
        o = r["outcome"]
        if r.get("reply") is not None:
            if r.get("context") and r["context"].get("hash"):
                rebuilt = context_record(build_messages(ep))
                if rebuilt["hash"] != r["context"]["hash"]:
                    errors.append({"t": r["t"], "what": "context hash differs from the rebuilt prompt"})
            new = ep.step_reply(r["reply"], context=r.get("context"), actor=r.get("actor"),
                                _oracle=None if resolve else {"kind": o["kind"], "node": r["node"]})
        elif o["kind"] == "stop":
            new = ep.stop(o.get("reason") or "stop", actor=r.get("actor"))
        elif isinstance(o.get("action"), dict) and "vector" in o["action"]:
            design = r["node"]["design"] if r["node"] else ep.nodes[o["node"]].design
            new = ep.step_design(design, parent=o.get("parent"), label=o["action"].get("label", "vector"),
                                 vector=o["action"].get("vector"), actor=r.get("actor"),
                                 _oracle=None if resolve else {"kind": o["kind"], "node": r["node"]})
        else:
            act = action_from_json(o["action"]) if o.get("action") is not None else (o.get("action_text") or "")
            new = ep.step_action(o.get("parent", -1), act, rationale=(r["node"] or {}).get("rationale"),
                                 actor=r.get("actor"),
                                 _oracle=None if resolve else {"kind": o["kind"], "node": r["node"]})
        mism.extend(_compare(r, new))
    return ep, mism


def verify_file(path: str, env_factory: Callable, archive=None) -> List[dict]:
    return [verify(recs, env_factory, archive) for recs in read_log(path)]
