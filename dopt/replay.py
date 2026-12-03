"""Replay verifier (spec_v1 §4: every episode is replay-verified).

For one episode log it checks:
  - the header's problem against the problems file (sha of the canonical
    record), when one is given;
  - every supplied design (#0, shared prior evaluations) re-solved live gives
    its logged reading;
  - the archive named in the header (path + sha256) is the one replayed
    against, so archive answers replay as archive answers;
  - decision by decision, against a fresh Episode fed the logged inputs (raw
    replies for the LLM, structured actions for the gates, whole designs for
    the vector references): the prompt rebuilt by the context builder from the
    state before the decision hashes to the logged context hash; the reply
    classification, parsed action, parent, refusal text, design key, call
    index and charge are identical; every solve re-run live gives the logged
    objective, constraint values, feasibility and failure (relative
    tolerance 1e-9; non-finite values must match exactly);
  - the ledger and the recomputed score equal the footer's.
A failed episode (endpoint / harness failure) is replayed up to its last
decision and reported with its failure; it carries no score.
"""

from __future__ import annotations

import hashlib
import json
from typing import Callable, Dict, List, Optional

from .archive import Archive
from .context import build_messages, context_record
from .env import action_from_json, canonical_json
from .episode import Episode, _compare, _diff_result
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


def problem_sha(problem: dict) -> str:
    return hashlib.sha256(canonical_json(problem).encode()).hexdigest()[:16]


def _archive_for(h: dict, errors: List[dict]) -> Optional[Archive]:
    ident = h.get("archive")
    if not ident:
        return None
    try:
        a = Archive.load(ident["path"])
    except OSError as e:
        errors.append({"t": None, "what": f"archive {ident['path']} unavailable: {e}"})
        return None
    if a.ident["sha256"] != ident["sha256"]:
        errors.append({"t": None, "what": f"archive {ident['path']} changed since the run (sha256 differs)"})
    return a


def verify(records: List[dict], env_factory: Callable, problems: Optional[Dict[str, dict]] = None,
           resolve: bool = True) -> dict:
    h = records[0]
    errors: List[dict] = []
    if problems is not None:
        p = problems.get(h["problem_id"])
        if isinstance(p, list):      # one id in several problem files (e.g. v2 and v4): the one this episode ran
            p = next((x for x in p if problem_sha(x) == h["problem_sha"]), p[0] if p else None)
        if p is None:
            errors.append({"t": None, "what": f"problem {h['problem_id']} not in the problems file"})
        elif problem_sha(p) != h["problem_sha"] or problem_sha(h["problem"]) != h["problem_sha"]:
            errors.append({"t": None, "what": "header problem differs from the problems file"})
    archive = _archive_for(h, errors)
    env = env_factory(h["family"])
    ep, mism = Episode.from_log(records, env, upto=0, resolve=resolve, archive=archive)
    errors.extend(mism)
    if resolve:
        for r in records:
            if r["type"] == "supplied":
                n = r["node"]
                res = env.solve(n["design"]).to_json()
                errors.extend({"t": None, "what": f"supplied #{n['id']}: {w}"}
                              for w in _diff_result(n["result"], res, 1e-9))
    for r in (x for x in records if x["type"] == "decision"):
        o = r["outcome"]
        oracle = None if resolve else {"kind": o["kind"], "node": r["node"]}
        if r.get("reply") is not None:
            if r.get("context") and r["context"].get("hash"):
                rebuilt = build_messages(ep, r["context"].get("k_used"))
                if context_record(rebuilt)["hash"] != r["context"]["hash"]:
                    errors.append({"t": r["t"], "what": "stored request differs from the prompt rebuilt from the state"})
            new = ep.step_reply(r["reply"], context=r.get("context"), actor=r.get("actor"), _oracle=oracle)
        elif o["kind"] == "stop":
            new = ep.stop(o.get("reason") or "stop", actor=r.get("actor"))
        elif isinstance(o.get("action"), dict) and "vector" in o["action"]:
            design = r["node"]["design"] if r["node"] else ep.nodes[o["node"]].design
            new = ep.step_design(design, parent=o.get("parent"), label=o["action"].get("label", "vector"),
                                 vector=o["action"].get("vector"), actor=r.get("actor"), _oracle=oracle)
        else:
            act = action_from_json(o["action"]) if o.get("action") is not None else (o.get("action_text") or "")
            new = ep.step_action(o.get("parent", -1), act, rationale=(r["node"] or {}).get("rationale"),
                                 actor=r.get("actor"), _oracle=oracle)
        errors.extend(_compare(r, new))
    foot = records[-1] if records[-1]["type"] == "footer" else None
    failed = foot.get("failed") if foot else None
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
        elif not failed:
            errors.append({"t": None, "what": "finished episode without a score"})
    return {"episode_id": h["episode_id"], "ok": not errors, "failed": failed,
            "n_decisions": len(ep.records), "calls_used": ep.calls, "errors": errors[:50],
            "n_errors": len(errors)}


def verify_file(path: str, env_factory: Callable, problems: Optional[Dict[str, dict]] = None) -> List[dict]:
    return [verify(recs, env_factory, problems) for recs in read_log(path)]
