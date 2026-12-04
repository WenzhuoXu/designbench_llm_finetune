"""Episode state: design tree, call ledger, and the one code path every actor
(LLM, gates, references) goes through (spec_v1 §4).

Call accounting
  charged (1 call):  solve, divergence (solve returned a failure), archive
                     answer (exact match, provenance logged), refused (bad
                     parent / verb / arguments / apply refusal, bundles whole),
                     unfinished (thinking not closed or over budget, cut at the
                     token limit, endpoint error), malformed (no ACTION /
                     PARENT / rationale).
  free:              revisit (the edit reproduces a design already in the tree,
                     supplied or evaluated: its stored reading is returned),
                     stop (programmatic only, e.g. a gate at a local optimum;
                     LLM replies have no STOP in format v2: 'ACTION: STOP' is
                     malformed). Episodes end at B or max_decisions, and the
                     score carries the incumbent forward to B.
  Choosing any existing design as PARENT is always free.

The log is a list of JSON records (header, supplied nodes, decisions, footer).
`Episode.from_log` rebuilds the state after any decision prefix, which is what
replay verification and RL branching (siblings from one visible prefix) use.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from .env import (Action, Bundle, DesignEnv, Edit, Result, action_from_json, action_to_json,
                  canonical_json)
from .accept import choose_draw
from .parse import canonical_answer, classify_reply, parse_action, parse_answer

HARNESS_VERSION = "dopt-harness 1.0 (2026-12-02)"

CHARGED = {"solve", "divergence", "archive", "refused", "unfinished", "malformed"}
FREE = {"revisit", "stop"}


@dataclass
class Node:
    id: int
    parent: Optional[int]
    action: Any                     # action JSON, or {"vector": [...]} for references
    action_text: Optional[str]
    design: Any
    key: str
    result: Result
    reading: str                    # env.render(result)
    call: int                       # call index that produced it; 0 = supplied
    source: str                     # 'supplied' | 'solve' | 'archive'
    decision: Optional[int] = None
    rationale: Optional[str] = None
    response: Optional[str] = None  # full post-thinking answer text
    provenance: Optional[dict] = None

    def to_json(self) -> dict:
        return {"id": self.id, "parent": self.parent, "action": self.action,
                "action_text": self.action_text, "design": self.design, "key": self.key,
                "result": self.result.to_json(), "reading": self.reading, "call": self.call,
                "source": self.source, "decision": self.decision, "rationale": self.rationale,
                "response": self.response, "provenance": self.provenance}

    @staticmethod
    def from_json(d: dict) -> "Node":
        return Node(d["id"], d["parent"], d["action"], d["action_text"], d["design"], d["key"],
                    Result.from_json(d["result"]), d["reading"], d["call"], d["source"],
                    d.get("decision"), d.get("rationale"), d.get("response"), d.get("provenance"))


def rank_key(result: Result, direction: str) -> Tuple:
    """Smaller is better: feasible first (by objective), then least violation."""
    if result.feasible and result.objective is not None:
        obj = result.objective if direction == "min" else -result.objective
        return (0, obj)
    return (1, result.total_violation())


class Episode:
    def __init__(self, problem: dict, env: DesignEnv, *, method: str, actor: Optional[dict] = None,
                 context_cfg: Optional[dict] = None, archive=None, seed: int = 0,
                 max_decisions: Optional[int] = None, episode_id: Optional[str] = None,
                 branch: Optional[dict] = None, supplied: Optional[List[dict]] = None,
                 think_budget: Optional[int] = None):
        env.load(problem)
        self.problem = problem
        self.env = env
        self.method = method
        self.actor = actor or {"kind": method}
        self.archive = archive
        self.seed = seed
        self.B = int(problem["budget_B"])
        self.think_budget = int(think_budget or problem["think_budget_tokens"])   # per-run override (spec §10)
        self.direction = problem["objective"]["direction"]
        self.grammar = env.grammar()
        self.context_cfg = context_cfg or {}
        self.max_decisions = max_decisions or 3 * self.B
        self.nodes: List[Node] = []
        self.by_key: Dict[str, int] = {}
        self.calls = 0
        self.records: List[dict] = []          # decision records, in order
        self.current = 0
        self.stopped = False
        self.stop_reason: Optional[str] = None
        self.failed: Optional[str] = None      # endpoint / harness failure: not scored
        self.t0 = time.time()
        self.episode_id = episode_id or f"{problem['problem_id']}__{method}__s{seed}__{uuid.uuid4().hex[:8]}"
        self.header = {
            "type": "header", "episode_id": self.episode_id, "harness": HARNESS_VERSION,
            "problem_id": problem["problem_id"], "family": problem["family"],
            "split": problem.get("split"), "method": method, "actor": self.actor, "seed": seed,
            "budget_B": self.B, "think_budget_tokens": self.think_budget,
            "context_cfg": self.context_cfg, "max_decisions": self.max_decisions,
            "solver": env.solver_id(), "archive": archive.ident if archive is not None else None,
            "problem": problem,
            "problem_sha": hashlib.sha256(canonical_json(problem).encode()).hexdigest()[:16],
            "branch": branch, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        if supplied is None:
            self._add_supplied_from_problem()
        else:
            for d in supplied:
                self._register(Node.from_json(d))

    # ── supplied designs ────────────────────────────────────────────────
    def _add_supplied_from_problem(self):
        p = self.problem
        items = [(p["design0"], p["reading0"])] + [(e["design"], e["reading"]) for e in p.get("prior_evals", [])]
        for design, reading in items:
            res = Result.from_json(reading["result"])
            n = Node(id=len(self.nodes), parent=None, action=None, action_text=None,
                     design=design, key=self.env.key(design), result=res,
                     reading=reading.get("text") or self.env.render(res), call=0,
                     source="supplied")
            self._register(n)

    def _register(self, n: Node):
        assert n.id == len(self.nodes)
        self.nodes.append(n)
        self.by_key.setdefault(n.key, n.id)

    # ── state queries ───────────────────────────────────────────────────
    @property
    def done(self) -> bool:
        return (self.stopped or self.failed is not None or self.calls >= self.B
                or len(self.records) >= self.max_decisions)

    def fail(self, reason: str):
        """End the episode without charging anything: the endpoint or the
        harness failed, not the actor. The log is kept and marked failed."""
        self.failed = reason

    @property
    def remaining(self) -> int:
        return self.B - self.calls

    def incumbent(self) -> Optional[Node]:
        """Best feasible design held (supplied or evaluated), else None."""
        best = None
        for n in self.nodes:
            if n.result.feasible and n.result.objective is not None:
                if best is None or rank_key(n.result, self.direction) < rank_key(best.result, self.direction):
                    best = n
        return best

    def leader(self) -> Node:
        """Best by feasibility-first ranking (the incumbent, or the least-violating)."""
        return min(self.nodes, key=lambda n: (rank_key(n.result, self.direction), n.id))

    def ledger(self) -> dict:
        counts: Dict[str, int] = {}
        for r in self.records:
            k = r["outcome"]["kind"]
            counts[k] = counts.get(k, 0) + 1
        return {"calls_used": self.calls, "budget_B": self.B, "decisions": len(self.records),
                "by_kind": counts}

    def better(self, a: Result, b: Result) -> bool:
        return rank_key(a, self.direction) < rank_key(b, self.direction)

    # ── the three entry points ──────────────────────────────────────────
    def step_reply(self, reply: dict, *, context: Optional[dict] = None,
                   actor: Optional[dict] = None, _oracle: Optional[dict] = None) -> dict:
        """LLM path. A student reply (llm.py) carries one `answer`; a teacher
        reply (teacher.py) carries `draws` (a first draw plus redraws at the
        same prefix, coldstart_format_v1 §3 / format v2 #7). Both parse with the
        same exact rule; history shows the canonical re-render. When no teacher
        draw parses, the last draw with content goes through the ordinary
        student path (charged malformed or refused with the student's text, no
        row); acceptance internals never reach the history (format v2 B)."""
        assert not self.done
        accepted, verdicts, executed = None, None, None
        if "draws" in reply:
            executed, accepted, verdicts = choose_draw(reply, len(self.nodes), self.think_budget, self.grammar)
            if executed is None:
                ds = reply["draws"] or [{}]
                executed = next((i for i in range(len(ds) - 1, -1, -1) if (ds[i].get("content") or "").strip()),
                                len(ds) - 1)
                accepted = False
            answer = (reply["draws"][executed].get("content") or "") if reply["draws"] else ""
        else:
            kind, why = classify_reply(reply, self.think_budget)
            if kind == "unfinished":
                return self._record(self._charge("unfinished", why), actor=actor, context=context,
                                    reply=reply, parsed=None, shown="")
            answer = reply.get("answer") or ""
        parsed = parse_answer(answer)
        if parsed["error"]:
            out = self._charge("malformed", parsed["error"])
            shown = answer.strip()
        else:
            out = self._act(parsed["parent"], parsed["action_text"], parsed["rationale"],
                            response=None, oracle=_oracle)
            shown = canonical_answer(parsed["rationale"], out.get("action_text") or parsed["action_text"],
                                     parsed["parent"])
            if out.get("node") is not None and out["kind"] != "revisit":
                self.nodes[out["node"]].response = shown
        return self._record(out, actor=actor, context=context, reply=reply, parsed=parsed, shown=shown,
                            accepted=accepted, verdicts=verdicts, executed=executed)

    def step_action(self, parent: int, action, *, rationale: Optional[str] = None,
                    actor: Optional[dict] = None, _oracle: Optional[dict] = None) -> dict:
        """Programmatic path for the gates: action is an Edit/Bundle or text."""
        assert not self.done
        out = self._act(parent, action, rationale, response=None, oracle=_oracle)
        return self._record(out, actor=actor)

    def step_design(self, design: Any, *, parent: Optional[int] = None, label: str = "vector",
                    vector: Optional[List[float]] = None, actor: Optional[dict] = None,
                    _oracle: Optional[dict] = None) -> dict:
        """Full-vector references: submit a whole design (no native verb)."""
        assert not self.done
        act = {"vector": list(vector) if vector is not None else None, "label": label}
        out = self._evaluate(design, parent, act, f"{label.upper()}[full vector]", None, None, _oracle)
        return self._record(out, actor=actor)

    def stop(self, reason: str, actor: Optional[dict] = None) -> dict:
        assert not self.done
        return self._record(self._stop(reason), actor=actor)

    # ── internals ───────────────────────────────────────────────────────
    def _charge(self, kind: str, why: Optional[str], **extra) -> dict:
        self.calls += 1
        o = {"kind": kind, "charged": 1, "call": self.calls, "reason": why, "node": None}
        o.update(extra)
        return o

    def _stop(self, why: str) -> dict:
        self.stopped = True
        self.stop_reason = why
        return {"kind": "stop", "charged": 0, "call": self.calls, "reason": why, "node": None}

    def _act(self, parent, action, rationale, response, oracle) -> dict:
        if not isinstance(parent, int) or parent < 0 or parent >= len(self.nodes):
            return self._charge("refused", f"parent #{parent} does not exist",
                                parent=parent, action_text=_text(action))
        if isinstance(action, str):
            act, err = parse_action(action, self.grammar)
            if err:
                return self._charge("refused", err, parent=parent, action_text=action)
        else:
            act = action
        design, why = self.env.apply(self.nodes[parent].design, act)
        if design is None:
            return self._charge("refused", why, parent=parent, action_text=act.text(),
                                action=action_to_json(act))
        return self._evaluate(design, parent, action_to_json(act), act.text(), rationale,
                              response, oracle)

    def _evaluate(self, design, parent, act_json, act_text, rationale, response, oracle) -> dict:
        key = self.env.key(design)
        if key in self.by_key:
            nid = self.by_key[key]
            self.current = nid
            return {"kind": "revisit", "charged": 0, "call": self.calls, "node": nid,
                    "reason": f"design identical to #{nid}; its reading is returned",
                    "parent": parent, "action": act_json, "action_text": act_text}
        provenance, t_solve = None, time.time()
        if oracle is not None and oracle.get("node") is not None and oracle.get("kind") in ("solve", "divergence", "archive"):
            res = Result.from_json(oracle["node"]["result"])
            src = "archive" if oracle["kind"] == "archive" else "solve"
            provenance = oracle["node"].get("provenance")
        else:
            hit = self.archive.lookup(self.problem, self.env, design, key) if self.archive else None
            if hit is not None:
                res, provenance = hit
                src = "archive"
            else:
                res = self.env.solve(design)
                src = "solve"
        self.calls += 1
        kind = "archive" if src == "archive" else ("divergence" if res.failure else "solve")
        node = Node(id=len(self.nodes), parent=parent, action=act_json, action_text=act_text,
                    design=design, key=key, result=res, reading=self.env.render(res),
                    call=self.calls, source=src, decision=len(self.records),
                    rationale=rationale, response=response, provenance=provenance)
        self._register(node)
        self.current = node.id
        return {"kind": kind, "charged": 1, "call": self.calls, "node": node.id, "reason": res.failure,
                "parent": parent, "action": act_json, "action_text": act_text,
                "solve_wall_s": round(time.time() - t_solve, 4)}

    def _record(self, out: dict, *, actor=None, context=None, reply=None, parsed=None, shown=None,
                accepted=None, verdicts=None, executed=None) -> dict:
        # Row eligibility (coldstart_format_v1 §4): an accepted teacher draw that was
        # applied and produced a design new to the episode (not refused, not a no-op,
        # not a duplicate of an evaluated or supplied design).
        eligible = bool(accepted) and out["kind"] in ("solve", "divergence", "archive")
        rec = {"type": "decision", "t": len(self.records), "actor": actor or self.actor,
               "context": context, "reply": reply, "parsed": parsed, "shown": shown,
               "accepted": accepted, "executed_draw": executed,
               "verdicts": [{k: v[k] for k in ("parses", "accepted", "failures")} for v in verdicts]
               if verdicts else None,
               "eligible": eligible, "outcome": out,
               "node": self.nodes[out["node"]].to_json() if out.get("node") is not None
               and out["kind"] != "revisit" else None,
               "incumbent": (self.incumbent().id if self.incumbent() else None),
               "remaining": self.remaining, "wall_s": round(time.time() - self.t0, 3)}
        self.records.append(rec)
        return rec

    # ── trajectory, log ─────────────────────────────────────────────────
    def call_nodes(self) -> List[Optional[int]]:
        """For call j = 1..calls: the node id it created, or None (refused,
        unfinished, malformed)."""
        out: List[Optional[int]] = []
        for r in self.records:
            o = r["outcome"]
            if o["charged"]:
                out.append(o["node"] if o["kind"] in ("solve", "divergence", "archive") else None)
        return out

    def footer(self, score: Optional[dict] = None) -> dict:
        inc = self.incumbent()
        return {"type": "footer", "episode_id": self.episode_id, "ledger": self.ledger(),
                "stopped": self.stopped, "stop_reason": self.stop_reason, "failed": self.failed,
                "incumbent": inc.id if inc else None,
                "incumbent_objective": inc.result.objective if inc else None,
                "score": score, "wall_s": round(time.time() - self.t0, 3),
                "solver_s": round(sum(n.result.solver_seconds for n in self.nodes
                                      if n.source == "solve"), 4)}

    def log_records(self, score: Optional[dict] = None) -> List[dict]:
        sup = [{"type": "supplied", "node": n.to_json()} for n in self.nodes if n.source == "supplied"]
        return [self.header] + sup + self.records + [self.footer(score)]

    def write(self, path: str, score: Optional[dict] = None, mode: str = "w"):
        with open(path, mode, encoding="utf-8", newline="\n") as f:
            for r in self.log_records(score):
                f.write(json.dumps(r, default=_jd) + "\n")

    # ── rebuilding from a log (replay, branching) ───────────────────────
    @classmethod
    def from_log(cls, records: List[dict], env: DesignEnv, *, upto: Optional[int] = None,
                 resolve: bool = False, archive=None, method: Optional[str] = None,
                 branch: bool = False, actor: Optional[dict] = None) -> Tuple["Episode", List[dict]]:
        """Re-feed the first `upto` decisions of a log into a fresh Episode.

        resolve=False takes solver results from the log (fast prefix restore
        for RL branching); resolve=True re-solves every call (replay
        verification). branch=True gives the episode a fresh id, records
        {from_episode, at_decision} and credits the header to `actor` (the
        continuing actor); the prefix decisions keep their own actor fields.
        Returns (episode, list of mismatches).
        """
        h = records[0]
        assert h["type"] == "header"
        sup = [r["node"] for r in records if r["type"] == "supplied"]
        decs = [r for r in records if r["type"] == "decision"]
        if upto is not None:
            decs = decs[:upto]
        br = {"from_episode": h["episode_id"], "at_decision": len(decs)} if branch else h.get("branch")
        ep = cls(h["problem"], env, method=method or h["method"], actor=(actor if branch and actor else h["actor"]),
                 context_cfg=h.get("context_cfg"), archive=archive, seed=h["seed"],
                 max_decisions=h.get("max_decisions"), think_budget=h.get("think_budget_tokens"),
                 episode_id=None if branch else h["episode_id"], branch=br)
        mism: List[dict] = []
        for i, (a, b) in enumerate(zip(ep.nodes, sup)):
            if a.key != b["key"]:
                mism.append({"t": None, "what": f"supplied #{i} key {a.key} != logged {b['key']}"})
        for r in decs:
            oracle = None if resolve else {"kind": r["outcome"]["kind"], "node": r["node"]}
            o = r["outcome"]
            if r.get("reply") is not None:
                new = ep.step_reply(r["reply"], context=r.get("context"), actor=r.get("actor"), _oracle=oracle)
            elif o["kind"] == "stop":
                new = ep.stop(o.get("reason") or "stop", actor=r.get("actor"))
            elif isinstance(o.get("action"), dict) and "vector" in o["action"]:
                new = ep.step_design(r["node"]["design"] if r["node"] else _design_of(ep, o["node"]),
                                     parent=o.get("parent"), label=o["action"].get("label", "vector"),
                                     vector=o["action"].get("vector"), actor=r.get("actor"), _oracle=oracle)
            else:
                act = action_from_json(o["action"]) if o.get("action") is not None else (o.get("action_text") or "")
                new = ep.step_action(o.get("parent", -1), act, rationale=(r["node"] or {}).get("rationale"),
                                     actor=r.get("actor"), _oracle=oracle)
            mism.extend(_compare(r, new))
        return ep, mism


def _design_of(ep: Episode, nid):
    return ep.nodes[nid].design


def _text(a) -> Optional[str]:
    if a is None:
        return None
    return a if isinstance(a, str) else a.text()


def _compare(old: dict, new: dict, tol: float = 1e-9) -> List[dict]:
    out = []
    oo, no = old["outcome"], new["outcome"]
    for k in ("kind", "charged", "call", "node", "parent", "reason"):
        if oo.get(k) != no.get(k):
            out.append({"t": old["t"], "what": f"outcome.{k}: logged {oo.get(k)!r} != replay {no.get(k)!r}"})
    if (old.get("context") or {}).get("hash") and (new.get("context") or {}).get("hash"):
        pass   # context hashes are compared by replay.py, which rebuilds them
    on, nn = old.get("node"), new.get("node")
    if (on is None) != (nn is None):
        out.append({"t": old["t"], "what": "node presence differs"})
    elif on is not None:
        if on["key"] != nn["key"]:
            out.append({"t": old["t"], "what": f"design key {on['key']} != {nn['key']}"
                        + _design_gap(on.get("design"), nn.get("design"))})
        out.extend({"t": old["t"], "what": w} for w in _diff_result(on["result"], nn["result"], tol))
    return out


def _design_gap(a, b) -> str:
    """' (logged vs replay: largest |difference| D at PATH, n numbers differ)' for two design records."""
    diffs = []

    def walk(x, y, p):
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y)):
                if k in x and k in y:
                    walk(x[k], y[k], f"{p}.{k}" if p else str(k))
                else:
                    diffs.append((math.inf, f"{p}.{k}"))
        elif isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
            if len(x) != len(y):
                diffs.append((math.inf, f"{p} length"))
            for i, (u, v) in enumerate(zip(x, y)):
                walk(u, v, f"{p}[{i}]")
        elif isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
            if x != y:
                diffs.append((abs(x - y), p))
        elif x != y:
            diffs.append((math.inf, p))

    try:
        walk(a, b, "")
    except Exception:
        return ""
    if not diffs:
        return " (designs equal; key function differs)"
    d, p = max(diffs)
    return f" (logged vs replay: largest |difference| {d:.3g} at {p}; {len(diffs)} numbers differ)"


def _diff_result(a: dict, b: dict, tol: float) -> List[str]:
    w = []
    if a["feasible"] != b["feasible"]:
        w.append(f"feasible {a['feasible']} != {b['feasible']}")
    if a.get("failure") != b.get("failure"):
        w.append(f"failure {a.get('failure')!r} != {b.get('failure')!r}")
    if not _close(a["objective"], b["objective"], tol):
        w.append(f"objective {a['objective']} != {b['objective']}")
    ca = {c["name"]: c for c in a["constraints"]}
    cb = {c["name"]: c for c in b["constraints"]}
    if set(ca) != set(cb):
        w.append(f"constraint names differ {sorted(ca)} vs {sorted(cb)}")
    for k in set(ca) & set(cb):
        if not _close(ca[k]["value"], cb[k]["value"], tol):
            w.append(f"constraint {k} value {ca[k]['value']} != {cb[k]['value']}")
    return w


def _close(x, y, tol) -> bool:
    if x is None or y is None:
        return x is y
    if not (math.isfinite(x) and math.isfinite(y)):
        return (math.isnan(x) and math.isnan(y)) or x == y
    return abs(x - y) <= tol * max(1.0, abs(x), abs(y))


def _jd(o):
    from .env import _json_default
    return _json_default(o)
