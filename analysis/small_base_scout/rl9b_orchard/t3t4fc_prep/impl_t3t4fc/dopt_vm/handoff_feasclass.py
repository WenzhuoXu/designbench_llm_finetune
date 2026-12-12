"""Feasible-class hand-off (H-FeasClass) of the joint T3 + T4 discrete-configuration stage (coordinator build order 12-12,
item 1; analysis/b27_eval_20261207/gemini_t3t4_discrete_stage_r2_20261212.md section B.2 as amended by
attack_t3t4_discrete_stage_r2_20261212.md amendments 2 and 4).

ONE function for training and for the held-out scorer: `replay(records, class_key)`. Deterministic replay of the decision
records of one log, zero solver calls; needs nothing but the log (no harness import, no env).

Rule
  * Tree = the supplied nodes plus every node a solve / archive / divergence decision carries.
  * Eligible node = a raw-feasible node (result.failure None, result.feasible True, result.objective not None) that is
    either supplied (design0, prior evaluations: held from call 0 exactly as the harness holds it, the shipped result rule
    "best feasible design in the tree"; coordinator ruling 12-12, v1.1) or produced by a charged solve or archive decision of
    the model. Only raw-feasible designs ever become the hand-off: the finisher never receives an infeasible design and
    never repairs one.
  * Class key c(d) = class_key(design), supplied per family. T3: `key_t3` (installed set + material of each installed
    member, exact). T4: an argument (decided by the T4 finisher readout; `key_t4_discrete` / `key_t4_discrete_layout` below
    are the two readings of the draft's B.1, offered for the class-entry index, not adopted here).
  * Active class c* and hand-off node h. At call 0, c* = class of the raw-best eligible supplied node (None when no supplied
    node is raw-feasible). Before the session start c* follows every eligible evaluation (the class of the last one); at
    the session start (decision `start`, = header.branch.at_decision for a branched session log, 0 for an episode) h = the
    raw-best eligible node of class c* in the tree at that moment (amendment 4, "at a session start it is the best design
    in that class"); h = None when c* is None (no raw-feasible design held: a repair start).
  * Decision t >= start that evaluates an eligible node n:
        c(n) != c*  ->  the class becomes active: c* = c(n), h = raw-best eligible node of class c(n) in the tree now
                        (rank_key = (objective sign-adjusted), then node id). On a first entry this is n itself; on a return it
                        is the best design of that class the tree holds (amendment 4).
        c(n) == c*  ->  nothing changes (h is fixed until the active class changes: sizing inside the class moves nothing).
    Every other decision (infeasible solve / archive, divergence, refused, malformed, unfinished, revisit, stop) leaves
    (c*, h) unchanged.
  * Paid decision of a class activation (amendment 2): the reply that changed the discrete coordinates of the lineage of
    the activated class. Walk the parent chain of n while the class stays c(n); the topmost node m of that run is the node
    whose creation changed the discrete coordinates (its parent has another class, or it has no parent).
        route "edit"        m == n: a feasible discrete edit (n's parent has another class);
        route "repair"      m != n, m was created by a decision of this session and m is not eligible (an infeasible or
                            failed discrete edit), n repairs it by later replies: the paid decision is m's decision;
        route "switch"      otherwise (m was created before the session start, or is a supplied node, or m is itself an
                            eligible node, i.e. the class was already held feasible): the activation came from choosing a
                            parent in that class; the paid decision is the activating decision itself.
    `new` = the class had no eligible node before (first entry); otherwise a return.

Output of replay(records, class_key):
  {"version", "problem_id", "family", "direction", "B", "start", "calls_start",
   "c0", "h0"                          class and hand-off at the session start,
   "h"  [len D - start + 1]            h[0] = hand-off at the session start, h[q + 1] after decision start + q (node id | None),
   "c"  [len D - start + 1]            active class key, same indexing,
   "calls" [len D]                     calls used after decision t, every decision of the log (capped at budget_B),
   "activations" [{"t", "call", "node", "cls", "prev_cls", "h", "new", "route", "paid_t", "lineage_node"}]  (t >= start),
   "nodes" {id: {"design", "result", "key", "parent", "decision", "call", "eligible", "cls"}}}
`handoff_at_calls(out, B)` gives the scorer's per-call view (calls 1..B).
"""

from __future__ import annotations

import hashlib
import json
from typing import Callable, Dict, List, Optional, Sequence

__version__ = "1.1 (2026-12-12)"

INF = float("inf")


# ── class keys ────────────────────────────────────────────────────────────────────────────────────────────────────────────

def _cj(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"))


def key_t3(design: dict) -> str:
    """T3 discrete configuration: installed set and the material of every installed member (exact equality; the material
    of an uninstalled member is not part of the key). Same content as fin_t3.config_key, kept as the full string."""
    inst = [int(v) for v in design["installed"]]
    mats = [m if i else "-" for m, i in zip(design["mat"], inst)]
    return _cj([inst, mats])


def key_t4_discrete(design: dict) -> str:
    """T4, reading (b) of the draft's B.1: spreader-sheet material per region and rotation per movable component (the
    vector-space coordinates of kind cat / bool; t4_thermal/env.py vector_space). Not adopted here: the T4 finisher
    readout decides the T4 key."""
    sheets = {r: (s[0] if s else "none") for r, s in sorted((design.get("spreader") or {}).items())}
    rots = {n: int(v[2]) for n, v in sorted((design.get("components") or {}).items())}
    return _cj([sheets, rots])


def key_t4_discrete_layout(design: dict) -> str:
    """T4, reading (a) of the draft's B.1: reading (b) plus the exact layout (component and sink positions, unrounded).
    Not adopted here."""
    comps = {n: [float(v[0]), float(v[1]), int(v[2])] for n, v in sorted((design.get("components") or {}).items())}
    sinks = {s: [float(v[0]), float(v[1])] for s, v in sorted((design.get("sinks") or {}).items())}
    sheets = {r: (s[0] if s else "none") for r, s in sorted((design.get("spreader") or {}).items())}
    return _cj([sheets, comps, sinks])


CLASS_KEYS: Dict[str, Callable[[dict], str]] = {"T3": key_t3}      # T4: passed by the caller once decided


def short(k: Optional[str]) -> Optional[str]:
    return None if k is None else hashlib.sha1(k.encode()).hexdigest()[:16]


# ── replay ────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def _eligible_result(res: Optional[dict]) -> bool:
    res = res or {}
    return res.get("failure") is None and bool(res.get("feasible")) and res.get("objective") is not None


def replay(records: Sequence[dict], class_key: Callable[[dict], str], start: Optional[int] = None) -> dict:
    """H-FeasClass replay of one log (header, supplied, decisions[, footer]). `start` defaults to the header's
    branch.at_decision (0 for an episode)."""
    h0 = records[0]
    if h0.get("type") != "header":
        raise ValueError("first record is not a header")
    problem = h0.get("problem") or {}
    direction = (problem.get("objective") or {}).get("direction", "min")
    sgn = 1.0 if direction == "min" else -1.0
    B = int(h0.get("budget_B") or problem.get("budget_B") or 40)
    at = int(((h0.get("branch") or {}).get("at_decision") or 0) if start is None else start)
    nodes: Dict[int, dict] = {}
    by_cls: Dict[str, List[int]] = {}

    def add(node: dict, decision: Optional[int], eligible: bool) -> int:
        i = int(node["id"])
        if i in nodes:
            return i
        cls = class_key(node["design"])
        nodes[i] = {"design": node["design"], "result": node.get("result"), "key": node.get("key"),
                    "parent": node.get("parent"), "decision": decision, "call": node.get("call"),
                    "eligible": bool(eligible), "cls": cls}
        if eligible:
            by_cls.setdefault(cls, []).append(i)
        return i

    def rk(i: int):
        r = nodes[i]["result"]
        return (sgn * float(r["objective"]), i)

    def best_of(cls: str) -> int:
        return min(by_cls[cls], key=rk)

    for r in records:
        if r.get("type") == "supplied":
            add(r["node"], None, _eligible_result(r["node"].get("result")))
    sup = [i for i, n in nodes.items() if n["eligible"]]
    decs = [r for r in records if r.get("type") == "decision"]
    if at > len(decs):
        raise ValueError("start %d beyond the %d decisions of the log" % (at, len(decs)))

    def lineage(n: int):
        """(topmost node of n's same-class parent run, its creating decision or None)."""
        cls, m = nodes[n]["cls"], n
        while True:
            p = nodes[m]["parent"]
            if p is None or int(p) not in nodes or nodes[int(p)]["cls"] != cls:
                return m, nodes[m]["decision"]
            m = int(p)

    c_star: Optional[str] = nodes[min(sup, key=rk)]["cls"] if sup else None   # call 0: the harness incumbent's class
    h: Optional[int] = None
    H: List[Optional[int]] = []
    C: List[Optional[str]] = []
    calls_after: List[int] = []
    acts: List[dict] = []
    ncalls = 0
    calls_start = 0
    for t, r in enumerate(decs):
        if r.get("t", t) != t:
            raise ValueError("decision records are not consecutive from 0 (t=%r at position %d)" % (r.get("t"), t))
        if t == at:                                          # session start: the class's best model design so far
            calls_start = ncalls
            h = best_of(c_star) if c_star is not None else None
            H.append(h)
            C.append(c_star)
        o = r.get("outcome") or {}
        kind = o.get("kind")
        nd = r.get("node")
        ev = None
        if nd is not None and kind in ("solve", "archive", "divergence"):
            elig = bool(o.get("charged")) and kind in ("solve", "archive") and _eligible_result(nd.get("result"))
            i = add(nd, t, elig)
            if elig and nodes[i]["eligible"]:               # (a node id already in the tree keeps its first record)
                ev = i
        if o.get("charged"):
            ncalls = min(ncalls + 1, B)
        if ev is not None:
            cls = nodes[ev]["cls"]
            if t < at:
                c_star = cls                                 # prefix: only the active class is carried to the start
            elif cls != c_star:
                new = len(by_cls[cls]) == 1
                m, md = lineage(ev)
                if m == ev:
                    route, paid = "edit", t
                elif md is not None and md >= at and not nodes[m]["eligible"]:
                    route, paid = "repair", md
                else:
                    route, paid = "switch", t
                prev = c_star
                c_star, h = cls, best_of(cls)
                acts.append({"t": t, "call": ncalls, "node": ev, "cls": cls, "prev_cls": prev, "h": h, "new": new,
                             "route": route, "paid_t": paid, "lineage_node": m})
        if t >= at:
            H.append(h)
            C.append(c_star)
            calls_after.append(ncalls)
        else:
            calls_after.append(ncalls)
    if at == len(decs):                                      # a log that ends at its start
        calls_start = ncalls
        h = best_of(c_star) if c_star is not None else None
        H.append(h)
        C.append(c_star)
    return {"version": __version__, "problem_id": problem.get("problem_id"), "family": h0.get("family"),
            "direction": direction, "B": B, "start": at, "calls_start": calls_start,
            "c0": C[0], "h0": H[0], "h": H, "c": C, "calls": calls_after, "activations": acts, "nodes": nodes}


def handoff_at_calls(out: dict, B: Optional[int] = None) -> List[Optional[int]]:
    """Scorer view of a replay from decision 0: for call j = 1..B the hand-off node id after the last decision with calls
    <= j (None while the model has produced no raw-feasible design)."""
    B = int(B or out["B"])
    at = int(out["start"])
    calls = out["calls"][at:]
    res: List[Optional[int]] = []
    t, cur = 0, out["h"][0]
    for j in range(1, B + 1):
        while t < len(calls) and calls[t] <= j:
            cur = out["h"][t + 1]
            t += 1
        res.append(cur)
    return res


def load_log(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


if __name__ == "__main__":                                   # python -m dopt_vm.handoff_feasclass LOG.jsonl [...] (T3 logs)
    import os
    import sys
    for path in sys.argv[1:]:
        recs = load_log(path)
        fam = str(recs[0].get("family"))[:2]
        out = replay(recs, CLASS_KEYS[fam])
        print("# %s %s start %d calls_start %d" % (os.path.basename(path), out["problem_id"], out["start"],
                                                    out["calls_start"]))
        for a in out["activations"]:
            print(a["t"], a["call"], a["node"], short(a["cls"]), a["new"], a["route"], a["paid_t"], a["h"])
