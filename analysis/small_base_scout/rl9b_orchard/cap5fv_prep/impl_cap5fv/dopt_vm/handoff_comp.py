"""Composition-rule hand-off of an episode (H-Comp, stage 66 "cap5fv"; gemini_next_stage_r3_20261211.md section 2).

Standalone: needs only the dopt harness on the import path (dopt.families.load_env, dopt.env.Result,
dopt.episode.rank_key). No scoring code, no solver call.

Rule
  * The decision records are replayed from decision 0, read straight from the log (no Episode.from_log).
  * Tree = the supplied nodes plus every node a decision record carries (solve, archive, divergence).
  * Signature z*(design) = the non-continuous coordinates of env.to_vector(design) (vector_space kinds other than
    "cont"): cat -> floor, bool -> >= 0.5, int -> round. Where the space has installed<m> and mat<m> coordinates
    (T3), the material of a member that is not installed is left out of the signature.
  * Call 0: the hand-off design is leader(supplied) = min over supplied nodes of (rank_key, id); the active
    signature is its signature.
  * A decision whose outcome kind is "solve" or "archive" and whose node has result.failure None sets the active
    signature to that node's signature; the hand-off design becomes
        min over tree nodes m with z*(m) == active signature of (rank_key(m.result, direction), m.id)
    (best feasible, else least violating; ties by node id; harness rank_key).
  * Refused, malformed, unfinished, diverged and revisit decisions (and a stop) leave both unchanged.
  * One entry per charged call j = 1..calls (calls <= budget_B), plus the entry for call 0.

A session log that was branched (header.branch.at_decision = k) carries the prefix decisions 0..k-1 as well; they
are replayed like the rest, and "at_decision" is returned so that the caller can keep the entries with t >= k.

Use
    from handoff_comp import handoff_comp, load_log
    out = handoff_comp(load_log(path))            # or handoff_comp(records, env=env)
    out["points"][j] -> {"call": j, "t": decision index (None at call 0), "kind": outcome kind,
                         "node": hand-off node id, "signature": active signature (string),
                         "sig_changed": bool, "handoff_changed": bool, "leader": raw leader node id}
    out["nodes"][id] -> the node as logged (design, result, ...)
    out["at_decision"], out["B"], out["calls"], out["direction"]
"leader" is the harness leader of the whole tree at that call (best feasible, else least violating; ties by id),
i.e. the raw incumbent once a feasible design exists.

Command line:  python handoff_comp.py LOG.jsonl [LOG.jsonl ...]
prints per log one line per call: call, t, kind, hand-off node id, sha1 of its design, sha1 of the signature,
raw leader id; then a digest line over all of them.
"""
import hashlib
import json
import math
import os
import sys

__version__ = "1.0 (2026-12-11)"


def _harness():
    try:
        from dopt.families import load_env
        from dopt.env import Result
        from dopt.episode import rank_key
    except ImportError:
        sys.path.insert(0, os.environ.get("DOPT_HARNESS", "/trace/home/wxu2/dopt/repo/harness"))
        from dopt.families import load_env
        from dopt.env import Result
        from dopt.episode import rank_key
    return load_env, Result, rank_key


def load_log(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def _cj(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"))


def signature(env, design):
    """Discrete signature of a design: a canonical JSON string of [name, value] pairs."""
    sp = env.vector_space(design)
    x = env.to_vector(design)
    names, kinds = list(sp.names), list(sp.kinds)
    vals = {}
    for name, kind, v in zip(names, kinds, x):
        if kind == "cont":
            continue
        if kind == "cat":
            vals[name] = int(math.floor(v))
        elif kind == "bool":
            vals[name] = int(v >= 0.5)
        else:
            vals[name] = int(round(v))
    for name in list(vals):                       # T3: material only of installed members
        if name.startswith("mat") and name[3:].isdigit():
            inst = "installed" + name[3:]
            if inst in vals and vals[inst] == 0:
                del vals[name]
    return _cj([[n, vals[n]] for n in names if n in vals])


def handoff_comp(records, env=None):
    load_env, Result, rank_key = _harness()
    h = records[0]
    if h.get("type") != "header":
        raise ValueError("first record is not a header")
    problem = h["problem"]
    if env is None:
        env = load_env(problem)
    direction = problem["objective"]["direction"]
    B = int(h["budget_B"])
    at = int((h.get("branch") or {}).get("at_decision") or 0)

    nodes, sig, rk = {}, {}, {}

    def add(node):
        i = int(node["id"])
        nodes[i] = node
        sig[i] = signature(env, node["design"])
        rk[i] = (rank_key(Result.from_json(node["result"]), direction), i)
        return i

    def best(ids):
        return min(ids, key=lambda i: rk[i])

    sup = [add(r["node"]) for r in records if r.get("type") == "supplied"]
    if not sup:
        raise ValueError("no supplied node in the log")
    cur = best(sup)
    z = sig[cur]
    points = [{"call": 0, "t": None, "kind": "supplied", "node": cur, "signature": z, "sig_changed": False,
               "handoff_changed": False, "leader": best(nodes)}]
    calls = 0
    decs = [r for r in records if r.get("type") == "decision"]
    for k, r in enumerate(decs):
        if r.get("t", k) != k:
            raise ValueError("decision records are not consecutive from 0 (found t=%r at position %d); the "
                             "composition rule needs the whole prefix" % (r.get("t"), k))
        o = r["outcome"]
        node = r.get("node")
        kind = o["kind"]
        if node is not None and kind in ("solve", "archive", "divergence") and int(node["id"]) not in nodes:
            add(node)
        if not o.get("charged"):
            continue
        calls += 1
        if calls > B:
            calls = B
            break
        z0, cur0 = z, cur
        if kind in ("solve", "archive") and node is not None and (node.get("result") or {}).get("failure") is None:
            z = sig[int(node["id"])]
            cur = best([i for i in nodes if sig[i] == z])
        points.append({"call": calls, "t": k, "kind": kind, "node": cur, "signature": z, "sig_changed": z != z0,
                       "handoff_changed": cur != cur0, "leader": best(nodes)})
    return {"version": __version__, "problem_id": problem.get("problem_id"), "direction": direction, "B": B,
            "calls": calls, "at_decision": at, "points": points, "nodes": nodes}


def _sha(s):
    return hashlib.sha1(s.encode()).hexdigest()[:16]


if __name__ == "__main__":
    for path in sys.argv[1:]:
        out = handoff_comp(load_log(path))
        lines = []
        for p in out["points"]:
            lines.append("%d %s %s %d %s %s %d" % (p["call"], p["t"], p["kind"], p["node"],
                                                 _sha(_cj(out["nodes"][p["node"]]["design"])), _sha(p["signature"]),
                                                 p["leader"]))
        print("# %s %s calls %d at_decision %d" % (os.path.basename(path), out["problem_id"], out["calls"],
                                                    out["at_decision"]))
        print("\n".join(lines))
        print("# digest %s" % _sha("\n".join(lines)))
