"""Hand-off design and per-reply payment of stage 66 cap5fv (coordinator 12-11 phase 2; PLAN_cap5fv_20261211.md method 1, 3, 4;
gemini_next_stage_r3_20261211.md section 2 "H-Comp" and section 5 items 2, 4, 5; attack A2, A5, A6, A7, A11).

ONE source for the hand-off rule: `handoff_track` is what the trainer's plan (plan_group, bundle python in the prover server)
and the stage-67 scorer both call. No dopt import at module level (the verl python imports this module for pay_group); harness
objects (the env) are passed in.

Hand-off design h (H-Comp): replay the episode's decision records from decision 0 (no Episode.from_log, no solver call).
  start state     the tree = the supplied designs; the active composition z* = signature of leader(supplied); h = leader(supplied)
  each decision   when the decision is charged and evaluated without divergence (outcome kind "solve" or "archive", node result
                  failure None): z* = signature of that node, h = the best node of the tree with signature z* by the harness
                  rank key (feasible first by raw objective, else least total violation; ties by node id). Every other
                  decision (refused, malformed, unfinished, divergence, revisit, stop) leaves z* and h unchanged.
  signature       the non-continuous coordinates (vector_space kind != "cont") of env.to_vector(design): T4 sheet per region
                  and rotation per component (A2: T4 and T1 as R2:71).
  candidates      nodes whose result has no failure (a diverged node has no reading and its total violation is not defined
                  by its constraints, so it is never handed to the finisher).
At call j of a 40-call episode the hand-off design is h after the last decision with calls <= j (handoff_at_calls).

Payment (pay_group, verl python), U(d) = ln(200.01 / (max(0, f_fin) + 0.01)) when the finisher returns a feasible design of
cost f_fin, U = -0.5 when it returns none (U_FAIL; strictly below any feasible board):
  T4|improve  row t of a session: w(c_abs,t) [U(h_t) - U(h_t-1) + raw_w r_raw,t 1[the reply's node has z*(h_t-1)]] / S_fit;
              h_-1 = the hand-off design of the session's start state (shared by the siblings). A session is valued only when
              every hand-off design of its plan has a complete finish (else None: unvalued, A6 / A11).
  T4|repair   stage 4's w r_raw / S_fit on every row, plus on the session's last row beta w(c_abs) B_rep / S_fit with
              B_rep,s = ln((f_max + .01) / (f_fin,s + .01)), f_max over the group's feasible-ending siblings whose first
              feasible call is not earlier than s's own (s included, A7), f_fin of a session = finish of its feasible end
              (the incumbent at the session end); B_rep = 0 for every sibling when fewer than two siblings end feasible or a
              feasible end's finish is missing (R2 3.5; the repair rows stay valid).
w(c) = 0.3 + 0.7 (41 - c) / 40 (0 when c_abs is None).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

PHASE = 2
VERSION = "cap5fv-handoff-1 (H-Comp, r3 section 2)"
U_NUM, U_EPS, U_FAIL = 200.01, 0.01, -0.5


# ── harness-level helpers (JSON records only) ────────────────────────────────────────────────────────────────────────────

def _rank_key(res: dict, direction: str):
    """dopt/episode.py rank_key on a result's JSON: feasible first by objective, else least total violation."""
    if res.get("feasible") and res.get("objective") is not None:
        o = float(res["objective"])
        return (0, o if direction == "min" else -o)
    return (1, float(sum(max(0.0, -float(c.get("margin", 0.0))) for c in (res.get("constraints") or []))))


def signature(env, design: dict) -> tuple:
    """Discrete signature z*: the non-continuous coordinates of env.to_vector(design)."""
    kinds = env.vector_space(design).kinds
    x = env.to_vector(design)
    return tuple(round(float(x[i]), 9) for i, k in enumerate(kinds) if k != "cont")


def w_call(c_abs) -> float:
    return 0.0 if c_abs is None else 0.3 + 0.7 * (41 - int(c_abs)) / 40.0


def handoff_track(records: Sequence[dict], env) -> dict:
    """The hand-off design after every decision of one episode log (header, supplied, decisions, footer); env loaded with
    the log's problem (only to_vector / vector_space are used). Returns
      start    header.branch.at_decision (0 for an episode that is not a branch): the first decision of the session
      h        [node id] of length D + 1: h[0] before decision 0, h[t + 1] after decision t
      kept     [bool] per decision: the reply produced or revisited a node whose signature equals z*(h[t])
      evaluated [bool] per decision: the decision set z* (charged, solve / archive, no failure)
      calls    [int] per decision: calls used after it (= the training rows' c_abs)
      kinds    [str] per decision: outcome kind
      nodes    {id: {"key", "design", "result", "call", "decision"}} for every node h names
      feasible_end, incumbent_end, first_feasible_call (call count of the first decision that created a feasible node)
      direction, problem_id, family, version"""
    h0 = records[0]
    assert h0.get("type") == "header", "first record is not a header"
    direction = h0["problem"]["objective"]["direction"]
    start = int(((h0.get("branch") or {}).get("at_decision")) or 0)
    tree: Dict[int, dict] = {}
    sig: Dict[int, tuple] = {}
    for r in records:
        if r.get("type") == "supplied":
            n = r["node"]
            tree[int(n["id"])] = n
    decs = [r for r in records if r.get("type") == "decision"]

    def z(nid: int) -> tuple:
        if nid not in sig:
            sig[nid] = signature(env, tree[nid]["design"])
        return sig[nid]

    def ok(n: dict) -> bool:
        return (n.get("result") or {}).get("failure") is None

    def best(zs: tuple) -> int:
        cand = [i for i, n in tree.items() if ok(n) and z(i) == zs]
        return min(cand, key=lambda i: (_rank_key(tree[i]["result"], direction), i))

    sup_ok = [i for i, n in tree.items() if ok(n)]
    lead = min(sup_ok, key=lambda i: (_rank_key(tree[i]["result"], direction), i))
    zc, hc = z(lead), lead
    H, kept, evaluated, calls, kinds = [hc], [], [], [], []
    ncalls, first_feas = 0, None
    for r in decs:
        o = r.get("outcome") or {}
        kind = str(o.get("kind"))
        nd = r.get("node")
        if nd is not None and kind != "revisit":
            tree[int(nd["id"])] = nd
        ncalls += int(o.get("charged") or 0)
        ev = kind in ("solve", "archive") and nd is not None and ok(nd)
        rid = o.get("node")
        kept.append(bool(rid is not None and int(rid) in tree and ok(tree[int(rid)]) and z(int(rid)) == zc))
        if ev:
            zc = z(int(nd["id"]))
            hc = best(zc)
            if first_feas is None and (nd.get("result") or {}).get("feasible"):
                first_feas = ncalls
        evaluated.append(bool(ev))
        calls.append(ncalls)
        kinds.append(kind)
        H.append(hc)
    feas = [i for i, n in tree.items() if ok(n) and (n.get("result") or {}).get("feasible")
            and (n.get("result") or {}).get("objective") is not None]
    inc = min(feas, key=lambda i: (_rank_key(tree[i]["result"], direction), i)) if feas else None
    named = set(H) | ({inc} if inc is not None else set())
    return {"start": start, "h": H, "kept": kept, "evaluated": evaluated, "calls": calls, "kinds": kinds,
            "nodes": {i: {"key": tree[i]["key"], "design": tree[i]["design"], "result": tree[i]["result"],
                          "call": tree[i].get("call"), "decision": tree[i].get("decision")} for i in named},
            "feasible_end": inc is not None, "incumbent_end": inc, "first_feasible_call": first_feas,
            "direction": direction, "problem_id": h0.get("problem_id"), "family": h0.get("family"), "version": VERSION}


def handoff_at_calls(track: dict, B: int) -> List[Optional[int]]:
    """Scorer view: for call j = 1..B the node id of h after the last decision with calls <= j (None before any)."""
    out: List[Optional[int]] = []
    t, cur = 0, track["h"][0]
    D = len(track["calls"])
    for j in range(1, B + 1):
        while t < D and track["calls"][t] <= j:
            cur = track["h"][t + 1]
            t += 1
        out.append(cur)
    return out


# ── trainer plan (bundle python, prover server) ──────────────────────────────────────────────────────────────────────────

def plan_group(sessions: Dict[str, List[dict]], env, family: str) -> Dict[str, dict]:
    """sessions {log base: records} of one start (siblings). Plan per session: the hand-off designs to finish, start design
    first. improve: h of the session's start state (role start) and every later h (role step). repair: the feasible end's
    incumbent (role step), nothing when the session did not end feasible."""
    out: Dict[str, dict] = {}
    for b, recs in sessions.items():
        tr = handoff_track(recs, env)
        a, H = tr["start"], tr["h"]
        hdr = recs[0]
        ph0 = (hdr.get("actor") or {}).get("phase0")
        if ph0 is None:
            ph0 = "improve" if _feasible_before(recs, a) else "repair"
        D = len(tr["calls"])
        key = lambda i: tr["nodes"][i]["key"]
        designs, seen = [], set()

        def add(i, role):
            k = key(i)
            if k not in seen:
                seen.add(k)
                designs.append({"key": k, "design": tr["nodes"][i]["design"], "role": role})

        pl = {"cell": f"{family}|{ph0}", "phase0": ph0, "start": a, "n_dec": D - a, "calls": tr["calls"][a:],
              "kinds": tr["kinds"][a:], "version": VERSION}
        if ph0 == "improve":
            add(H[a], "start")
            for t in range(a, D):
                add(H[t + 1], "step")
            pl.update({"h0": key(H[a]), "h": [key(H[t + 1]) for t in range(a, D)], "kept": tr["kept"][a:]})
        else:
            fe = bool(tr["feasible_end"])
            if fe:
                add(tr["incumbent_end"], "step")
            pl.update({"feasible_end": fe, "end_key": key(tr["incumbent_end"]) if fe else None,
                       "first_feasible_call": tr["first_feasible_call"]})
        pl["designs"] = designs
        out[b] = pl
    return out


def _feasible_before(recs: Sequence[dict], a: int) -> bool:
    """phase0 for a log without it in the header: a feasible node exists before the session's first decision."""
    n_dec = 0
    for r in recs:
        if r.get("type") == "supplied":
            res = r["node"].get("result") or {}
        elif r.get("type") == "decision":
            if n_dec >= a:
                break
            n_dec += 1
            res = (r.get("node") or {}).get("result") or {}
        else:
            continue
        if res.get("feasible") and res.get("objective") is not None and res.get("failure") is None:
            return True
    return False


# ── payment (verl python, trainer) ───────────────────────────────────────────────────────────────────────────────────────

def u_value(fin: Optional[dict]) -> Optional[float]:
    """U of one complete finish (None for a missing / incomplete one)."""
    if not fin or not fin.get("complete"):
        return None
    f = fin.get("f_fin")
    if f is None:
        return U_FAIL
    return math.log(U_NUM / (max(0.0, float(f)) + U_EPS))


def pay_group(plans: Dict[str, Optional[dict]], fin: Dict[str, Optional[dict]], rows: Dict[str, List[dict]],
              cfg: dict) -> Dict[str, Optional[dict]]:
    """Per session {"rew": [reward term per row in S_fit units], "dU": [...] | None, "gain": sum w dU / S_fit | None,
    "bonus": B_rep | None}; None for an unvalued improve session. cfg: cell, S_fit {cell: S}, raw_weight, rep_beta."""
    cell = str(cfg["cell"])
    S = max(float((cfg.get("S_fit") or {}).get(cell, 1.0)), 1e-12)
    raw_w, beta = float(cfg.get("raw_weight", 0.20)), float(cfg.get("rep_beta", 0.20))
    out: Dict[str, Optional[dict]] = {}
    if cell.endswith("|improve"):
        for b, rs in rows.items():
            pl = plans.get(b)
            if not pl or "error" in pl or len(rs) != int(pl.get("n_dec", -1)) \
                    or [r.get("c_abs") for r in rs] != list(pl["calls"]):
                out[b] = None
                continue
            U = {k: u_value(fin.get(k)) for k in [pl["h0"]] + list(pl["h"])}
            if any(v is None for v in U.values()):
                out[b] = None
                continue
            rew, dus, gain = [], [], 0.0
            prev = pl["h0"]
            for q, r in enumerate(rs):
                hk = pl["h"][q]
                du = 0.0 if hk == prev else U[hk] - U[prev]
                w = w_call(r.get("c_abs"))
                raw = raw_w * float(r.get("r_raw") or 0.0) if pl["kept"][q] else 0.0
                rew.append(w * (du + raw) / S)
                dus.append(du)
                gain += w * du / S
                prev = hk
            out[b] = {"rew": rew, "dU": dus, "gain": gain, "bonus": None}
        return out
    # repair: stage 4's raw term, plus the group-relative finished-cost bonus on the last row
    base = {b: [w_call(r.get("c_abs")) * float(r.get("r_raw") or 0.0) / S for r in rs] for b, rs in rows.items()}
    good = all(plans.get(b) and "error" not in plans[b] for b in rows)
    fe = {b: plans[b] for b in rows if good and plans[b].get("feasible_end")}
    ffin = {b: (fin.get(pl["end_key"]) or {}) for b, pl in fe.items()}
    bonus = {b: 0.0 for b in rows}
    if good and len(fe) >= 2 and all(v.get("complete") and v.get("f_fin") is not None for v in ffin.values()) \
            and all(pl.get("first_feasible_call") is not None for pl in fe.values()):
        for s, pl in fe.items():
            c_s = int(pl["first_feasible_call"])
            f_max = max(float(ffin[k]["f_fin"]) for k, pk in fe.items() if int(pk["first_feasible_call"]) >= c_s)
            bonus[s] = math.log((max(0.0, f_max) + U_EPS) / (max(0.0, float(ffin[s]["f_fin"])) + U_EPS))
    for b, rs in rows.items():
        rew = list(base[b])
        if rew and bonus[b]:
            rew[-1] += beta * w_call(rs[-1].get("c_abs")) * bonus[b] / S
        out[b] = {"rew": rew, "dU": None, "gain": None, "bonus": bonus[b]}
    return out
