"""Hand-off design and per-reply payment of stage 66 cap5fv (coordinator 12-11 phase 2; PLAN_cap5fv_20261211.md method 1, 3, 4;
gemini_next_stage_r3_20261211.md section 2 "H-Comp" and section 5 items 2, 4, 5; attack A2, A5, A6, A7, A11).

ONE source for the hand-off rule: dopt_vm/handoff_comp.py, the stdeval session's file taken verbatim (version "1.0
(2026-12-11)", md5 f885273e9b90fc5c955e2f217788a820, = trace stdeval_probe/handoff_comp.py), which the stage-67 scorer runs
too. `handoff_track` below only re-indexes its per-call points per decision for the trainer's plan (plan_group, bundle python in
the prover server). handoff_comp imports the dopt harness only when called, so the verl python can import this module for
pay_group without dopt.

Hand-off design h (H-Comp, handoff_comp.py): the decision records replayed from decision 0; tree = supplied nodes plus every
node a solve / archive / divergence decision carries; signature = the non-continuous coordinates of env.to_vector (cat floor,
bool >= .5, int round; T3 material only of installed members); call 0: h = leader(supplied), z* = its signature; a charged
solve / archive decision whose node has no failure sets z* to that node's signature and h = min over tree nodes with z* of
(harness rank_key, id); every other decision leaves both unchanged. Per decision t: h after t is the point of t's charged call,
else (uncharged decision) unchanged.

Payment (pay_group, verl python), U(d) = ln(200.01 / (max(0, f_fin) + 0.01)) when the finisher returns a feasible design of
cost f_fin, U = -0.5 when it returns none (U_FAIL; strictly below any feasible board):
  T4|improve  row t of a session: w(c_abs,t) [U(h_t) - U(h_t-1) + raw_w r_raw,t 1[the reply's node has z*(h_t-1)]] / S_fit;
              h_-1 = the hand-off design of the session's start state (shared by the siblings). A session is valued only when
              every hand-off design of its plan has a complete finish (else None: unvalued, A6 / A11).
  T4|repair   stage 4's w r_raw / S_fit on every row, plus on the session's last row beta w(c_abs) B_rep / S_fit with
              B_rep,s = ln((f_max + .01) / (f_fin,s + .01)), f_max over the group's feasible-ending siblings whose first
              feasible call is not earlier than s's own (s included, A7), f_fin of a session = finish of its feasible end
              (the harness leader at the session end, feasible); B_rep = 0 for every sibling when fewer than two siblings
              end feasible or a feasible end's finish is missing (R2 3.5; the repair rows stay valid).
w(c) = 0.3 + 0.7 (41 - c) / 40 (0 when c_abs is None).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

from dopt_vm import handoff_comp as _hc

PHASE = 2
VERSION = "cap5fv-handoff-2 (H-Comp = stdeval handoff_comp.py " + _hc.__version__ + ")"
U_NUM, U_EPS, U_FAIL = 200.01, 0.01, -0.5
signature = _hc.signature


def w_call(c_abs) -> float:
    return 0.0 if c_abs is None else 0.3 + 0.7 * (41 - int(c_abs)) / 40.0


def handoff_track(records: Sequence[dict], env) -> dict:
    """handoff_comp's points per decision of one episode log (header, supplied, decisions, footer); env loaded with the
    log's problem. Returns
      start    header.branch.at_decision (0 for an episode that is not a branch): the first decision of the session
      h        [node id] of length D + 1: h[0] = call-0 hand-off, h[t + 1] after decision t
      kept     [bool] per decision: the reply's node (outcome.node: new, diverged or revisited) has the active signature
               before the decision
      evaluated [bool] per decision: the decision set z* (charged, solve / archive, no failure)
      calls    [int] per decision: calls used after it (= the training rows' c_abs; capped at budget_B as handoff_comp)
      kinds    [str] per decision: outcome kind
      nodes    {id: {"key", "design", "result", "call", "decision"}} for every node h names and the end incumbent
      feasible_end, incumbent_end (harness leader at the end when feasible), first_feasible_call (calls after the first
      charged solve / archive decision whose node is feasible), direction, problem_id, family, version, comp_version"""
    out = _hc.handoff_comp(list(records), env)
    pts, tree = out["points"], out["nodes"]
    by_t = {p["t"]: p for p in pts[1:]}
    decs = [r for r in records if r.get("type") == "decision"]
    sig: Dict[int, str] = {}

    def z(i: int) -> str:
        if i not in sig:
            sig[i] = _hc.signature(env, tree[i]["design"])
        return sig[i]

    cur, zc = pts[0]["node"], pts[0]["signature"]
    H, kept, evaluated, calls, kinds = [cur], [], [], [], []
    ncalls, first_feas = 0, None
    for t, r in enumerate(decs):
        o = r.get("outcome") or {}
        kind = str(o.get("kind"))
        nd = r.get("node")
        rid = o.get("node")
        kept.append(bool(rid is not None and int(rid) in tree and z(int(rid)) == zc))
        p = by_t.get(t)
        ev = bool(p is not None and kind in ("solve", "archive") and nd is not None
                  and (nd.get("result") or {}).get("failure") is None)
        if p is not None:
            ncalls, cur, zc = int(p["call"]), int(p["node"]), p["signature"]
            if ev and first_feas is None and (nd.get("result") or {}).get("feasible"):
                first_feas = ncalls
        evaluated.append(ev)
        calls.append(ncalls)
        kinds.append(kind)
        H.append(cur)
    lead = int(pts[-1]["leader"])
    lr = tree[lead].get("result") or {}
    inc = lead if (lr.get("feasible") and lr.get("objective") is not None and lr.get("failure") is None) else None
    named = set(H) | ({inc} if inc is not None else set())
    h0 = records[0]
    return {"start": int(out["at_decision"]), "h": H, "kept": kept, "evaluated": evaluated, "calls": calls, "kinds": kinds,
            "nodes": {i: {"key": tree[i]["key"], "design": tree[i]["design"], "result": tree[i]["result"],
                          "call": tree[i].get("call"), "decision": tree[i].get("decision")} for i in named},
            "feasible_end": inc is not None, "incumbent_end": inc, "first_feasible_call": first_feas,
            "direction": out["direction"], "problem_id": out["problem_id"], "family": h0.get("family"),
            "version": VERSION, "comp_version": out["version"]}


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
