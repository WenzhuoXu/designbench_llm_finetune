"""Plan and payment of the joint T3 + T4 discrete-configuration stage (coordinator build order 12-12, item 2;
gemini_t3t4_discrete_stage_r2_20261212.md B.3 as amended by attack_t3t4_discrete_stage_r2_20261212.md amendments 2, 3, 5, 6).
Family-independent: the class key and the finisher come per family (handoff_feasclass.CLASS_KEYS / config class_keys;
finisher_unit.FINISHERS / config finisher_modules).

The hand-off design of every state is dopt_vm/handoff_feasclass.py `replay` (the function the held-out scorer runs too).

Improve cell (session of k charged calls from a fixed or learner start; all siblings share the start state)
  * start representative h_s = replay's h0 (the raw-best raw-feasible design, supplied or model-produced, of the active class at the session
    start), class c_s; end class c_e = the active class after the session's last decision.
  * One representative per class per group (amendment 3): every sibling that ends in class c shares one design, the
    raw-best (objective, then harness design key) among the end hand-off designs of the siblings that end in c; a sibling
    that ends in c_s is represented by h_s itself. A sibling's finished value is the finish of its class's representative.
  * Utility, relative per group (amendment 5): dU_s = sgn (F(h_s) - F(rep(c_e))) / |F(h_s)|, sgn = +1 for a minimised
    objective. dU_s = 0 when c_e = c_s (no finish is planned for it), and when the two finishes are within their own
    resolutions, |F(rep(c_e)) - F(h_s)| <= res(h_s) + res(rep(c_e)) (amendment 6); a finish whose resolution is undefined
    (None) gives dU_s = 0.
  * Placement (amendment 2): the whole term w(c_abs) dU_s / S_fit(cell) sits on ONE reply, the one that changed the discrete
    coordinates of the lineage of the end class (replay's paid_t of the session's last class activation: the discrete edit
    itself, also when it went infeasible and a later reply repaired it; the activating reply when the class came by a parent
    switch); every other reply of the session gets 0. Raw sizing pay in improve cells is zero.
  * A session whose start holds no raw-feasible design (h_s None: only a repair-cell start, since supplied raw-feasible
    nodes are held from call 0, handoff_feasclass v1.1) and that ends with one is unvalued (None): the relative utility has
    no reference. A session that ends with none either has dU 0.
  * No U_FAIL (no finish of an infeasible design exists: the hand-off is raw-feasible by construction), no private witness,
    no finisher cap. A design without a complete finish leaves the sessions that need it unvalued (None).
Repair cell: stage 4's raw term w(c_abs) r_raw / S_fit on every row, unchanged; no finish, no bonus (the draft's repair bonus
  and its beta have no rule: attack C "Repair bonus"; not built).

Interfaces (same shapes as impl_cap5fv dopt_vm/handoff.py, so the trainer's _g_fin_reward and prover.fin_plan_group call
these in place of handoff.plan_group / pay_group):
  plan_group(sessions {log base: records}, family, class_key) -> {log base: plan}
  pay_group(plans, fin {design key: finisher result | None}, rows {log base: [row]}, cfg) -> {log base: pay | None}
cfg: "cell", "S_fit" {cell: S}, optional "fin_value" (result field read as F: "value" = unrounded finish, default;
"value_format" = the design-format write-out; the reference-surface choice of amendment 8 / 13 is open).
"""

from __future__ import annotations

import importlib
from typing import Callable, Dict, List, Optional, Sequence

from dopt_vm import handoff_feasclass as hfc

PHASE = 1
VERSION = "t3t4fc-handoff-1 (H-FeasClass " + hfc.__version__ + "; amendments 2, 3, 4, 5, 6)"


def w_call(c_abs) -> float:
    return 0.0 if c_abs is None else 0.3 + 0.7 * (41 - int(c_abs)) / 40.0


def class_key_for(family: str, class_keys: Optional[dict] = None) -> Callable[[dict], str]:
    fam = str(family)[:2]
    spec = (class_keys or {}).get(fam)
    if spec:
        mod, fn = str(spec).split(":", 1)
        return getattr(importlib.import_module(mod), fn)
    if fam not in hfc.CLASS_KEYS:
        raise KeyError(f"no class key for family {fam} (dopt.finisher_cfg.class_keys)")
    return hfc.CLASS_KEYS[fam]


def _phase0(recs: Sequence[dict], a: int) -> str:
    ph0 = (recs[0].get("actor") or {}).get("phase0")
    if ph0 is not None:
        return str(ph0)
    n_dec = 0
    for r in recs:                                   # a feasible node (supplied or evaluated) before the session start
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
            return "improve"
    return "repair"


# ── plan (bundle python, prover server) ──────────────────────────────────────────────────────────────────────────────────

def plan_group(sessions: Dict[str, List[dict]], family: str, class_key: Callable[[dict], str]) -> Dict[str, dict]:
    """sessions {log base: records} of one start (siblings). Per session its plan; improve plans name the designs to
    finish: the start representative (role start, once per group, only when some sibling changes class) and the
    representative of the session's end class when it differs from the start class (role step)."""
    fam = str(family)[:2]
    rp, ph = {}, {}
    for b, recs in sessions.items():
        rp[b] = hfc.replay(recs, class_key)
        ph[b] = _phase0(recs, rp[b]["start"])
    out: Dict[str, dict] = {}
    imp = [b for b in sessions if ph[b] == "improve"]
    # one representative per end class over the group (amendment 3)
    reps: Dict[str, tuple] = {}
    for b in imp:
        r = rp[b]
        ce, he = r["c"][-1], r["h"][-1]
        if ce is None or ce == r["c0"] or he is None:
            continue
        nd = r["nodes"][he]
        sgn = 1.0 if r["direction"] == "min" else -1.0
        cand = (sgn * float(nd["result"]["objective"]), str(nd["key"]), b, he)
        if ce not in reps or cand[:2] < reps[ce][:2]:
            reps[ce] = cand
    any_change = bool(reps)
    for b, recs in sessions.items():
        r = rp[b]
        a = r["start"]
        D = len(r["calls"])
        pl = {"cell": f"{fam}|{ph[b]}", "phase0": ph[b], "start": a, "n_dec": D - a, "calls": r["calls"][a:],
              "kinds": [str((d.get("outcome") or {}).get("kind")) for d in recs if d.get("type") == "decision"][a:],
              "direction": r["direction"], "version": VERSION, "fc_version": r["version"], "designs": []}
        if ph[b] == "improve":
            h0, c0, ce = r["h0"], r["c0"], r["c"][-1]
            acts = r["activations"]
            last = acts[-1] if acts else None
            changed = ce is not None and ce != c0
            pl.update({"c0": hfc.short(c0), "c_end": hfc.short(ce), "changed": changed,
                       "n_activations": len(acts), "routes": [x["route"] for x in acts],
                       "h0_key": r["nodes"][h0]["key"] if h0 is not None else None, "h0_missing": h0 is None,
                       "paid_q": (int(last["paid_t"]) - a) if (changed and last is not None) else None,
                       "route": last["route"] if (changed and last is not None) else None, "end_key": None})
            if changed and h0 is not None:
                rep = reps[ce]
                rnode = rp[rep[2]]["nodes"][rep[3]]
                pl["end_key"] = rnode["key"]
                pl["designs"].append({"key": r["nodes"][h0]["key"], "design": r["nodes"][h0]["design"], "role": "start"})
                if rnode["key"] != pl["h0_key"]:
                    pl["designs"].append({"key": rnode["key"], "design": rnode["design"], "role": "step"})
            pl["group_change"] = any_change
        out[b] = pl
    return out


# ── payment (verl python, trainer) ───────────────────────────────────────────────────────────────────────────────────────

def _fin_val(fin: Optional[dict], field: str):
    if not fin or not fin.get("complete") or fin.get(field) is None:
        return None
    return float(fin[field])


def pay_group(plans: Dict[str, Optional[dict]], fin: Dict[str, Optional[dict]], rows: Dict[str, List[dict]],
              cfg: dict) -> Dict[str, Optional[dict]]:
    """Per session {"rew": [term per row in S_fit units], "dU": float | None, "gain": w dU / S_fit | None, "paid_q",
    "bonus": None}; None for an unvalued session."""
    cell = str(cfg["cell"])
    S = max(float((cfg.get("S_fit") or {}).get(cell, 1.0)), 1e-12)
    field = str(cfg.get("fin_value") or "value")
    out: Dict[str, Optional[dict]] = {}
    if not cell.endswith("|improve"):
        for b, rs in rows.items():
            out[b] = {"rew": [w_call(r.get("c_abs")) * float(r.get("r_raw") or 0.0) / S for r in rs], "dU": None,
                      "gain": None, "paid_q": None, "bonus": None}
        return out
    for b, rs in rows.items():
        pl = plans.get(b)
        if not pl or "error" in pl or len(rs) != int(pl.get("n_dec", -1)) \
                or [r.get("c_abs") for r in rs] != list(pl["calls"]):
            out[b] = None
            continue
        zero = [0.0] * len(rs)
        if not pl.get("changed"):
            out[b] = {"rew": zero, "dU": 0.0, "gain": 0.0, "paid_q": None, "bonus": None}
            continue
        if pl.get("h0_missing"):
            out[b] = None                              # no reference design at the session start
            continue
        f0 = _fin_val(fin.get(pl["h0_key"]), field)
        f1 = f0 if pl["end_key"] == pl["h0_key"] else _fin_val(fin.get(pl["end_key"]), field)
        if f0 is None or f1 is None or f0 == 0.0:
            out[b] = None
            continue
        r0 = (fin.get(pl["h0_key"]) or {}).get("resolution")
        r1 = (fin.get(pl["end_key"]) or {}).get("resolution")
        sgn = 1.0 if pl.get("direction", "min") == "min" else -1.0
        if r0 is None or r1 is None or abs(f1 - f0) <= float(r0) + float(r1):
            du = 0.0
        else:
            du = sgn * (f0 - f1) / abs(f0)
        q = pl.get("paid_q")
        if q is None or not 0 <= int(q) < len(rs):
            out[b] = None
            continue
        rew = list(zero)
        g = w_call(rs[int(q)].get("c_abs")) * du / S
        rew[int(q)] = g
        out[b] = {"rew": rew, "dU": du, "gain": g, "paid_q": int(q), "bonus": None}
    return out
