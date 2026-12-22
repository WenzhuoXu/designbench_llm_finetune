"""cbd1 Gates 1-3 (SFT_GEMINI.md 3.3 with the coordinator gate, amendments 1-8) on finished beam roots (Stream 1, Stream 2).
CPU only; deterministic; re-runnable as roots finish (a root already in OUT is skipped unless --redo).

Scope: method and data only.

Per finished root (DONE.json; drc's 'assigned_orchard' markers are skipped):
  Gate 2 (root admission, amendments 6-7; values as beam_collect logged them):
    crossing   the start state holds no raw-feasible design and the winning trajectory reaches one: d_feas = its first
               raw-feasible new design (call order); X+ = w(c_feas) q_join.
    basin      a basin-mode stage whose winning branch gained (beam_collect's gain rule: T3 finished gain > 2e-4 s_P,
               T4 > the A9 residual, T1pub O(d_end) > O(d_s)); d* = the last such stage's winner: T3 best_node, T4 the
               first design of the best class (best_class_first), T1pub d_end; admitted when C(d*) differs from C0 (the
               start incumbent's class; on a crossing root the class of d_feas). A root with no finished gain gives only
               its crossing turns, if it crossed (amendment 7).
  Gate 3 (DAG-ancestor filter): A = ancestors(d*) u ancestors(d_feas) among the root's new designs; a design of A keeps the
    turn that created it when it is
      advance   raw-infeasible, before the first raw-feasible design (repair toward d_feas)
      cross     d_feas
      post      raw-infeasible after first feasibility (a stepping stone on the way to d*)
      class     raw-feasible and of another class than its parent (T3 installed / materials / offsets, T4 t4val class,
                T1pub the multipliers M)
      bundle    T1pub, raw-feasible, same M, an edit of more than one parameter
      lfull     T1pub, raw-feasible, same M, one parameter, O(n) > O(parent)
      backtrack raw-feasible, same class, its PARENT is not the design of the previous counted decision, and C(d*) has
                not yet been reached on the chain
    and is dropped otherwise (in-basin polishing). Dropped turns stay in the prompt history of later turns.
  Gate 1 (per kept turn): the turn's reply was solved (outcome 'solve': no parse error, refusal, divergence), its design
    carries no solver failure, the problem is split 'train', and the target designs d_feas / d* carry no solver failure.
Output: OUT/turns.jsonl (one line per kept turn, with the 27B reply, the prefix index t for Episode.from_log(upto=t) and
the values Gate 5 compares against), OUT/roots.jsonl (per root: admission, counts per label, drops), OUT/think27b.json
(amendment 3: the 27B think lengths measured on the trajectories, per family and over the kept turns).
usage (bundle python, the beam stage's environment): python cbd_gates.py --stream s1 --roots-dir DIR [DIR ...] --out OUT
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from collections import Counter, defaultdict

from cbd_common import (append_jsonl, at_least_as_good, basin_value, class_of, failed, fam_of, feas, local_path,
                        read_jsonl, x_value)


def _load(path):
    from dopt.replay import read_log
    return read_log(local_path(path))[0]


def _replay(recs, upto=None):
    from dopt.episode import Episode
    from dopt.families import make_env
    env = make_env(recs[0]["problem"]["family"])
    ep, mism = Episode.from_log(recs, env, upto=upto, resolve=False)
    if mism:
        raise RuntimeError(f"replay mismatch {mism[:2]}")
    return ep


def _stages(rd):
    out, r = [], 1
    while os.path.exists(os.path.join(rd, f"stage_{r}.json")):
        out.append(json.load(open(os.path.join(rd, f"stage_{r}.json"))))
        r += 1
    return out


def _n_params(action) -> int:
    if isinstance(action, dict) and "bundle" in action:
        return len(action["bundle"])
    return 1


def do_root(rd: str, stream: str, out_dir: str) -> dict:
    done = json.load(open(os.path.join(rd, "DONE.json")))
    root = done["root"]
    rid = root["root_id"]
    st = _stages(rd)
    rec = {"root": rid, "stream": stream, "family": root["family"], "problem_id": root.get("problem_id"),
           "stop": done.get("stop"), "stages": len(st)}
    if not st or done.get("trajectory") is None or not os.path.exists(local_path(done["trajectory"])):
        rec["skip"] = "no trajectory"
        return rec
    start_recs = _load(st[0]["state_before"])
    ep0 = _replay(start_recs)
    if ep0.problem.get("split") != "train":
        rec["skip"] = f"split {ep0.problem.get('split')}"
        return rec
    n0, d0 = len(ep0.nodes), len(ep0.records)
    inc0 = ep0.incumbent()
    recs = _load(done["trajectory"])
    ep = _replay(recs)
    fam = fam_of(ep.problem)
    nodes = ep.nodes
    # node -> index of the decision that created it
    dec_of = {}
    for i, r in enumerate(ep.records):
        nd = (r.get("outcome") or {}).get("node")
        if nd is not None:
            dec_of[int(nd)] = i
    new = [n for n in nodes[n0:]]
    # Gate 2: crossing
    d_feas = None
    if inc0 is None:
        cand = sorted((n for n in new if feas(n)), key=lambda n: (int(n.call), n.id))
        d_feas = cand[0] if cand else None
    # Gate 2: basin gain
    d_star, gain_stage = None, None
    for s in st:
        w = s.get("winner")
        if s.get("mode") == "basin" and w is not None and (s.get("gains") or {}).get(str(w), (s.get("gains") or {}).get(w)):
            o = next(x["oracle"] for x in s["branches"] if x["branch"] == w)
            k = {"T3": "best_node", "T4": "best_class_first", "T1pub": "d_end"}[fam]
            if o.get(k) is not None:
                d_star, gain_stage = nodes[int(o[k])], s["stage"]
    c0 = class_of(fam, inc0.design) if inc0 is not None else (class_of(fam, d_feas.design) if d_feas is not None else None)
    if d_star is not None and class_of(fam, d_star.design) == c0:
        rec["basin_same_class"] = True
        d_star = None
    if d_feas is not None and failed(d_feas):
        d_feas = None
    mx = root.get("m_rl_X")                               # Stream 2 repair start: M_RL's best stored sibling crossing
    if d_feas is not None and mx is not None and not x_value(ep, d_feas) > float(mx):
        rec["crossing_not_above_m_rl"] = True
        d_feas = None
    if d_star is not None and failed(d_star):
        d_star = None
    rec.update(crossed=d_feas is not None, basin_gain=d_star is not None, gain_stage=gain_stage,
               d_feas=None if d_feas is None else d_feas.id, d_star=None if d_star is None else d_star.id,
               start_feasible=inc0 is not None, start_log=local_path(st[0]["state_before"]),
               traj=local_path(done["trajectory"]), n0=n0, inc0=None if inc0 is None else inc0.id,
               calls_start=int(ep0.calls), calls_end=int(ep.calls))
    if d_feas is None and d_star is None:
        rec["admitted"] = False
        return rec
    rec["admitted"] = True
    X_feas = x_value(ep, d_feas) if d_feas is not None else None
    V_star = basin_value(ep, fam, d_star) if d_star is not None else None

    def anc(n):
        out = []
        while n is not None and n.id >= n0:
            out.append(n)
            n = nodes[n.parent] if n.parent is not None and n.parent >= 0 else None
        return out
    A = {n.id: n for n in (anc(d_star) if d_star is not None else []) + (anc(d_feas) if d_feas is not None else [])}
    first_feas_call = None
    for n in sorted(new, key=lambda n: (int(n.call), n.id)):
        if feas(n):
            first_feas_call = int(n.call)
            break
    c_star = class_of(fam, d_star.design) if d_star is not None else None
    arrived_call = None
    if d_star is not None:
        for n in sorted(A.values(), key=lambda n: (int(n.call), n.id)):
            if feas(n) and class_of(fam, n.design) == c_star:
                arrived_call = int(n.call)
                break
    # node of the previous counted decision, per decision index
    prev_node, last = {}, None
    for i, r in enumerate(ep.records):
        prev_node[i] = last
        nd = (r.get("outcome") or {}).get("node")
        if nd is not None and (r.get("outcome") or {}).get("kind") == "solve":
            last = int(nd)
    labels, drops = Counter(), Counter()
    for n in sorted(A.values(), key=lambda n: (int(n.call), n.id)):
        t = dec_of.get(n.id)
        if t is None or t < d0:
            drops["no_decision"] += 1
            continue
        r = ep.records[t]
        oc = r.get("outcome") or {}
        par = nodes[n.parent] if n.parent is not None and n.parent >= 0 else None
        if n is d_feas:
            lab = "cross"
        elif not feas(n):
            lab = "advance" if (first_feas_call is None or int(n.call) < first_feas_call) else "post"
        else:
            cn, cp = class_of(fam, n.design), (class_of(fam, par.design) if par is not None else None)
            if cn != cp:
                lab = "class"
            elif fam == "T1pub" and _n_params(oc.get("action")) > 1:
                lab = "bundle"
            elif fam == "T1pub" and at_least_as_good(fam, basin_value(ep, fam, n), None) and par is not None and feas(par) \
                    and basin_value(ep, fam, n) > (basin_value(ep, fam, par) or float("-inf")):
                lab = "lfull"
            elif prev_node.get(t) is not None and n.parent != prev_node.get(t) and \
                    (arrived_call is None or int(n.call) < arrived_call):
                lab = "backtrack"
            else:
                drops["polish"] += 1
                continue
        # Gate 1
        if oc.get("kind") != "solve" or failed(n):
            drops[f"gate1_{oc.get('kind')}"] += 1
            continue
        phase = "crossing" if (first_feas_call is None or int(n.call) <= first_feas_call) and inc0 is None else "basin"
        v_plus = X_feas if phase == "crossing" else V_star     # the quality a+ leads to (Gate 5 compares y- with it)
        rp = r.get("reply") or {}
        pa = r.get("parsed") or {}
        labels[lab] += 1
        append_jsonl(os.path.join(out_dir, "turns.jsonl"), {
            "turn_id": f"{stream}|{rid}|{t}", "stream": stream, "root": rid, "family": fam,
            "problem_id": ep.problem.get("problem_id"), "traj": local_path(done["trajectory"]),
            "start_log": local_path(st[0]["state_before"]), "n0": n0, "inc0": None if inc0 is None else inc0.id, "t": t, "node": n.id,
            "parent": n.parent, "call": int(n.call), "label": lab, "phase": phase, "feasible": feas(n),
            "v_plus": v_plus, "X_feas": X_feas, "V_star": V_star, "d_star": None if d_star is None else d_star.id,
            "d_feas": None if d_feas is None else d_feas.id, "action_text": oc.get("action_text"),
            "action": oc.get("action"), "answer": rp.get("answer"), "reasoning": rp.get("reasoning"),
            "think_tokens": rp.get("think_tokens"), "think_end": rp.get("think_end"),
            "answer_tokens": rp.get("answer_tokens"), "ctx_hash": (r.get("context") or {}).get("hash"),
            "rationale": pa.get("rationale")})
    rec["labels"], rec["drops"] = dict(labels), dict(drops)
    rec["think_tokens"] = [((r.get("reply") or {}).get("think_tokens"), (r.get("reply") or {}).get("think_end"))
                           for r in ep.records[d0:] if r.get("reply")]
    return rec


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--stream", required=True)
    p.add_argument("--roots-dir", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--redo", action="store_true")
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    seen = {r["root"] for r in read_jsonl(os.path.join(a.out, "roots.jsonl"))} if not a.redo else set()
    for d in a.roots_dir:
        for rid in sorted(os.listdir(d)):
            rd = os.path.join(d, rid)
            dp = os.path.join(rd, "DONE.json")
            if rid in seen or not os.path.exists(dp):
                continue
            try:
                if json.load(open(dp)).get("stop") == "assigned_orchard":
                    continue
                rec = do_root(rd, a.stream, a.out)
            except Exception:                              # noqa: BLE001
                rec = {"root": rid, "stream": a.stream, "error": traceback.format_exc()[-1500:]}
            append_jsonl(os.path.join(a.out, "roots.jsonl"), rec)
            print(json.dumps({k: rec.get(k) for k in ("root", "admitted", "crossed", "basin_gain", "labels", "drops",
                                                       "skip", "error")}), flush=True)
    # summary + amendment 3: 27B think lengths
    R = read_jsonl(os.path.join(a.out, "roots.jsonl"))
    T = read_jsonl(os.path.join(a.out, "turns.jsonl"))
    th = defaultdict(list)
    for r in R:
        for tt, te in r.get("think_tokens") or []:
            if tt is not None:
                th[r["family"]].append((int(tt), te))

    def q(v, p_):
        v = sorted(v)
        return v[min(len(v) - 1, int(p_ * (len(v) - 1) + 0.5))] if v else None
    summ = {"roots": len(R), "admitted": sum(1 for r in R if r.get("admitted")),
            "by_family": {}, "turns_by_family_label": {}}
    for f in sorted({r.get("family") for r in R if r.get("family")}):
        Rf = [r for r in R if r.get("family") == f]
        Tf = [t for t in T if t["family"] == f]
        summ["by_family"][f] = {"roots": len(Rf), "crossed": sum(1 for r in Rf if r.get("crossed")),
                                "basin_gain": sum(1 for r in Rf if r.get("basin_gain")),
                                "admitted": sum(1 for r in Rf if r.get("admitted")), "turns": len(Tf),
                                "drops": dict(sum((Counter(r.get("drops") or {}) for r in Rf), Counter()))}
        summ["turns_by_family_label"][f] = dict(Counter(t["label"] for t in Tf))
        v = [x[0] for x in th[f]]
        kt = [int(t["think_tokens"]) for t in Tf if t.get("think_tokens") is not None]
        summ.setdefault("think27b", {})[f] = {
            "decisions": len(v), "median": q(v, .5), "q25": q(v, .25), "q75": q(v, .75),
            "budget_share": round(sum(1 for x in th[f] if x[1] == "budget") / max(1, len(v)), 3),
            "kept_turns_median": q(kt, .5), "kept_turns_le_6400": sum(1 for x in kt if x <= 6400), "kept_turns": len(kt)}
    json.dump(summ, open(os.path.join(a.out, "gates123_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    sys.exit(main())
