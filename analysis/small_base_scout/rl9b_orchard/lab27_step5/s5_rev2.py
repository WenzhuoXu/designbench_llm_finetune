"""lab27 step 5 (coordinator 12-13): rev2 re-solve of the stored T4 episodes behind rows of groups B and C. CPU only.

Every log is replayed twice in lockstep with harness_r5 (T4 = ThermalEnvR2):
  old  the logged results (resolve=False, Episode.from_log's oracle path) on the v4.2 record with the log's own design-0
       reading (reading0 and prior_evals of the header's v4 record), i.e. exactly the state the stored prompts were built
       from;
  rev2 every call re-solved (resolve=True) on the v4.2 record (lab27/r5/data/T4_v42_train_prelim.jsonl; design0,
       constraints, objective and brief equal to v4, reading0 rev2).
Per decision t (state before t): the PARENT design's feasibility (old / rev2), the incumbent id (old / rev2; the
INCUMBENT line of the stored prompt is the old one), the held states (lab27_reward.held_state) and r = call_reward
(cell T4|improve, as lab27_score.py), and structural differences of the rev2 replay (outcome kind / charged / call / node /
parent / reason, design key, node presence: dopt.episode._compare without the result fields).

  --score DIR,...   lab27 score dirs of rounds 1-4 (continuations.jsonl: every 27B continuation and 9B sibling of every
                    T4 state, with log path and upto). Window = lab27_score.score_cont's cut (6 counted calls / 12
                    decisions / episode end, on the old replay). Out: cont_rev2.jsonl, one line per continuation.
  --teacher DIR     the rows_r3 T4 teacher episode logs. Whole episode. dopt/rows.py episode keep rule (reaches
                    feasibility, or improves the call-0 incumbent objective) on the old and on the rev2 results.
                    Out: teacher_rev2.jsonl, one line per episode.
A problem without a v4.2 record (T4_board_0008) is written with "no_v42": true and not replayed.

  PYTHONPATH=<harness_r5>:<lab27> $DOPT_PY s5_rev2.py --v42 F --score D1,D2,D3,D4 --teacher DIR --out OUT --workers N
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

K_CALLS, K_DEC = 6, 12
FAM = "T4"
CELL = "T4|improve"
V42 = {}


def w_call(c):
    return 0.3 + 0.7 * (41 - int(c)) / 40.0


def _init(v42_path):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    for line in open(v42_path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            V42[r["problem_id"]] = r


def _step(ep, r, resolve):
    """One logged decision into ep: the body of dopt.episode.Episode.from_log's loop."""
    from dopt.env import action_from_json
    oracle = None if resolve else {"kind": r["outcome"]["kind"], "node": r["node"]}
    o = r["outcome"]
    if r.get("reply") is not None:
        return ep.step_reply(r["reply"], context=r.get("context"), actor=r.get("actor"), _oracle=oracle)
    if o["kind"] == "stop":
        return ep.stop(o.get("reason") or "stop", actor=r.get("actor"))
    if isinstance(o.get("action"), dict) and "vector" in o["action"]:
        return ep.step_design(r["node"]["design"] if r["node"] else ep.nodes[o["node"]].design, parent=o.get("parent"),
                              label=o["action"].get("label", "vector"), vector=o["action"].get("vector"),
                              actor=r.get("actor"), _oracle=oracle)
    act = action_from_json(o["action"]) if o.get("action") is not None else (o.get("action_text") or "")
    return ep.step_action(o.get("parent", -1), act, rationale=(r["node"] or {}).get("rationale"), actor=r.get("actor"),
                          _oracle=oracle)


def _pair(recs):
    """(ep_old, ep_rev2, decisions) for one log; None when the problem has no v4.2 record."""
    from dopt.episode import Episode
    from dopt.families import make_env
    h = recs[0]
    po = h["problem"]
    v = V42.get(po["problem_id"])
    if v is None:
        return None
    hyb = dict(v)
    hyb["reading0"] = po["reading0"]
    hyb["prior_evals"] = po.get("prior_evals", [])
    kw = dict(method=h["method"], actor=h["actor"], context_cfg=h.get("context_cfg"), seed=h["seed"],
              max_decisions=h.get("max_decisions"), think_budget=h.get("think_budget_tokens"),
              episode_id=h["episode_id"], branch=h.get("branch"))
    ep_o = Episode(hyb, make_env(FAM), **kw)
    ep_n = Episode(dict(v), make_env(FAM), **kw)
    return ep_o, ep_n, [r for r in recs if r.get("type") == "decision"]


def _feas(ep, nid):
    if nid is None or not isinstance(nid, int) or nid < 0 or nid >= len(ep.nodes):
        return None
    return bool(ep.nodes[nid].result.feasible)


def _inc(ep):
    n = ep.incumbent()
    return n.id if n is not None else None


def _struct(old, new):
    from dopt.episode import _compare
    return [m["what"] for m in _compare(old, new) if m["what"].startswith(("outcome.", "design key", "node presence"))]


def _load(path):
    from dopt.replay import read_log
    return [dict(r) for r in read_log(path)[0]]


def cont_job(job):
    """job: (round, sid, actor, sample, source, path, upto, U_old)."""
    from lab27_reward import call_reward, held_state
    rn, sid, actor, sample, source, path, upto, U_old = job
    base = {"round": rn, "sid": sid, "actor": actor, "sample": sample, "source": source, "path": path, "upto": upto,
            "U_old": U_old}
    try:
        recs = _load(path)
        pr = _pair(recs)
        base["problem_id"] = recs[0]["problem"]["problem_id"]
        if pr is None:
            return {**base, "no_v42": True}
        ep_o, ep_n, decs = pr
        for t in range(min(upto, len(decs))):
            _step(ep_o, decs[t], False)
            _step(ep_n, decs[t], True)
        calls0 = int(ep_o.calls)
        bo, bn = held_state(ep_o), held_state(ep_n)
        h0o, h0n = bo, bn
        U_o = U_n = 0.0
        out, t, n_dec, why, struct = [], upto, 0, None, []
        while True:
            if t >= len(decs):
                why = "log_end"
                break
            if ep_o.calls - calls0 >= K_CALLS:
                why = "calls"
                break
            if n_dec >= K_DEC:
                why = "decisions"
                break
            if ep_o.done:
                why = "done"
                break
            r = decs[t]
            par = (r.get("outcome") or {}).get("parent", (r.get("node") or {}).get("parent"))
            rec = {"t": t, "parent": par, "pf_old": _feas(ep_o, par), "pf_new": _feas(ep_n, par),
                   "inc_old": _inc(ep_o), "inc_new": _inc(ep_n), "logged_inc_before": decs[t - 1].get("incumbent") if t else None}
            no = _step(ep_o, r, False)
            nn = _step(ep_n, r, True)
            s = _struct(r, nn)
            if s:
                struct.append({"t": t, "what": s[:3]})
            ao, an = held_state(ep_o), held_state(ep_n)
            ko, kn = no["outcome"]["kind"], nn["outcome"]["kind"]
            ro, _ = call_reward(bo, ao, ko, ep_o.direction, 1.0, "improve", cell=CELL)
            rn2, _ = call_reward(bn, an, kn, ep_n.direction, 1.0, "improve", cell=CELL)
            c_abs = int(ep_n.calls)
            rec.update({"kind_old": ko, "kind_new": kn, "node_old": no["outcome"].get("node"),
                        "node_new": nn["outcome"].get("node"), "parent_old": no["outcome"].get("parent"),
                        "parent_new": nn["outcome"].get("parent"), "r_old": ro, "r_raw": rn2, "c_abs": c_abs,
                        "w_r": (w_call(c_abs) * rn2) if rn2 else 0.0, "struct": bool(s),
                        "feas_old": (no.get("node") or {}).get("result", {}).get("feasible") if no.get("node") else None,
                        "feas_new": (nn.get("node") or {}).get("result", {}).get("feasible") if nn.get("node") else None})
            U_o += ro
            U_n += rn2
            bo, bn = ao, an
            out.append(rec)
            n_dec += 1
            t += 1
        # PARENT path to the end incumbent (lab27_score / build_rows_s2 rule P), on each replay
        def path(side, end_inc):
            creator = {}
            for x in out:
                if x["node_" + side] is not None and x["kind_" + side] != "revisit":
                    creator[x["node_" + side]] = x["t"]
            on, n = set(), end_inc
            byt = {x["t"]: x for x in out}
            while n in creator:
                on.add(creator[n])
                n = byt[creator[n]]["parent_" + side]
            return on
        end_o, end_n = (_inc(ep_o), _inc(ep_n)) if out else (None, None)
        on_o = path("old", end_o) if out else set()
        on_n = path("new", end_n) if out else set()
        for x in out:
            x["on_path_old"] = x["t"] in on_o
            x["on_path_rev2"] = x["t"] in on_n
        return {**base, "why": why, "decisions": n_dec, "U_old_replay": U_o, "U_rev2": U_n, "end_inc_old": end_o,
                "end_inc_rev2": end_n, "start_feasible_old": h0o.feasible, "start_feasible_rev2": h0n.feasible,
                "start_inc_old": _inc_at(out, "inc_old"), "start_inc_rev2": _inc_at(out, "inc_new"),
                "struct": struct, "replies": out}
    except Exception as e:                       # reported per continuation, never stops the run
        return {**base, "error": repr(e)[:300]}


def _inc_at(out, k):
    return out[0][k] if out else None


def _keep_all(sup_results, dec_results, direction):
    """dopt/rows.py episode_rows: keep_all over (result dict or None) of the supplied designs and of each decision."""
    def better(a, b):
        return b is None or (a < b if direction == "min" else a > b)
    inc0 = None
    for res in sup_results:
        if res["feasible"] and res["objective"] is not None and better(res["objective"], inc0):
            inc0 = res["objective"]
    inc = inc0
    for res in dec_results:
        if res is None:
            continue
        if res["feasible"] and res["objective"] is not None and better(res["objective"], inc):
            inc = res["objective"]
    return (inc0 is None and inc is not None) or (inc0 is not None and inc is not None and better(inc, inc0))


def teacher_job(path):
    base = {"path": path}
    try:
        recs = _load(path)
        h = recs[0]
        base.update({"episode_id": h["episode_id"], "problem_id": h["problem"]["problem_id"]})
        pr = _pair(recs)
        if pr is None:
            return {**base, "no_v42": True}
        ep_o, ep_n, decs = pr
        d = ep_o.direction
        sup_old = [r["node"]["result"] for r in recs if r.get("type") == "supplied"]
        sup_new = [{"feasible": bool(n.result.feasible), "objective": n.result.objective} for n in ep_n.nodes]
        per, res_o, res_n, struct = [], [], [], []
        for r in decs:
            t = r["t"]
            par = (r.get("outcome") or {}).get("parent", (r.get("node") or {}).get("parent"))
            rec = {"t": t, "parent": par, "pf_old": _feas(ep_o, par), "pf_new": _feas(ep_n, par),
                   "inc_old": _inc(ep_o), "inc_new": _inc(ep_n)}
            _step(ep_o, r, False)
            nn = _step(ep_n, r, True)
            s = _struct(r, nn)
            if s:
                struct.append({"t": t, "what": s[:3]})
            rec["struct"] = bool(s)
            res_o.append((r.get("node") or {}).get("result") if r.get("node") else None)
            res_n.append((nn.get("node") or {}).get("result") if nn.get("node") else None)
            per.append(rec)
        return {**base, "decisions": len(decs), "keep_all_old": _keep_all(sup_old, res_o, d),
                "keep_all_rev2": _keep_all(sup_new, res_n, d), "struct": struct, "per": per}
    except Exception as e:
        return {**base, "error": repr(e)[:300]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v42", required=True)
    ap.add_argument("--score", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)      # first N continuations and teacher episodes only
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = []
    for ri, sd in enumerate([x for x in a.score.split(",") if x]):
        for line in open(os.path.join(sd, "continuations.jsonl"), encoding="utf-8"):
            c = json.loads(line)
            if c.get("error") or c.get("family") != FAM:
                continue
            jobs.append(("r%d" % (ri + 1), c["sid"], c["actor"], c["sample"], c["source"], c["path"], int(c["upto"]),
                         c["U"]))
    tpaths = sorted(os.path.join(a.teacher, f) for f in os.listdir(a.teacher) if f.endswith(".jsonl"))
    if a.limit:
        jobs, tpaths = jobs[:a.limit], tpaths[:a.limit]
    print("continuations", len(jobs), "teacher episodes", len(tpaths), flush=True)
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.v42,)) as ex:
        with open(os.path.join(a.out, "teacher_rev2.jsonl"), "w", encoding="utf-8", newline="\n") as f:
            for r in ex.map(teacher_job, tpaths, chunksize=1):
                f.write(json.dumps(r) + "\n")
        print("teacher done", flush=True)
        n = 0
        with open(os.path.join(a.out, "cont_rev2.jsonl"), "w", encoding="utf-8", newline="\n") as f:
            for r in ex.map(cont_job, jobs, chunksize=2):
                f.write(json.dumps(r) + "\n")
                n += 1
                if n % 500 == 0:
                    print("continuations done", n, flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
