"""chain_env.py (bundle python, CPU): the harness side of the T4|improve chain build (STAGE14_T4I_GEMINI.md 1.2 with the
coordinator's gate). Serves chain_gen.py over JSON lines; a pool of processes, no state kept between requests: a build state is
a session log on disk plus its decision count, restored the way a live session restores its start (Episode.from_log, upto).

  start   {log, upto}                                     -> {n0, inc0, sv, calls, remaining}: start tree size, incumbent, start
                                                             value (beam_collect._t4_value over the start tree)
  prompt  {chain, st}                                     -> the next step's prompts, or {"done"}: a_j*'s parent mapped through
          id_map to the state's own design #p^g; the hint = the difference between #p^g and d_{j+1}* on the elements a_j*
          touches (material, sheet, region, rotation verbatim; direction and tertile range of the factor; board cell and its
          quarter; the direction of the shift when the part stays in its quarter; no coordinate); edits #p^g already satisfies
          are left out, and a step with nothing left is skipped without a call. P is rendered by the harness function of a live
          session (dopt_rl.harness_worker._fit), so the earlier turns stand in it exactly as a live session carries them;
          P_g = the same messages with the hint appended to the last user message.
  step    {chain, st, cands}                              -> per candidate: refusal, or the design's class, signature, quarters,
          feasibility, own finish value, violation, and the window's G, D (dopt_rl.sgo_value.window_value, the run's trained
          utilities) up to and including this turn; the session log with the turn is written to st_dir/<tid>.jsonl
  suffix  {log_start, upto_start, log_end, upto_end}      -> {n0, inc0, sv, G, D, R, calls, remaining} of the suffix window
"""
from __future__ import annotations

import json
import os
import sys
import traceback
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dopt.context import CLOSE_TEXT, context_record, render_ids              # noqa: E402
from dopt.env import Bundle                                                   # noqa: E402
from dopt.episode import Episode                                              # noqa: E402
from dopt.families import make_env                                            # noqa: E402
from dopt.fmt import require_format_v2                                        # noqa: E402
from dopt.llm import load_tokenizer                                           # noqa: E402
from dopt.parse import parse_action                                           # noqa: E402
from dopt.replay import read_log                                              # noqa: E402
import dopt_rl.harness_worker as HW                                           # noqa: E402
from dopt_rl import sgo_value as SV                                           # noqa: E402
from dopt_rl import t4val                                                     # noqa: E402

import copy                                                                   # noqa: E402

ANSWER_CAP = 1024
META = {"kind": "llm", "actor_id": "b1_learner", "model": "b1_learner", "checkpoint": "gpk1_bridge", "answer_cap": ANSWER_CAP,
        "render": "apply_chat_template"}
EDGES = [float(x) for x in os.environ["T4I_EDGES"].split(",")]               # render.jsonl.report.json fold_tertile_edges.T4


def _init(tok_path):
    require_format_v2()
    HW.TOK = load_tokenizer(tok_path)
    HW.CLOSE_IDS = [int(x) for x in HW.TOK.encode(CLOSE_TEXT, add_special_tokens=False)]
    HW.N_CLOSE = len(HW.CLOSE_IDS)


def _open(log, upto):
    recs = [dict(r) for r in read_log(log)[0]]
    ep, mism = Episode.from_log(recs, make_env("T4"), upto=int(upto), resolve=False, branch=True, actor=META, method="b1")
    if mism:
        raise RuntimeError(f"restore mismatch {mism[:1]}")
    return ep


# ── where a part or pad stands, at the hint's resolution ────────────────────────────────────────────────────────────
def quarter(env, x, y):
    c = min(max(int(float(x) / env.Lx * env.nc), 0), env.nc - 1)
    r = min(max(int(float(y) / env.Ly * env.nr), 0), env.nr - 1)
    fx, fy = float(x) / env.Lx * env.nc - c, float(y) / env.Ly * env.nr - r
    return env.regions[r * env.nc + c], ("N" if fy >= 0.5 else "S") + ("E" if fx >= 0.5 else "W")


def places(env, d):
    return {**{n: "/".join(quarter(env, v[0], v[1])) for n, v in d["components"].items()},
            **{n: "/".join(quarter(env, v[0], v[1])) for n, v in d["sinks"].items()}}


def _shift(dx, dy):
    w = []
    if abs(dx) > 1e-9:
        w.append("larger x" if dx > 0 else "smaller x")
    if abs(dy) > 1e-9:
        w.append("larger y" if dy > 0 else "smaller y")
    return " and ".join(w)


def _fmt(x):
    return f"{x:.1f}" if x < 10 else f"{round(x):d}"


def _num(old, new):
    """direction and tertile range of the factor new / old (render_gpk1f._range)."""
    r = float(new) / float(old)
    fold = max(r, 1.0 / r)
    way = "increase" if r > 1 else "decrease"
    if fold > EDGES[3]:
        return f"{way} by a factor of more than {_fmt(EDGES[3])}"
    k = 0 if fold <= EDGES[1] else (1 if fold <= EDGES[2] else 2)
    return f"{way} by a factor of {_fmt(EDGES[k])} to {_fmt(EDGES[k + 1])}"


def diff(env, cur, tgt, act):
    """[(verb, target, description)] from the current parent design to the 27B's design on the elements the edit touches."""
    edits = list(act.edits) if isinstance(act, Bundle) else [act]
    out, seen = [], set()
    for e in edits:
        v, t = e.verb, str(e.args[0])
        kind = "pos" if v in ("PLACE", "MOVE_SINK") else "rot" if v == "ROTATE" else "k" if v == "SET_REGION_K" else "sheet"
        if (kind, t) in seen:
            continue
        seen.add((kind, t))
        if kind == "pos":
            a = cur["components"][t][:2] if v == "PLACE" else cur["sinks"][t]
            b = tgt["components"][t][:2] if v == "PLACE" else tgt["sinks"][t]
            dx, dy = float(b[0]) - float(a[0]), float(b[1]) - float(a[1])
            if abs(dx) <= 1e-9 and abs(dy) <= 1e-9:
                continue
            (c0, q0), (c1, q1) = quarter(env, *a), quarter(env, *b)
            out.append((v, t, f"to the {q1} quarter of cell {c1}" if (c0, q0) != (c1, q1)
                        else f"within the {q1} quarter of cell {c1}, toward {_shift(dx, dy)}"))
        elif kind == "rot":
            if int(cur["components"][t][2]) != int(tgt["components"][t][2]):
                out.append((v, t, "by 90 deg"))
        elif kind == "k":
            a, b = float(cur["k"][t]), float(tgt["k"][t])
            if abs(a - b) > 1e-9:
                out.append((v, t, _num(a, b)))
        else:
            a, b = cur["spreader"][t], tgt["spreader"][t]
            if b is None:
                if a is not None:
                    out.append(("REMOVE_SPREADER", t, ""))
            elif a is None:
                out.append(("ADD_SPREADER", t, f"{b[0]} sheet"))
            elif a[0] != b[0]:
                out.append(("ADD_SPREADER", t, f"{b[0]} sheet, replacing the {a[0]} sheet"))
            elif abs(float(a[1]) - float(b[1])) > 1e-9:
                out.append(("ADD_SPREADER", t, f"{b[0]} sheet, thickness {_num(a[1], b[1])}"))
    return out


def hint_text(facts, parent):
    groups, order = {}, []
    for v, t, d in facts:
        if (v, d) not in groups:
            groups[(v, d)] = []
            order.append((v, d))
        groups[(v, d)].append(t)
    parts = [f"{v} on {', '.join(groups[(v, d)])}" + (f" ({d})" if d else "") for v, d in order]
    s = f"\n\nFrom design #{int(parent)} it is worth looking at: {'; '.join(parts)}."
    if any("quarter" in d for _v, d in order):
        s += " (Quarters of a cell: N is the half with larger y, E the half with larger x.)"
    return s


def _start(q):
    ep = _open(q["log"], q["upto"])
    inc = ep.incumbent()
    n0 = len(ep.nodes)
    return {"n0": n0, "inc0": None if inc is None else int(inc.id), "sv": SV._start_t4(ep, n0), "calls": int(ep.calls),
            "remaining": int(ep.remaining)}


def _prompt(q):
    ch, st = q["chain"], q["st"]
    ep = _open(st["log"], st["upto"])
    j, idm = int(st["j"]), dict(st["id_map"])
    if ep.done:
        return {"done": True, "why": "budget"}
    while j < ch["L"]:
        s = ch["steps"][j]
        p = idm.get(str(s["parent"]), s["parent"])
        act, err = parse_action(s["action_text"], ep.grammar)
        if err:
            raise RuntimeError(f"27B action does not parse: {err}")
        facts = diff(ep.env, ep.nodes[int(p)].design, s["design"], act)
        if facts:
            break
        idm[str(s["id"])] = int(p)
        j += 1
    if j >= ch["L"]:
        return {"done": True, "why": "chain complete"}
    msgs, k_used, P = HW._fit(ep, ANSWER_CAP)
    if not HW._fits(ep, P, ANSWER_CAP):
        return {"done": True, "why": "overflow"}
    mg = copy.deepcopy(msgs)
    last = max(i for i, m in enumerate(mg) if m["role"] == "user")
    hint = hint_text(facts, p)
    mg[last]["content"] = mg[last]["content"] + hint
    return {"P": [int(x) for x in P], "P_g": [int(x) for x in render_ids(HW.TOK, mg)], "hint": hint, "j": j, "id_map": idm,
            "k_used": k_used, "think_budget": int(ep.think_budget)}


def _reply(c, P, budget):
    """The reply record of agent_loop._guided."""
    return {"model": "b1_learner", "seed": None, "latency_s": 0.0, "reasoning": c["z"], "answer": c["answer"].strip(),
            "think_end": "closed", "think_tokens": int(c["z_len"]), "think_budget": budget, "forced_close": False,
            "finish_reason": "stop", "prompt_tokens": len(P), "answer_tokens": int(c["y_len"]) - int(c["z_len"]),
            "ids_method": ["gpk1_guided", "gpk1_guided"], "usage": None, "error": None}


def _own_value(ep, n):
    raw = float(n.result.objective)
    h = t4val.finished(ep.problem, n).get("objective")
    return raw if h is None else min(float(h), raw)


def _step(q):
    st, out = q["st"], {}
    for c in q["cands"]:
        try:
            ep = _open(st["log"], st["upto"])
            msgs, k_used, P = HW._fit(ep, ANSWER_CAP)
            par, act_text = int(c["parent"]), c["action"]
            if not 0 <= par < len(ep.nodes):
                out[c["tid"]] = {"refusal": "refused: parent does not exist"}
                continue
            act, err = parse_action(act_text, ep.grammar)
            d, why = (None, err) if err else ep.env.apply(ep.nodes[par].design, act)
            if d is None:
                out[c["tid"]] = {"refusal": f"refused: {why}"[:200]}
                continue
            if ep.env.key(d) in ep.by_key:
                out[c["tid"]] = {"refusal": "revisit"}
                continue
            n0 = int(st["n0"])
            C0 = {t4val.class_key(n.design) for n in ep.nodes[:n0] if t4val.feasible(n)}
            ctx = context_record(msgs, k_used, len(P))
            ctx.pop("messages", None)
            rec = ep.step_reply(_reply(c, P, int(ep.think_budget)), context=ctx, actor=META)
            o = rec["outcome"]
            if o["kind"] not in ("solve", "archive"):
                out[c["tid"]] = {"refusal": f"{o['kind']}: {o.get('reason')}"[:200]}
                continue
            n = ep.nodes[int(o["node"])]
            feas = t4val.feasible(n)
            w = SV.window_value(ep, n0, st["inc0"], st["sv"])
            x = t4val.config_of(n.design)
            lp = os.path.join(q["st_dir"], f"{c['tid']}.jsonl")
            ep.write(lp + ".tmp")
            os.replace(lp + ".tmp", lp)
            k = t4val.class_key(n.design)
            out[c["tid"]] = {"refusal": None, "node": int(n.id), "class": k, "in_C0": k in C0, "sig": json.dumps(x),
                             "places": places(ep.env, n.design), "feasible": bool(feas),
                             "own_value": _own_value(ep, n) if feas else None,
                             "violation": float(n.result.total_violation()), "G": w.get("G_U"), "D": w.get("D_U"),
                             "R": w.get("R"), "value": w.get("value"), "werr": w.get("error"), "log": lp,
                             "upto": len(ep.records), "remaining": int(ep.remaining), "action_text": o.get("action_text")}
        except Exception:                                       # noqa: BLE001
            out[c["tid"]] = {"refusal": "error: " + traceback.format_exc()[-600:]}
    return out


def _target(q):
    """Signature and quarters of the chain's designs (for the class ranking)."""
    ep = _open(q["log"], q["upto"])
    return [{"sig": json.dumps(t4val.config_of(s["design"])), "places": places(ep.env, s["design"]),
             "class": t4val.class_key(s["design"])} for s in q["steps"]]


def _suffix(q):
    a = _open(q["log_start"], q["upto_start"])
    ep = _open(q["log_end"], q["upto_end"])
    n0, inc = len(a.nodes), a.incumbent()
    sv = SV._start_t4(a, n0)
    w = SV.window_value(ep, n0, None if inc is None else int(inc.id), sv)
    return {"n0": n0, "inc0": None if inc is None else int(inc.id), "sv": sv, "G": w.get("G_U"), "D": w.get("D_U"), "R": w.get("R"),
            "werr": w.get("error"), "calls": int(a.calls), "remaining": int(a.remaining)}


OPS = {"start": _start, "prompt": _prompt, "step": _step, "suffix": _suffix, "target": _target}


def _one(a):
    op, q = a
    try:
        return OPS[op](q)
    except Exception:                                           # noqa: BLE001
        return {"error": traceback.format_exc()[-1500:]}


def main():
    tok_path, nw = sys.argv[1], int(sys.argv[2])
    out = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    with Pool(nw, initializer=_init, initargs=(tok_path,)) as pool:
        for raw in sys.stdin:
            if not raw.strip():
                continue
            r = json.loads(raw)
            res = pool.map(_one, [(r["op"], q) for q in r["jobs"]], chunksize=1)
            out.write(json.dumps(res) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
