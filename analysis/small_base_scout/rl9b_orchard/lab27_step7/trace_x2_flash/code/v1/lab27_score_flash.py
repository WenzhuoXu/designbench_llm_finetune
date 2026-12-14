# lab27_score_flash.py = lab27_score.py (a660120a) + teacher_model / teacher_provider / teacher_request_model from the unit's API reply (12-14); nothing else changed.
"""lab27 step 1 scoring and deliverables (coordinator 12-10 10:25, point 3 and 4). CPU only; no solver call, no witness.

Every continuation (27B: run C/<sid>__g27_<j>.jsonl; cs3: C/<sid>__cs3_<k>.jsonl, the state's own stored episode as
sample 0, or the hzn1 sibling paths A+B m0 for hzn1 states) is cut at 6 counted calls / 12 decisions / episode end from
the state (decision index `upto`) and replayed without solves (Episode.from_log, resolve=False). Per decision:
  held state before / after and r_raw = stage 64's call_reward (impl_cap4v dopt_rl/reward.py, copied verbatim as
  lab27_reward.py: improve cells T3 linear gain / s_P, T4 log cost with a one-cent offset), c_abs = ep.calls after the
  call, w(c) = .3 + .7 (41 - c) / 40 (impl_cap4v harness_worker.call_weight), the printout = the last user turn of
  build_messages(ep after the decision, k_recent) (what the actor reads next), composition flags against the parent
  design (T3: mat, installed; T4: spreader = sheets, k = fills, components / sinks = placement).
Per continuation: U = sum r_raw (the end incumbent's utility over the state's), G_w = sum w r_raw, the end incumbent
objective. A state counts when both 27B samples and four cs3 samples are present. Win: a 27B continuation's U above
every cs3 sibling's U (strict); margin = best 27B U - best cs3 U.

  PYTHONPATH=<harness>:<lab27> $DOPT_PY lab27_score.py --states S --pool POOL --runs RUN1[,RUN2] \
      --tokenizer 9B_DIR --out OUTDIR [--workers N]
(hzn1 sibling paths come from the states file.)
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import statistics
from concurrent.futures import ProcessPoolExecutor

K_CALLS, K_DEC = 6, 12
INVALID = {"refused", "malformed", "unfinished"}
CAT = None


def w_call(c):
    return 0.3 + 0.7 * (41 - int(c)) / 40.0


def _load(path):
    from dopt.replay import read_log
    return [dict(r) for r in read_log(path)[0]]


def qstats(th, fc):
    if not th:
        return {"replies": 0}
    s = sorted(th)
    q = lambda p: s[min(len(s) - 1, int(p * len(s)))]
    return {"replies": len(s), "mean": sum(s) / len(s), "p25": q(.25), "median": statistics.median(s), "p75": q(.75),
            "forced_close": (sum(fc) / len(fc)) if fc else None}


def comp_flags(fam, d0, d1):
    if d0 is None or d1 is None:
        return None
    if fam == "T3":
        return {"material": d0.get("mat") != d1.get("mat"), "installed": d0.get("installed") != d1.get("installed")}
    return {"sheets": d0.get("spreader") != d1.get("spreader"), "fills": d0.get("k") != d1.get("k"),
            "placement": d0.get("components") != d1.get("components") or d0.get("sinks") != d1.get("sinks")}


def score_cont(job):
    """job: (sid, actor, sample, source, log_path, upto, family, s_P, keep_text)."""
    from dopt.context import build_messages, cfg_of
    from dopt.episode import Episode
    from dopt.families import make_env
    from lab27_reward import call_reward, held_state
    sid, actor, sample, source, path, upto, fam, s_P, keep_text = job
    recs = _load(path)
    env = make_env(fam)
    decs = [r for r in recs if r.get("type") == "decision"]
    designs = {}
    for r in recs:
        nd = r.get("node") if r.get("type") in ("supplied", "decision") else None
        if nd and nd.get("id") is not None:
            designs[nd["id"]] = nd.get("design")
    ep0, mism = Episode.from_log([dict(r) for r in recs], env, upto=upto, resolve=False)
    if mism:
        return {"sid": sid, "actor": actor, "sample": sample, "error": f"restore mismatch {mism[:2]}"}
    calls0, B = int(ep0.calls), int(ep0.B)
    h0 = held_state(ep0)
    direction = ep0.direction
    cell = f"{fam}|improve"
    k0 = int(cfg_of(ep0)["k_recent"])
    out_r, before, U, G = [], h0, 0.0, 0.0
    t, n_dec, why = upto, 0, None
    while True:
        if t >= len(decs):
            why = "log_end"
            break
        ep_b = ep0 if t == upto else ep_a
        if ep_b.calls - calls0 >= K_CALLS:
            why = "calls"
            break
        if n_dec >= K_DEC:
            why = "decisions"
            break
        if ep_b.done:
            why = "done"
            break
        r = decs[t]
        ep_a, mism = Episode.from_log([dict(x) for x in recs], env, upto=t + 1, resolve=False)
        if mism:
            why = f"mismatch {mism[:1]}"
            break
        after = held_state(ep_a)
        o = r.get("outcome") or {}
        kind = o.get("kind")
        rr, _u = call_reward(before, after, kind, direction, float(s_P), "improve", cell=cell)
        c_abs = int(ep_a.calls)
        charged = int(ep_a.calls) - int(ep_b.calls)
        wr = w_call(c_abs) * rr if rr else 0.0
        U += rr
        G += wr
        nd = r.get("node") or {}
        parent = o.get("parent", nd.get("parent"))
        flags = comp_flags(fam, designs.get(parent), nd.get("design")) if nd.get("design") is not None else None
        rep = r.get("reply") or {}
        row = {"t": t, "call": o.get("call"), "c_abs": c_abs, "charged": charged, "kind": kind,
               "valid": kind not in INVALID, "r_raw": rr, "w": w_call(c_abs), "w_r": wr,
               "incumbent_obj": (float(ep_a.incumbent().result.objective) if ep_a.incumbent() is not None else None),
               "objective": (nd.get("result") or {}).get("objective"),
               "feasible": (nd.get("result") or {}).get("feasible"), "parent": parent,
               "composition": flags, "action_text": o.get("action_text"), "reason": o.get("reason"),
               "think_tokens": rep.get("think_tokens"), "forced_close": rep.get("forced_close"),
               "think_end": rep.get("think_end"), "answer_tokens": rep.get("answer_tokens"),
               "seed": rep.get("seed")}
        if keep_text:
            msgs = build_messages(ep_a, k0)
            row.update({"reasoning": rep.get("reasoning"), "answer": rep.get("answer"), "shown": r.get("shown"),
                        "printout": msgs[-1]["content"] if msgs and msgs[-1].get("role") == "user" else None,
                        "k_used": (r.get("context") or {}).get("k_used")})
        out_r.append(row)
        before = after
        n_dec += 1
        t += 1
    inc_end = before.value if before.feasible else None
    return {"sid": sid, "actor": actor, "sample": sample, "source": source, "path": path, "upto": upto,
            "family": fam, "calls0": calls0, "remaining0": B - calls0, "calls_made": (ep_a.calls if n_dec else calls0)
            - calls0, "decisions": n_dec, "why": why, "inc_start": h0.value, "inc_end": inc_end, "U": U, "G_w": G,
            "direction": direction, "replies": out_r}


def _teacher(dec):
    """(model@provider, provider, requested model) of the API reply of one decision (flash_collect_t1c.py reply.api)."""
    a = (dec.get("reply") or {}).get("api") or {}
    if not a.get("model") or not a.get("provider"):
        raise SystemExit("reply without api.model / api.provider: not a flash_collect_t1c.py unit")
    return "%s@%s (OpenRouter)" % (a["model"], a["provider"]), a["provider"], a.get("requested_model")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    states = [json.loads(l) for l in open(a.states, encoding="utf-8") if l.strip()]
    S = {e["sid"]: e for e in states}
    runs = [r for r in a.runs.split(",") if r]
    jobs = []
    for e in states:
        sid, fam, up = e["sid"], e["family_id"], int(e["upto"])
        for j in (0, 1):
            p = next((os.path.join(r, "C", f"{sid}__g27_{j}.jsonl") for r in runs
                      if os.path.exists(os.path.join(r, "C", f"{sid}__g27_{j}.jsonl"))), None)
            if p:
                jobs.append((sid, "g27", j, "fresh", p, up, fam, e["s_P"], True))
        jobs.append((sid, "cs3", 0, "own_episode", os.path.join(a.pool, e["log"]), up, fam, e["s_P"], True))
        if e.get("hzn1"):
            for k, pth in enumerate(sorted(e["hzn1"]["paths"], key=lambda x: x["i"])[:3], start=1):
                jobs.append((sid, "cs3", k, f"hzn1_i{pth['i']}", pth["log"], up, fam, e["s_P"], True))
        else:
            for k in (1, 2, 3):
                p = next((os.path.join(r, "C", f"{sid}__cs3_{k}.jsonl") for r in runs
                          if os.path.exists(os.path.join(r, "C", f"{sid}__cs3_{k}.jsonl"))), None)
                if p:
                    jobs.append((sid, "cs3", k, "fresh", p, up, fam, e["s_P"], True))
    with ProcessPoolExecutor(a.workers) as ex:
        conts = list(ex.map(score_cont, jobs, chunksize=4))
    by = collections.defaultdict(dict)
    with open(os.path.join(a.out, "replies_g27.jsonl"), "w", encoding="utf-8", newline="\n") as fr, \
            open(os.path.join(a.out, "replies_cs3.jsonl"), "w", encoding="utf-8", newline="\n") as fr3, \
            open(os.path.join(a.out, "continuations.jsonl"), "w", encoding="utf-8", newline="\n") as fc:
        for c in conts:
            if c.get("error"):
                fc.write(json.dumps(c) + "\n")
                continue
            by[c["sid"]][(c["actor"], c["sample"])] = c
            for row in c["replies"]:
                (fr if c["actor"] == "g27" else fr3).write(json.dumps(
                    {"sid": c["sid"], "problem_id": S[c["sid"]]["problem_id"], "family": c["family"],
                     "actor": c["actor"], "sample": c["sample"], "source": c["source"], **row}) + "\n")
            slim = {k: v for k, v in c.items() if k != "replies"}
            slim["replies"] = [{k: v for k, v in r.items() if k not in ("reasoning", "answer", "shown", "printout")}
                               for r in c["replies"]]
            fc.write(json.dumps(slim) + "\n")
    # per state
    st_rows = []
    for sid, d in by.items():
        g = [d.get(("g27", j)) for j in (0, 1)]
        c = [d.get(("cs3", k)) for k in (0, 1, 2, 3)]
        if any(x is None for x in g + c):
            continue
        e = S[sid]
        bu = max(x["U"] for x in c)
        bg = max(x["G_w"] for x in c)
        wins = [j for j in (0, 1) if g[j]["U"] > bu + 1e-12]
        wins_w = [j for j in (0, 1) if g[j]["G_w"] > bg + 1e-12]
        inc0 = g[0]["inc_start"]
        ends_c = [x["inc_end"] for x in c if x["inc_end"] is not None]
        best_c_obj = (min(ends_c) if g[0]["direction"] == "min" else max(ends_c)) if ends_c else None
        st_rows.append({"sid": sid, "family": e["family_id"], "problem_id": e["problem_id"], "remaining0": e["remaining"],
                        "inc_start": inc0, "U_g27": [x["U"] for x in g], "U_cs3": [x["U"] for x in c],
                        "G_g27": [x["G_w"] for x in g], "G_cs3": [x["G_w"] for x in c],
                        "end_g27": [x["inc_end"] for x in g], "end_cs3": [x["inc_end"] for x in c],
                        "win": bool(wins), "win_samples": wins, "margin_U": (max(g[j]["U"] for j in wins) - bu) if wins else None,
                        "margin_rel_obj": (abs(min(g[j]["inc_end"] for j in wins) - best_c_obj) / abs(inc0)
                                           if wins and g[0]["direction"] == "min" and inc0 and best_c_obj is not None
                                           and all(g[j]["inc_end"] is not None for j in wins) else None),
                        "win_w": bool(wins_w), "margin_G": (max(g[j]["G_w"] for j in wins_w) - bg) if wins_w else None,
                        "any_gain_cs3": bu > 0, "any_gain_g27": max(x["U"] for x in g) > 0})
    with open(os.path.join(a.out, "states_scored.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for r in st_rows:
            f.write(json.dumps(r) + "\n")
    # rows: one per 27B reply of a winning continuation, student's training format (dopt/rows.py fields)
    from dopt.context import TEMPLATE_KWARGS, build_messages, render_ids
    from dopt.episode import Episode
    from dopt.families import make_env
    from dopt.llm import load_tokenizer
    tok = load_tokenizer(a.tokenizer)
    TEMPLATE_KWARGS.clear()
    TEMPLATE_KWARGS.update({"preserve_thinking": False})
    n_rows = 0
    win_think = collections.defaultdict(list)
    win_fc = collections.defaultdict(list)
    with open(os.path.join(a.out, "rows_g27_win.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for r in st_rows:
            for j in r["win_samples"]:
                c = by[r["sid"]][("g27", j)]
                recs = _load(c["path"])
                decs = [x for x in recs if x.get("type") == "decision"]
                env = make_env(r["family"])
                for row in c["replies"]:
                    win_think[r["family"]].append(row.get("think_tokens") or 0)
                    win_fc[r["family"]].append(bool(row.get("forced_close")))
                    ep_t, _m = Episode.from_log([dict(x) for x in recs], env, upto=row["t"], resolve=False)
                    k = int(row.get("k_used") if row.get("k_used") is not None else 3)
                    msgs = build_messages(ep_t, k)
                    reasoning = (row.get("reasoning") or "").strip()
                    content = (decs[row["t"]].get("shown") or "").strip()
                    comp = tok.encode(reasoning + "\n</think>\n\n" + content + "<|im_end|>", add_special_tokens=False)
                    p = recs[0]["problem"]
                    f.write(json.dumps({
                        "problem_id": p["problem_id"], "family": p["family"], "family_id": r["family"],
                        "split": p.get("split"), "group_id": p.get("group_id"), "episode_id": recs[0]["episode_id"],
                        "sid": r["sid"], "sample": j, "j": row["t"], "call": row["call"], "c_abs": row["c_abs"],
                        "phase": "improve", "remaining0": r["remaining0"], "teacher_model": _teacher(decs[row["t"]])[0],
                        "teacher_provider": _teacher(decs[row["t"]])[1],
                        "teacher_request_model": _teacher(decs[row["t"]])[2],
                        "kind": row["kind"], "valid": row["valid"], "forced_close": row["forced_close"],
                        "think_tokens": row["think_tokens"], "r_raw": row["r_raw"], "w_r": row["w_r"],
                        "composition": row["composition"], "printout": row.get("printout"),
                        "margin_U_state": r["margin_U"],
                        "chat_template_kwargs": dict(TEMPLATE_KWARGS),
                        "messages": msgs + [{"role": "assistant", "reasoning_content": reasoning, "content": content}],
                        "supervise": "token_ids", "prompt_ids": render_ids(tok, msgs), "completion_ids": comp,
                        "mask": [1.0] * len(comp), "domain": r["family"]}) + "\n")
                    n_rows += 1
    # summary
    def bins(x):
        return "6-10" if x <= 10 else "11-20" if x <= 20 else "21-30" if x <= 30 else "31-39"
    summ = {"states_complete": {}, "rows": n_rows}
    lines = ["| family | calls left | states | 27B ends above every cs3 sibling | median margin (U) | median margin "
             "(rel. objective) | win by G_w | cs3 any gain | 27B any gain |", "|---|---|---|---|---|---|---|---|---|"]
    for fam in ("T3", "T4"):
        R = [r for r in st_rows if r["family"] == fam]
        summ["states_complete"][fam] = len(R)
        for b in ("all", "6-10", "11-20", "21-30", "31-39"):
            Q = R if b == "all" else [r for r in R if bins(r["remaining0"]) == b]
            if not Q:
                continue
            W = [r for r in Q if r["win"]]
            mu = statistics.median([r["margin_U"] for r in W]) if W else None
            mr = [r["margin_rel_obj"] for r in W if r["margin_rel_obj"] is not None]
            lines.append(f"| {fam} | {b} | {len(Q)} | {len(W) / len(Q):.3f} ({len(W)}) | "
                         f"{'' if mu is None else f'{mu:.4f}'} | {'' if not mr else f'{statistics.median(mr):.4f}'} | "
                         f"{sum(r['win_w'] for r in Q) / len(Q):.3f} | {sum(r['any_gain_cs3'] for r in Q) / len(Q):.3f} | "
                         f"{sum(r['any_gain_g27'] for r in Q) / len(Q):.3f} |")
        summ[f"think_win_{fam}"] = qstats(win_think.get(fam) or [], win_fc.get(fam) or [])
        allf = [row for c in conts if not c.get("error") and c["actor"] == "g27" and c["family"] == fam
                for row in c["replies"]]
        summ[f"think_all_g27_{fam}"] = qstats([x.get("think_tokens") or 0 for x in allf],
                                              [bool(x.get("forced_close")) for x in allf])
    summ["states_incomplete"] = sorted(set(S) - {r["sid"] for r in st_rows})
    summ["continuation_errors"] = [{"sid": c["sid"], "actor": c["actor"], "sample": c["sample"], "error": c["error"]}
                                   for c in conts if c.get("error")]
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n\n" + json.dumps(summ, indent=1) + "\n")
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"table": lines, **summ}, f, indent=1)
    print("\n".join(lines))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
