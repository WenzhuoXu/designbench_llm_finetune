"""cs4_coll3.py PLAN OUT URLS_IMP URLS_FCR TOKENIZER CONC_IMP CONC_FCR NVAL (through cs4_env.sh: bundle python, harness_rs1 + impl_rev16): cs4's fresh 9B collection.

One session = the measured contract (harness_rs1 55159df: format v2, think 8000, answer cap 1024, k_recent 3, T 1.0, top-p .95, top-k 20,
presence penalty 1.5) continued on the plain prompt of a stored training state. It ends at its window, at the first raw-feasible design of a
repair start, or at its first turn that cannot be a row (think not closed by itself, answer cut, malformed, refused, revisit, no
convergence): every turn through hand-off has to pass, so nothing after such a turn could enter.
Groups of eight. An ordinary start gets one group. A chain state gets groups until two sessions reach the stored return (bar) of the same state
and horizon, at most 8. A cell stops at its share of the budget (cs4_plan.GROUPS groups).
Value of a session = its EARLIEST prefix that qualifies under the cell's installed valuer (mpr1_env._window: T4 class finishes, T1pub one-pass
operator, crossing value; T3 improve pkval.fcr1_t3_value; T3 / T1s repair: raw-feasible; T2pub: clean):
  repair   raw-feasible;  improve  G > 0 and D = 0;  chain state: in addition G >= bar is looked for on the later prefixes
OUT/sess/<vid>/g<g>s<s>.jsonl  the session log (messages of the stored prefix dropped); OUT/values.jsonl one line per session; OUT/STOP ends the
run after the sessions in flight; a rerun resumes.
"""
import collections
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import mpr1_env as E
from dopt.context import context_record, fit_messages
from dopt.episode import Episode
from dopt.families import make_env
from dopt.llm import LLMActor, decision_seed
from dopt.replay import read_log
from dopt_rl import pkval

SAMPLING = dict(answer_cap=1024, max_model_len=131072, temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5)
MODEL = {"imp1g17": "merged_imp1g17", "fcr1g17": "merged_fcr1g17"}
S = 8
MAXG = 8
GROUPS = 18 * 64 // 8
ACT = {}


def clean(r):
    """None when the decision can be a row, else why not."""
    o, p = r["outcome"], r["reply"]
    if p.get("think_end") != "closed":
        return "think " + str(p.get("think_end"))
    if p.get("finish_reason") != "stop":
        return "answer cut"
    return None if o["kind"] in ("solve", "archive") else o["kind"]


def session(a):
    v, g, s, out, urls, tk = a
    path = f"{out}/sess/{v['vid']}/g{g}s{s}.jsonl"
    try:
        w = v["writer"]
        if w not in ACT:
            ACT[w] = LLMActor(urls[w], w, E.HW.TOK, seed=0, actor_id=w, checkpoint=MODEL[w], keep_token_ids=True, retry_window_s=120.0, **SAMPLING)
        actor = ACT[w]
        recs = [dict(r) for r in read_log(v["log"])[0]]
        ep, mism = Episode.from_log(recs, make_env(recs[0]["problem"]["family"]), upto=int(v["upto"]), resolve=False, branch=True, actor=actor.meta, method="cs4")
        if mism:
            return {"vid": v["vid"], "g": g, "s": s, "why": "restore mismatch"}
        assert ep.problem["split"] == "train" and int(ep.think_budget) == 8000
        ep.episode_id = ep.header["episode_id"] = f"{v['problem_id']}__cs4_{w}__{v['vid']}_g{g}s{s}"
        for r in ep.records:
            if r.get("context"):
                r["context"] = {k: x for k, x in r["context"].items() if k != "messages"}
        c0, why, n, tok = ep.calls, None, 0, 0
        while not ep.done and ep.calls - c0 < v["window"]:
            msgs, k, m = fit_messages(ep, actor.count, actor.max_model_len, ep.think_budget, actor.answer_cap + len(actor.close_ids))
            rep = actor.reply(msgs, ep.think_budget, decision_seed(ep, 0))
            r = ep.step_reply(rep, context=context_record(msgs, k, m), actor=actor.meta)
            n, tok, why = n + 1, tok + rep["think_tokens"] + rep["answer_tokens"], clean(r)
            if why or (v["cell"].endswith("|repair") and ep.incumbent() is not None):
                break
        os.makedirs(os.path.dirname(path), exist_ok=True)
        ep.write(path + ".tmp")
        os.replace(path + ".tmp", path)
        return {"vid": v["vid"], "g": g, "s": s, "n": n, "tok": tok, "why": why, "feasible": ep.incumbent() is not None, "log": path}
    except Exception:                                                  # noqa: BLE001
        return {"vid": v["vid"], "g": g, "s": s, "error": traceback.format_exc()[-800:]}


def t3_value(v, log, upto1):
    ep = E._open(log, upto1)
    n0 = len(E._open(log, v["upto"]).nodes)
    inc = E._open(log, v["upto"]).incumbent()
    first = ep.records[v["upto"]]["node"]
    o = pkval.fcr1_t3_value(ep, n0, None if first is None else int(first["id"]), None if inc is None else int(inc.id), v["s_P"])
    if "error" in o:
        raise RuntimeError(o["error"])
    return {"G": float(o["Gp"]), "D": float(o["D"])}


def value(a):
    """The earliest qualifying prefix of a session, and the earliest that reaches the bar."""
    v, r = a
    out = {k: r.get(k) for k in ("vid", "g", "s", "n", "tok", "why", "log")}
    t0 = time.time()
    try:
        fam, ph = v["cell"].split("|")
        recs = [x for x in read_log(r["log"])[0] if x["type"] == "decision"]
        own = recs[v["upto"]:]
        good = own if not r["why"] else own[:-1]                       # the turns before the first bad one
        if fam == "T2pub":
            return {**out, "upto1": v["upto"] + 1 if good else None, "G": None, "D": 0.0}
        res, best = [], None
        for i, x in enumerate(good):
            nd = x.get("node")
            if nd is None or not nd["result"]["feasible"]:
                continue
            u1 = v["upto"] + i + 1
            if fam in ("T3", "T1s") and ph == "repair":
                w = {"G": 1.0, "D": 0.0}
            elif fam == "T3":
                w = t3_value(v, r["log"], u1)
            else:
                w = E._value({"log": r["log"], "upto0": v["upto"], "upto1": u1, "action": own[0]["outcome"].get("action_text")})
                if w.get("werr"):
                    raise RuntimeError(w["werr"])
            res.append({"upto1": u1, "G": w["G"], "D": w["D"]})
            if (w["G"] or 0) > 0 and abs(w["D"] or 0) <= 1e-12:
                if best is None:
                    best = res[-1]
                if v.get("bar") is None or w["G"] >= v["bar"] - 1e-9:
                    best = dict(res[-1], bar=v.get("bar") is not None)
                    break
        return {**out, **(best or {"upto1": None}), "all": res, "vs": round(time.time() - t0, 1)}
    except Exception:                                                  # noqa: BLE001
        return {**out, "upto1": None, "verr": traceback.format_exc()[-800:]}


def main():
    plan, out, u_imp, u_fcr, tk, c_imp, c_fcr, nval = sys.argv[1:9]
    urls, cap = {"imp1g17": u_imp, "fcr1g17": u_fcr}, {"imp1g17": int(c_imp), "fcr1g17": int(c_fcr)}
    os.makedirs(out + "/sess", exist_ok=True)
    V, by = {}, collections.defaultdict(list)
    for v in map(json.loads, open(plan)):
        V[v["vid"]] = v
        by[(v["cell"], v["kind"])].append(v["vid"])
    cells = sorted({c for c, _ in by})
    done = collections.defaultdict(dict)                                # vid -> (g, s) -> value record
    if os.path.exists(out + "/values.jsonl"):
        for l in open(out + "/values.jsonl"):
            if l.endswith("\n"):
                r = json.loads(l)
                done[r["vid"]][(r["g"], r["s"])] = r
    ng = collections.Counter()                                         # vid -> groups opened
    for vid, d in done.items():
        ng[vid] = max(g for g, _ in d) + 1
    used = collections.Counter()
    for vid, n in ng.items():
        used[V[vid]["cell"]] += n
    hits = lambda vid: sum(bool(r.get("bar")) for r in done[vid].values())   # noqa: E731
    ptr, turn = collections.Counter(), collections.Counter()
    jobs = {w: collections.deque() for w in MODEL}                      # one queue and a cap of sessions in flight per serving model
    for vid in list(ng):                                                # sessions missing from groups opened before a stop
        for g in range(ng[vid]):
            jobs[V[vid]["writer"]].extend((vid, g, s) for s in range(S) if (g, s) not in done[vid])
    again = {w: collections.deque(vid for vid in ng if V[vid]["writer"] == w and V[vid]["kind"] == "chain" and all((ng[vid] - 1, s) in done[vid] for s in range(S)) and hits(vid) < 2 and ng[vid] < MAXG) for w in MODEL}
    inflight_g = collections.Counter()
    for vid, g, _s in [x for q in jobs.values() for x in q]:
        inflight_g[(vid, g)] += 1

    def open_group(vid):
        g = ng[vid]
        ng[vid] += 1
        used[V[vid]["cell"]] += 1
        inflight_g[(vid, g)] = S
        jobs[V[vid]["writer"]].extend((vid, g, s) for s in range(S))

    def refill(w):
        """One group for the cell of writer w with the fewest groups so far."""
        while again[w]:
            vid = again[w].popleft()
            if used[V[vid]["cell"]] < GROUPS:
                open_group(vid)
                return True
        for c in sorted(cells, key=lambda c: (used[c], c)):
            if used[c] >= GROUPS or WR[c] != w:
                continue
            kinds = [k for k in ("chain", "ordinary") if (c, k) in by]
            for i in range(len(kinds)):
                k = kinds[(turn[c] + i) % len(kinds)]
                q = by[(c, k)]
                while ptr[(c, k)] < len(q) and ng[q[ptr[(c, k)]]]:
                    ptr[(c, k)] += 1
                if ptr[(c, k)] < len(q):
                    turn[c] += 1 + i
                    open_group(q[ptr[(c, k)]])
                    return True
        return False

    WR = {V[x[0]]["cell"]: V[x[0]]["writer"] for x in by.values()}
    E._init(tk)
    ctx = mp.get_context("fork")
    stat, t0, last = collections.Counter(), time.time(), 0
    f = open(out + "/values.jsonl", "a", encoding="utf-8")
    with ProcessPoolExecutor(sum(cap.values()), mp_context=ctx) as ex, ProcessPoolExecutor(int(nval), mp_context=ctx, initializer=os.nice, initargs=(10,)) as vx:
        run, val, err, stop = {}, {}, collections.Counter(), False
        while True:
            stop = stop or os.path.exists(out + "/STOP")
            for w in MODEL:
                while not stop and sum(V[x[0]]["writer"] == w for x in run.values()) < cap[w]:
                    if not jobs[w] and not refill(w):
                        break
                    vid, g, s = jobs[w].popleft()
                    run[ex.submit(session, (V[vid], g, s, out, urls, tk))] = (vid, g, s)
            if not run and not val:
                if stop or not (any(jobs.values()) or any(again.values())):
                    break
            for x in wait(list(run) + list(val), timeout=30, return_when=FIRST_COMPLETED)[0]:
                if x in run:
                    vid, g, s = run.pop(x)
                    r = x.result()
                    if "error" in r:
                        err[(vid, g, s)] += 1
                        stat["session errors"] += 1
                        print(time.strftime("%F %T"), vid, g, s, r["error"][-300:].replace("\n", " | "), flush=True)
                        if err[(vid, g, s)] < 3:
                            jobs[V[vid]["writer"]].append((vid, g, s))
                            continue
                        r["why"], r["log"] = "error", None
                    stat["sessions"] += 1
                    stat["tokens"] += r.get("tok") or 0
                    stat["turns"] += r.get("n") or 0
                    if r.get("log"):
                        val[vx.submit(value, (V[vid], r))] = (vid, g, s)
                        continue
                    o = {k: r.get(k) for k in ("vid", "g", "s", "why", "log")} | {"upto1": None}
                else:
                    vid, g, s = val.pop(x)
                    o = x.result()
                    if o.get("verr"):
                        stat["value errors"] += 1
                        print(time.strftime("%F %T"), "value", vid, g, s, o["verr"][-300:].replace("\n", " | "), flush=True)
                f.write(json.dumps(o) + "\n")
                f.flush()
                done[vid][(g, s)] = o
                stat["passed"] += o.get("upto1") is not None
                stat["bar"] += bool(o.get("bar"))
                inflight_g[(vid, g)] -= 1
                if inflight_g[(vid, g)] == 0 and V[vid]["kind"] == "chain" and g == ng[vid] - 1 and hits(vid) < 2 and ng[vid] < MAXG:
                    again[V[vid]["writer"]].append(vid)
            if time.time() - last > 120:
                last = time.time()
                p = {"time": time.strftime("%F %T"), "s": round(last - t0), "running": len(run), "valuing": len(val), "groups": dict(sorted(used.items())), **stat}
                with open(out + "/progress.jsonl", "a") as h:
                    h.write(json.dumps(p) + "\n")
    print("END" if not stop else "STOPPED", json.dumps(stat), json.dumps(used), flush=True)


if __name__ == "__main__":
    main()
