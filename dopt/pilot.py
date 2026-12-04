"""Cold-start teacher pilot (coordinator GO, 12-02): problem selection, parallel
teacher episodes under one global spend cap, effort calibration, report.

  python -m dopt.pilot select     --src DIR --out pilot/problems.jsonl
  python -m dopt.pilot teacher    --problems P --out pilot/teacher --effort high --workers 24
                                  [--problem-ids ...] [--max-new-calls 3] --cap 10 --ledger pilot/cost_ledger.tsv
  python -m dopt.pilot effort     --dirs pilot/effort --out pilot/effort_report.json
  python -m dopt.pilot report     --pilot pilot --out pilot/report

Teacher episodes checkpoint their log after every decision (<episode>.partial)
and resume from it (Episode.from_log with logged results, no solver calls),
so a killed or capped job continues where it stopped. Spend: every draw's
OpenRouter cost is added to one shared counter and appended to the cost
ledger; a worker stops (episode failed: 'cost cap') once the counter reaches
the cap, including spend recorded by earlier jobs in the same ledger.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Optional

from .context import MAX_MODEL_LEN

TEACHER_MODEL_DEFAULT = "deepseek/deepseek-v4.1-flash-1017"


# ── selection ───────────────────────────────────────────────────────────

def family_of_safe(p: dict) -> str:
    from .families import family_of
    return family_of(p.get("family", ""))


def sub_type(p: dict) -> str:
    """Problem sub-type for selection: an explicit field, else the second part of
    a 'family/type/...' group id (T3 bridge/cantilever/tower), else T1 amp vs ldo
    from the problem id, else the source name."""
    for k in ("sub_type", "subtype", "problem_type"):
        if p.get(k):
            return str(p[k])
    g = str(p.get("group_id") or "")
    parts = [x for x in g.replace(":", "/").split("/") if x]
    if len(parts) >= 3:                       # e.g. T3/bridge/nbay4
        return parts[1]
    pid = p["problem_id"].lower()
    if "ldo" in pid or "ldo" in g.lower():    # T1 amp vs ldo
        return "ldo"
    if family_of_safe(p) == "T1":
        return "amp"
    s = p.get("source")
    return str(s.get("name") if isinstance(s, dict) else s)


def _round_robin_pick(probs: List[dict], n: int) -> List[dict]:
    """Round-robin over sub-type, then over group, in sha256(problem_id) order (format v2 #9)."""
    import hashlib
    h = lambda s: hashlib.sha256(str(s).encode()).hexdigest()
    by_t: Dict[str, Dict[str, List[dict]]] = defaultdict(lambda: defaultdict(list))
    for p in sorted(probs, key=lambda p: h(p["problem_id"])):
        by_t[sub_type(p)][str(p.get("group_id") or p["problem_id"])].append(p)
    streams = []
    for t in sorted(by_t, key=h):
        groups = [list(v) for _g, v in sorted(by_t[t].items(), key=lambda kv: h(kv[0]))]
        s = []
        while any(groups):
            for g in groups:
                if g:
                    s.append(g.pop(0))
        streams.append(s)
    out = []
    while any(streams) and len(out) < n:
        for s in streams:
            if s and len(out) < n:
                out.append(s.pop(0))
    return out


def pick_groups_first(probs: List[dict], n: int) -> List[dict]:
    """n problems, every group once before any group repeats (coordinator 12-03 10:10). Groups are ordered
    by interleaving sub-types (sha256 order within each), problems within a group by sha256(problem_id)."""
    import hashlib
    h = lambda s: hashlib.sha256(str(s).encode()).hexdigest()
    by_t: Dict[str, Dict[str, List[dict]]] = defaultdict(lambda: defaultdict(list))
    for p in sorted(probs, key=lambda p: h(p["problem_id"])):
        by_t[sub_type(p)][str(p.get("group_id") or p["problem_id"])].append(p)
    per_t = [[list(v) for _g, v in sorted(by_t[t].items(), key=lambda kv: h(kv[0]))] for t in sorted(by_t, key=h)]
    groups = []
    while any(per_t):
        for gs in per_t:
            if gs:
                groups.append(gs.pop(0))
    out = []
    while any(groups) and len(out) < n:
        for g in groups:
            if g and len(out) < n:
                out.append(g.pop(0))
    return out


def pick_train(problems: str, out: str, n_repair: int, n_headroom: int, exclude: Optional[str] = None):
    """Train problems for a base-on-train stage: n_repair repair and n_headroom headroom starts, groups first."""
    ex = set(open(exclude, encoding="utf-8").read().split()) if exclude and os.path.exists(exclude) else set()
    probs = [json.loads(l) for l in open(problems, encoding="utf-8") if l.strip()]
    probs = [p for p in probs if p.get("split", "train") == "train" and p["problem_id"] not in ex]
    rows = []
    for kind, n in (("repair", n_repair), ("headroom", n_headroom)):
        pick = pick_groups_first([p for p in probs if p.get("start") == kind], n)
        if len(pick) < n:
            raise SystemExit(f"{problems}: only {len(pick)} {kind} starts")
        rows += pick
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    groups = lambda k: len({str(r.get("group_id") or r["problem_id"]) for r in rows if r.get("start") == k})
    print(json.dumps({"selected": len(rows), "starts": _count(rows, "start"), "groups_repair": groups("repair"),
                      "groups_headroom": groups("headroom"),
                      "groups_available": {k: len({str(p.get("group_id") or p["problem_id"]) for p in probs
                                                   if p.get("start") == k}) for k in ("repair", "headroom")}}))


def select(src: str, out: str, n_repair: int = 5, n_headroom: int = 5, think_budget: int = 8000):
    rows = []
    for fam_file in sorted(glob.glob(os.path.join(src, "*", "problems.jsonl"))):
        probs = [json.loads(l) for l in open(fam_file, encoding="utf-8") if l.strip()]
        probs = [p for p in probs if p.get("split") == "train"]          # teacher episodes: train only
        for kind, n in (("repair", n_repair), ("headroom", n_headroom)):
            pick = _round_robin_pick([p for p in probs if p.get("start") == kind], n)
            if len(pick) < n:
                raise SystemExit(f"{fam_file}: only {len(pick)} {kind} starts")
            for p in pick:
                if int(p["think_budget_tokens"]) != think_budget:
                    p["think_budget_override_from"] = p["think_budget_tokens"]
                    p["think_budget_tokens"] = think_budget
                rows.append(p)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({"selected": len(rows), "per_family": _count(rows, "family"),
                      "starts": _count(rows, "start")}))


def _count(rows, k):
    c = defaultdict(int)
    for r in rows:
        c[r.get(k)] += 1
    return dict(c)


# ── teacher episodes in parallel ────────────────────────────────────────

_TOK = None


def _tok(path):
    global _TOK
    if _TOK is None:
        from .llm import load_tokenizer
        _TOK = load_tokenizer(path)
    return _TOK


def _ep_path(out, method, pid, seed):
    d = os.path.join(out, method)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{pid}__s{seed}.jsonl")


def _done(path) -> bool:
    if not os.path.exists(path):
        return False
    with open(path, "rb") as f:
        f.seek(max(0, os.path.getsize(path) - 65536))
        last = f.read().decode(errors="replace").strip().splitlines()[-1]
    foot = json.loads(last)
    return foot.get("type") == "footer" and not foot.get("failed")


KEY_URL = "https://openrouter.ai/api/v1/key"
DECISIONS_PER_EPISODE = 41      # B 40 calls plus about one free revisit (v4 Flash T2: 2,001 decisions / 50 episodes)


def key_usage(key_file: str) -> Optional[float]:
    """Dollar usage of the OpenRouter key (GET /key). The key is read from key_file only and sent in the
    Authorization header; it is never printed, logged or stored."""
    import urllib.request
    if "openai" in os.path.basename(key_file).lower():     # an OpenAI key is never sent to OpenRouter
        return None
    try:
        with open(os.path.expanduser(key_file), encoding="utf-8") as f:
            h = {"Authorization": "Bearer " + f.read().strip()}
        with urllib.request.urlopen(urllib.request.Request(KEY_URL, headers=h), timeout=30) as r:
            return float(json.loads(r.read())["data"]["usage"])
    except Exception:
        return None


def _hold_file(cfg) -> Optional[str]:
    """<ledger>.hold present: no paid calls against that ledger (12-03: the Flash bulk ledger's top-ups)."""
    hf = cfg["ledger"] + ".hold"
    return hf if os.path.exists(hf) else None


def _reserve(cfg, spent, lock, st) -> Optional[str]:
    """Checked before every teacher call. None: go (one in-flight slot reserved); else why the episode stops.
    Stops at the run's spend cap (projected: spend + in-flight calls at the mean cost per decision), at the
    key's total usage stop (/key, refreshed every 60 s, plus this run's spend since the read), on a hold
    file, and once the model has shown it returns no reasoning text."""
    hf = _hold_file(cfg)
    if hf:
        return f"held ({hf})"
    if spent.value >= cfg["cap"]:
        return f"cost cap ${cfg['cap']} reached"
    if st is None:
        return None
    with lock:
        if st["noreason"]:
            return "stopped: the model returned no reasoning text"
        if cfg.get("api", "openrouter") == "openrouter":        # the OpenRouter key's total usage (/key)
            now = time.time()
            if now - st["key_t"] > 60.0:
                u = key_usage(cfg["key_file"])
                if u is not None:
                    st["key_usage"], st["key_spent"], st["key_t"] = u, spent.value, now
            est = st["key_usage"] + (spent.value - st["key_spent"])
            if est >= cfg["key_stop"]:
                return f"key usage ${est:.2f} reached the stop ${cfg['key_stop']}"
        c = st["spent_run"] / st["n_dec"] if st["n_dec"] else 0.0
        fam_c = [st["cost_" + f] / st["n_" + f] for f in ("T1", "T2", "T3", "T4") if st.get("n_" + f)]
        c = max([c] + fam_c)                      # mixed families: the dearest family's mean per decision
        if spent.value + (st["inflight"] + 1) * c > cfg["cap"]:
            return f"cost cap ${cfg['cap']} reached (projected with {st['inflight']} calls in flight)"
        st["inflight"] = st["inflight"] + 1
    return None


def _after_feasible(ep) -> int:
    """Decisions recorded after the one that first gave a held feasible design, for an episode whose
    supplied designs are all infeasible (-1 while none is held; -1 for a start that is already feasible)."""
    if any(n.source == "supplied" and n.result.feasible for n in ep.nodes):
        return -1
    for i, r in enumerate(ep.records):
        if r.get("incumbent") is not None:
            return len(ep.records) - (i + 1)
    return -1


def teacher_worker(job: dict, spent, lock, st=None, prog=None) -> dict:
    from .episode import Episode
    from .families import make_env
    from .replay import read_log
    from .score import episode_score
    from .teacher import TeacherActor
    from .context import context_record, fit_messages
    p, seed, cfg = job["problem"], job["seed"], job["cfg"]
    path = _ep_path(cfg["out"], cfg["method"], p["problem_id"], seed)
    if _done(path):
        return {"path": path, "skipped": True}
    tok = _tok(cfg["tokenizer"])
    from .families import family_of
    effort = cfg["effort"]
    if isinstance(effort, dict):                      # per-family effort (format v2 #8)
        effort = effort.get(family_of(p["family"])) or effort.get("*")
        if not effort:
            raise SystemExit(f"no effort level for family {p['family']}")
    teacher = TeacherActor(tok, key_file=cfg["key_file"], model=cfg.get("model") or TEACHER_MODEL_DEFAULT,
                           provider=cfg["provider"], effort=effort,
                           max_tokens=cfg["max_tokens"], answer_cap=cfg["answer_cap"],
                           max_model_len=cfg["max_model_len"], eval_only=bool(cfg.get("eval_only")),
                           api=cfg.get("api", "openrouter"),
                           **({"temperature": None, "top_p": None} if cfg.get("sampling") == "endpoint" else {}))
    env = make_env(p["family"])
    partial = path + ".partial"
    ep, resumed = None, False
    if os.path.exists(partial):
        try:
            recs = read_log(partial)[0]
            ep, mism = Episode.from_log(recs, env, resolve=False)
            resumed = not mism
            if mism:
                ep = None
        except Exception:
            ep = None
    saf = job.get("stop_after_feasible")      # 12-04 repair-phase set: end m decisions after feasibility
    if ep is None:
        meta = dict(teacher.meta)
        if saf is not None:
            meta["stop_after_feasible"] = int(saf)
        if cfg.get("overflow_ends"):
            meta["overflow_ends"] = True
        ep = Episode(p, env, method=cfg["method"], actor=meta, seed=seed,
                     context_cfg={"k_recent": cfg["k_recent"]}, think_budget=cfg.get("think_budget"),
                     episode_id=f"{p['problem_id']}__{cfg['method']}__s{seed}")
    start_calls = ep.calls if cfg.get("max_new_calls") else 0
    try:
        while not ep.done:
            if cfg.get("max_new_calls") and len(ep.records) >= cfg["max_new_calls"]:
                break
            if saf is not None and _after_feasible(ep) >= int(saf):
                break
            msgs, k, n = fit_messages(ep, teacher.count, teacher.max_model_len, ep.think_budget, teacher.fit_cap)
            if n is not None and n + ep.think_budget + teacher.fit_cap > teacher.max_model_len:
                if cfg.get("overflow_ends"):     # 12-04: the episode ends here (kept), the rows so far all fit
                    break
                ep.fail(f"ContextOverflow: prompt {n} tokens at k=0 > max_model_len {teacher.max_model_len}")
                break
            ctx = context_record(msgs, k, n)
            why = _reserve(cfg, spent, lock, st)
            if why:
                ep.fail(why)
                break
            try:
                rep = teacher.reply(msgs, ep)
            except Exception as e:      # endpoint failures: the episode fails, nothing is charged
                if st is not None:
                    with lock:
                        st["inflight"] = st["inflight"] - 1
                ep.fail(f"{type(e).__name__}: {str(e)[:500]}")
                break
            c = float(rep.get("cost") or 0.0)
            with lock:
                spent.value += c
                if st is not None:
                    st["inflight"] = st["inflight"] - 1
                    st["spent_run"] = st["spent_run"] + c
                    st["n_dec"] = st["n_dec"] + 1
                    fk = family_of(p["family"])
                    st["cost_" + fk] = st.get("cost_" + fk, 0.0) + c
                    st["n_" + fk] = st.get("n_" + fk, 0) + 1
                with open(cfg["ledger"], "a", encoding="utf-8") as f:
                    f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')}\t{ep.episode_id}\t{len(ep.records)}\t"
                            f"{len(rep['draws'])}\t{c:.6f}\n")
            ep.step_reply(rep, context=ctx, actor=teacher.meta)
            ep.write(partial)
            if prog is not None:
                prog[ep.episode_id] = len(ep.records)
            if st is not None and not st["gate_done"]:       # the run's first decision (teacher selection)
                if not any((d.get("reasoning") or "").strip() for d in rep["draws"]):
                    types = sorted({t for d in rep["draws"] for t in (d.get("reasoning_types") or [])})
                    st["noreason"] = f"{ep.episode_id}: no reasoning text in {len(rep['draws'])} draws " \
                                     f"(reasoning block types {types}; providers " \
                                     f"{sorted({str(d.get('provider')) for d in rep['draws']})})"
                    ep.fail("no reasoning text from the model")
                st["gate_done"] = True
                if ep.failed:
                    break
    except Exception:
        ep.fail("harness exception: " + traceback.format_exc()[-1500:])
    sc = None if ep.failed else episode_score(ep.log_records())
    ep.write(path + ".tmp", score=sc)
    os.replace(path + ".tmp", path)
    if not ep.failed and os.path.exists(partial):
        os.remove(partial)
    return {"path": path, "resumed": resumed, "failed": ep.failed, "decisions": len(ep.records),
            "calls": ep.calls, "S_B": None if sc is None else round(sc["S_B"], 4),
            "spent_total": round(spent.value, 4)}


def ledger_total(path: str) -> float:
    if not os.path.exists(path):
        return 0.0
    tot = 0.0
    for line in open(path, encoding="utf-8"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) >= 5:
            try:
                tot += float(parts[4])
            except ValueError:
                pass
    return tot


def parse_effort(spec: str):
    """'low' -> one level; 'max,high,low' -> calibration levels; 'T1=high,T2=high,T3=low,T4=low'
    -> one per-family mapping (format v2 #8)."""
    if "=" in spec:
        return [{k.strip(): v.strip() for k, v in (x.split("=", 1) for x in spec.split(",") if x.strip())}]
    return spec.split(",")


def _admit(ex, jobs, spent, lock, st, prog, a):
    """Teacher selection: a gate decision first (reasoning check, first cost), then episodes are admitted
    while the run's spend plus the projected cost of the running and the next episode stays within the
    cap (mean cost per decision x remaining decisions x margin), so the cap buys finished episodes.
    Costs are per family (12-03 A3, families mixed in one run): the first episode of a family runs alone
    until its first decision is priced; an episode that does not fit waits (a cheaper one may still start);
    admission closes when nothing runs and nothing fits."""
    from .families import family_of
    D = DECISIONS_PER_EPISODE
    eid = lambda j: f"{j['problem']['problem_id']}__{j['cfg']['method']}__s{j['seed']}"
    fam = lambda j: family_of(j["problem"]["family"])
    pending = [j for j in jobs if not _done(_ep_path(j["cfg"]["out"], j["cfg"]["method"],
                                                     j["problem"]["problem_id"], j["seed"]))]
    running = {}

    def reap():
        for f in [f for f in running if f.done()]:
            try:
                print(json.dumps(f.result()), flush=True)
            except Exception:
                print("ERROR", traceback.format_exc(), flush=True)
            del running[f]

    if a.require_reasoning and pending:
        j = pending.pop(0)
        f = ex.submit(teacher_worker, j, spent, lock, st, prog)
        running[f] = (eid(j), fam(j))
        while not st["gate_done"] and not f.done():
            time.sleep(5)
        if not st["gate_done"]:                  # the gate episode ended before a decision (endpoint error)
            reap()
            print(json.dumps({"gate": "no decision; nothing else started"}), flush=True)
            pending = []
        elif st["noreason"]:
            with open(os.path.join(a.out, "NO_REASONING"), "w", encoding="utf-8") as fh:
                fh.write(st["noreason"] + "\n")
            print(json.dumps({"no_reasoning": st["noreason"]}), flush=True)
            pending = []
        else:
            print(json.dumps({"gate": "reasoning text present", "first_decision_cost": round(st["spent_run"], 6)}),
                  flush=True)
    closed, waiting_note = False, None
    while running or (pending and not closed):
        reap()
        if st["noreason"] or os.path.exists(a.ledger + ".hold") or spent.value >= a.cap:
            closed = True
        if pending and not closed and not a.admission:
            while pending and len(running) < a.workers:
                j = pending.pop(0)
                running[ex.submit(teacher_worker, j, spent, lock, st, prog)] = (eid(j), fam(j))
        elif pending and not closed:
            known = {f: st["cost_" + f] / st["n_" + f] for f in ("T1", "T2", "T3", "T4") if st.get("n_" + f)}
            cmax = max(known.values()) if known else 0.0
            rem = sum(max(0, D - prog.get(e, 0)) * known.get(rf, cmax) for e, rf in running.values())
            started, blocked = 0, []
            for j in list(pending):
                if len(running) >= a.workers:
                    break
                f = fam(j)
                if f not in known:
                    if any(rf == f for _e, rf in running.values()):
                        continue                 # its family's first decision is not priced yet
                    add = 0.0                    # the family's first episode (its cost estimate)
                else:
                    add = D * known[f]
                proj = spent.value + (rem + add) * a.admission_margin
                if proj > a.cap:
                    blocked.append({"episode": eid(j), "projected": round(proj, 4)})
                    continue
                pending.remove(j)
                running[ex.submit(teacher_worker, j, spent, lock, st, prog)] = (eid(j), f)
                rem += add
                started += 1
            note = json.dumps({"admission_waiting": [b["episode"] for b in blocked], "spent": round(spent.value, 4),
                               "cost_per_decision": {k: round(v, 6) for k, v in known.items()}, "cap": a.cap,
                               "running": len(running)}) if blocked else None
            if note and note != waiting_note:
                print(note, flush=True)
            waiting_note = note
            if not running and not started and pending:
                closed = True
                print(json.dumps({"admission_closed": True, "spent": round(spent.value, 4),
                                  "cost_per_decision": {k: round(v, 6) for k, v in known.items()},
                                  "cap": a.cap, "not_started": [eid(j) for j in pending]}), flush=True)
        time.sleep(10)
    reap()


def run_teacher(a):
    from multiprocessing import Manager
    from .fmt import require_format_v2
    require_format_v2()
    hold = a.ledger + ".hold"
    if os.path.exists(hold):
        print(json.dumps({"held": hold, "jobs": 0, "note": "no paid calls against this ledger"}), flush=True)
        return
    if a.api == "openai":
        u0 = 0.0                                   # no OpenRouter key involved; the run's cap is the limit
    else:
        u0 = key_usage(a.key_file)
        if u0 is None:
            raise SystemExit("OpenRouter /key usage unreadable: no paid calls")
    if a.api == "openrouter" and u0 >= a.key_stop:
        print(json.dumps({"key_usage": round(u0, 4), "key_stop": a.key_stop, "jobs": 0}), flush=True)
        return
    probs = [json.loads(l) for pf in a.problems.split(",") if pf.strip()
             for l in open(pf.strip(), encoding="utf-8") if l.strip()]
    if a.problem_ids:
        keep = set(a.problem_ids.split(","))
        probs = [p for p in probs if p["problem_id"] in keep]
    probs = [p for p in probs if p.get("split", "train") == "train"]     # teacher episodes: train only
    plan = None
    if a.plan:                       # 12-04 Flash 9B set: one (problem_id, seed) per line, admitted in file order
        by_id = {p["problem_id"]: p for p in probs}
        plan = []
        for line in open(a.plan, encoding="utf-8"):
            if not line.strip() or line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            pid, sd = cols[0], int(cols[1])
            saf = int(cols[2]) if len(cols) > 2 and cols[2].strip() else None
            if pid not in by_id:
                raise SystemExit(f"plan: {pid} is not a train problem of --problems")
            plan.append((by_id[pid], sd, saf))
    base = {"method": a.method, "tokenizer": a.tokenizer, "key_file": a.key_file, "model": a.model,
            "provider": a.provider, "max_tokens": a.max_tokens, "answer_cap": a.answer_cap,
            "max_model_len": a.max_model_len, "k_recent": a.k_recent, "think_budget": a.think_budget,
            "max_new_calls": a.max_new_calls, "cap": a.cap, "ledger": a.ledger, "key_stop": a.key_stop,
            "eval_only": a.eval_only, "sampling": a.sampling, "api": a.api, "overflow_ends": a.overflow_ends}
    levels = parse_effort(a.effort)
    # several levels (calibration): one sub-directory per level, all in one process pool
    cfgs = [dict(base, effort=lv, out=os.path.join(a.out, lv) if len(levels) > 1 else a.out) for lv in levels]
    os.makedirs(os.path.dirname(a.ledger) or ".", exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    with Manager() as mgr:
        spent = mgr.Value("d", ledger_total(a.ledger))
        lock = mgr.Lock()
        st = mgr.dict(key_usage=u0, key_spent=spent.value, key_t=time.time(), inflight=0, spent_run=0.0,
                      n_dec=0, noreason="", gate_done=not a.require_reasoning)
        prog = mgr.dict()
        if plan is not None:
            jobs = [{"problem": p, "seed": s, "cfg": c, "stop_after_feasible": saf} for c in cfgs for p, s, saf in plan]
        else:
            jobs = [{"problem": p, "seed": s, "cfg": c} for c in cfgs for p in probs for s in range(a.seeds)]
        print(json.dumps({"jobs": len(jobs), "model": a.model, "provider": a.provider, "effort": levels,
                          "already_spent": round(spent.value, 4), "cap": a.cap, "key_usage": round(u0, 4),
                          "key_stop": a.key_stop, "admission": a.admission,
                          "require_reasoning": a.require_reasoning, "eval_only": a.eval_only,
                          "sampling": a.sampling, "api": a.api}), flush=True)
        with ProcessPoolExecutor(a.workers) as ex:
            if a.admission or a.require_reasoning:
                _admit(ex, jobs, spent, lock, st, prog, a)
            else:
                futs = [ex.submit(teacher_worker, j, spent, lock, st, prog) for j in jobs]
                for f in as_completed(futs):
                    try:
                        print(json.dumps(f.result()), flush=True)
                    except Exception:
                        print("ERROR", traceback.format_exc(), flush=True)
        print(json.dumps({"spent_total": round(spent.value, 4), "spent_run": round(st["spent_run"], 4),
                          "decisions_run": st["n_dec"],
                          "key_usage_end": key_usage(a.key_file) if a.api == "openrouter" else None}), flush=True)


# ── effort calibration ──────────────────────────────────────────────────

def _q(xs: List[float], q: float) -> Optional[float]:
    if not xs:
        return None
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return xs[i]


def _quant(xs):
    return {"n": len(xs), "p10": _q(xs, .1), "p50": _q(xs, .5), "p90": _q(xs, .9), "max": max(xs) if xs else None}


def first_draws(ep_dir: str):
    """(family, first draw) for every teacher decision under ep_dir."""
    from .replay import read_log
    out = []
    for path in sorted(glob.glob(os.path.join(ep_dir, "*", "*.jsonl"))):
        for recs in read_log(path):
            fam = recs[0]["family"]
            for r in recs:
                if r["type"] == "decision" and r.get("reply") and r["reply"].get("draws"):
                    out.append((fam, r["reply"]["draws"], r))
    return out


def effort_report(root: str, budget: int = 8000, answer_cap: int = 1024,
                  order=("max", "xhigh", "high", "low")) -> dict:
    """Fit = finish stop, thinking within the budget AND answer within the cap
    (coldstart_format_v1 §121 item 2). The level is chosen per family (format v2
    #8): the highest level with >= 90% fit, else the best-fitting level."""
    rep = {"budget": budget, "answer_cap": answer_cap, "levels": {},
           "rule": ">= 90% of first draws fit (finish stop, Qwen ids of reasoning+'\\n</think>' <= budget, "
                   "Qwen ids of content+'<|im_end|>' <= answer cap), per family; fallback: best-fitting level"}
    from .families import family_of
    for lvl_dir in sorted(glob.glob(os.path.join(root, "*"))):
        lvl = os.path.basename(lvl_dir)
        fd = first_draws(lvl_dir)
        if not fd:
            continue
        fam = defaultdict(list)
        fits = defaultdict(list)
        for f, draws, _r in fd:
            f = family_of(f)
            d0 = draws[0]
            if d0.get("think_qwen_tokens") is not None:
                fam[f].append(d0["think_qwen_tokens"])
            ok = (d0.get("finish_reason") == "stop" and (d0.get("think_qwen_tokens") or 10 ** 9) <= budget
                  and (d0.get("answer_qwen_tokens") or 10 ** 9) <= answer_cap)
            fits[f].append(ok)
        allfit = [x for v in fits.values() for x in v]
        rep["levels"][lvl] = {
            "first_draws": len(allfit), "fit_rate": sum(allfit) / len(allfit) if allfit else None,
            "per_family": {f: {"fit_rate": sum(fits[f]) / len(fits[f]), "n": len(fits[f]),
                               "think_qwen": _quant(fam[f])} for f in sorted(fits)},
            "think_qwen_all": _quant([x for v in fam.values() for x in v])}
    chosen = None
    for lvl in order:
        L = rep["levels"].get(lvl)
        if L and L["fit_rate"] is not None and L["fit_rate"] >= 0.9:
            chosen = lvl
            break
    rep["chosen_pooled"] = chosen
    per_family = {}
    fams = sorted({f for L in rep["levels"].values() for f in L["per_family"]})
    for f in fams:
        pick = None
        for lvl in order:
            L = rep["levels"].get(lvl, {}).get("per_family", {}).get(f)
            if L and L["fit_rate"] >= 0.9:
                pick = lvl
                break
        if pick is None:          # none reaches 0.90: the best-fitting level
            cands = [(rep["levels"][lvl]["per_family"][f]["fit_rate"], -order.index(lvl), lvl)
                     for lvl in order if f in rep["levels"].get(lvl, {}).get("per_family", {})]
            pick = max(cands)[2] if cands else None
        per_family[f] = pick
    rep["chosen_per_family"] = per_family
    rep["effort_arg"] = ",".join(f"{f}={v}" for f, v in per_family.items() if v)
    return rep


# ── report ──────────────────────────────────────────────────────────────

GATES = ("uniform", "greedy", "phi_select", "evo")


def report(pilot: str, out: str, teacher_method: str = "teacher_dsv41f"):
    from .replay import read_log
    from .score import aggregate
    rows, meta = [], defaultdict(lambda: {"episodes": 0, "failed": 0, "wall_s": 0.0})
    acc = defaultdict(lambda: {"decisions": 0, "accepted": 0, "eligible": 0, "draws": 0, "redraws": 0,
                               "format_refusals": 0, "think_first": [], "think_all": []})
    for path in sorted(glob.glob(os.path.join(pilot, "teacher", "*", "*.jsonl")) +
                       glob.glob(os.path.join(pilot, "comparators", "*", "*.jsonl"))):
        for recs in read_log(path):
            h, foot = recs[0], recs[-1]
            fam = h["family"]
            failed = foot.get("failed") if foot["type"] == "footer" else "no footer"
            rows.append({"method": h["method"], "family": fam, "problem_id": h["problem_id"],
                         "score": None if failed else foot["score"],
                         "witnesses": h["problem"].get("witnesses_private"),
                         "solver_s": foot.get("solver_s") if foot["type"] == "footer" else None,
                         "wall_s": foot.get("wall_s") if foot["type"] == "footer" else None})
            meta[h["method"]].setdefault("actor", {k: h["actor"].get(k) for k in ("kind", "params", "provenance",
                                                                                   "actor_id", "request_params")
                                                   if k in (h.get("actor") or {})})
            m = meta[h["method"]]
            m["episodes"] += 1
            m["failed"] += bool(failed)
            m["wall_s"] += foot.get("wall_s", 0.0) if foot["type"] == "footer" else 0.0
            if h["method"] == teacher_method:
                a = acc[fam]
                eff = (((h.get("actor") or {}).get("request_params") or {}).get("reasoning") or {}).get("effort")
                a.setdefault("effort", set()).add(eff)
                for r in recs:
                    if r["type"] != "decision" or not r.get("reply"):
                        continue
                    a["decisions"] += 1
                    a["accepted"] += bool(r.get("accepted"))
                    a["eligible"] += bool(r.get("eligible"))
                    ds = r["reply"].get("draws") or []
                    a["draws"] += len(ds)
                    a["redraws"] += max(0, len(ds) - 1)
                    a["format_refusals"] += r["outcome"]["kind"] == "malformed"
                    if ds and ds[0].get("think_qwen_tokens") is not None:
                        a["think_first"].append(ds[0]["think_qwen_tokens"])
                    a["think_all"] += [d["think_qwen_tokens"] for d in ds if d.get("think_qwen_tokens") is not None]
    agg = aggregate(rows)
    fams = sorted({r["family"] for r in rows})
    table = []
    for f in fams:
        line = {"family": f}
        for m, v in agg.items():
            fs = v["families"].get(f)
            if fs:
                line[m] = {k: fs.get(k) for k in ("S_20", "S_B", "feasible_rate_20", "feasible_rate_B", "n_episodes",
                                                  "objective_20_over_ordinary_median",
                                                  "objective_B_over_ordinary_median")}
        gates = {m: line[m] for m in GATES if m in line}
        if gates:
            bg20 = max(gates, key=lambda m: gates[m]["S_20"])
            bgB = max(gates, key=lambda m: gates[m]["S_B"])
            line["best_gate_S_20"] = {"method": bg20, "S_20": gates[bg20]["S_20"]}
            line["best_gate_S_B"] = {"method": bgB, "S_B": gates[bgB]["S_B"]}
            if teacher_method in line:
                line["teacher_minus_best_gate"] = {
                    "S_20": line[teacher_method]["S_20"] - gates[bg20]["S_20"],
                    "S_B": line[teacher_method]["S_B"] - gates[bgB]["S_B"]}
        table.append(line)
    teacher_stats = {}
    for f, a in sorted(acc.items()):
        teacher_stats[f] = {k: a[k] for k in ("decisions", "accepted", "eligible", "draws", "redraws",
                                               "format_refusals")}
        teacher_stats[f]["accepted_rate"] = a["accepted"] / a["decisions"] if a["decisions"] else None
        teacher_stats[f]["effort"] = sorted(str(e) for e in a.get("effort", set()))
        teacher_stats[f]["think_qwen_first_draw"] = _quant(a["think_first"])
        teacher_stats[f]["think_qwen_all_draws"] = _quant(a["think_all"])
    res = {"per_family": table, "overall": {m: {k: v.get(k) for k in ("S_20", "S_B", "feasible_rate_20",
                                                                       "feasible_rate_B", "n_failed_episodes",
                                                                       "solver_s_total", "solver_s_per_episode",
                                                                       "wall_s_total")}
                                            for m, v in agg.items()},
           "per_problem": {m: v.get("per_problem") for m, v in agg.items()},
           "teacher": teacher_stats, "episodes": dict(meta),
           "spend_usd": ledger_total(os.path.join(pilot, "cost_ledger.tsv"))}
    for name in ("verify_teacher.json", "verify_comparators.json", "rows.jsonl.report.json", "effort_report.json"):
        p = os.path.join(pilot, name)
        if os.path.exists(p):
            res[name.split(".")[0]] = json.load(open(p, encoding="utf-8"))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out + ".json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    with open(out + ".md", "w", encoding="utf-8") as f:
        f.write(_md(res, teacher_method))
    print(_md(res, teacher_method))


def _md(res, tm) -> str:
    L = ["| family | method | S_20 | S_B | feas@20 | feas@B | eps |", "|---|---|---|---|---|---|---|"]
    for line in res["per_family"]:
        for m, v in line.items():
            if isinstance(v, dict) and "S_B" in v and "n_episodes" in v:
                L.append(f"| {line['family']} | {m} | {v['S_20']:.3f} | {v['S_B']:.3f} | {v['feasible_rate_20']:.2f} | "
                         f"{v['feasible_rate_B']:.2f} | {v['n_episodes']} |")
    L += ["", "| family | teacher S_20 − best gate | teacher S_B − best gate | best gate (20 / B) |", "|---|---|---|---|"]
    for line in res["per_family"]:
        d = line.get("teacher_minus_best_gate")
        if d:
            L.append(f"| {line['family']} | {d['S_20']:+.3f} | {d['S_B']:+.3f} | "
                     f"{line['best_gate_S_20']['method']} / {line['best_gate_S_B']['method']} |")
    L += ["", "| family | decisions | accepted rate | eligible | redraws | format refusals | "
              "think p50 / p90 / max (first draws) |", "|---|---|---|---|---|---|---|"]
    for f, t in res["teacher"].items():
        q = t["think_qwen_first_draw"]
        L.append(f"| {f} | {t['decisions']} | {t['accepted_rate'] or 0:.2f} | {t['eligible']} | {t['redraws']} | "
                 f"{t['format_refusals']} | {q['p50']} / {q['p90']} / {q['max']} |")
    L += ["", f"spend: ${res['spend_usd']:.2f}"]
    return "\n".join(L) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(prog="dopt.pilot")
    sp = p.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("select")
    s.add_argument("--src", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--n-repair", type=int, default=5)
    s.add_argument("--n-headroom", type=int, default=5)
    s.add_argument("--think-budget", type=int, default=8000)
    pk = sp.add_parser("pick-train")
    pk.add_argument("--problems", required=True)
    pk.add_argument("--out", required=True)
    pk.add_argument("--n-repair", type=int, default=6)
    pk.add_argument("--n-headroom", type=int, default=6)
    pk.add_argument("--exclude", default=None, help="file of problem ids to leave out (claims)")
    t = sp.add_parser("teacher")
    t.add_argument("--problems", required=True)
    t.add_argument("--problem-ids", default=None)
    t.add_argument("--out", required=True)
    t.add_argument("--method", default="teacher_dsv41f")
    t.add_argument("--tokenizer", required=True)
    t.add_argument("--key-file", default="~/.openrouter_key")
    t.add_argument("--provider", default="deepinfra/fp8", help="one endpoint or an ordered comma list")
    t.add_argument("--model", default=TEACHER_MODEL_DEFAULT)
    t.add_argument("--key-stop", type=float, default=46.0,
                   help="no new call once the key's total usage (/key) reaches this")
    t.add_argument("--require-reasoning", action="store_true",
                   help="gate decision first; a model with no reasoning text stops after it")
    t.add_argument("--admission", action="store_true",
                   help="admit episodes only while the projected spend stays within --cap")
    t.add_argument("--admission-margin", type=float, default=1.2)
    t.add_argument("--eval-only", action="store_true",
                   help="evaluation actor (never rows): no reasoning-text checks, think budget counted on the "
                        "usage's reasoning_tokens, reasoning not returned (12-03 gpt-6.2-sol)")
    t.add_argument("--api", choices=("openrouter", "openai"), default="openrouter",
                   help="openai: the OpenAI Responses API directly (--key-file ~/.openai_key), actor kind teacher")
    t.add_argument("--sampling", choices=("t1", "endpoint"), default="t1",
                   help="t1: temperature 1.0 / top_p 1.0; endpoint: both omitted (endpoints that accept neither)")
    t.add_argument("--effort", required=True)
    t.add_argument("--max-tokens", type=int, default=32768)
    t.add_argument("--answer-cap", type=int, default=1024)
    t.add_argument("--max-model-len", type=int, default=MAX_MODEL_LEN)
    t.add_argument("--k-recent", type=int, default=3)
    t.add_argument("--think-budget", type=int, default=None)
    t.add_argument("--max-new-calls", type=int, default=None, help="stop after this many decisions")
    t.add_argument("--seeds", type=int, default=1)
    t.add_argument("--overflow-ends", action="store_true",
                   help="a prompt that no longer fits max_model_len at k=0 ends the episode (kept) instead of failing it")
    t.add_argument("--plan", default=None,
                   help="TSV problem_id<TAB>seed per line (admission order); --problems may be a comma list")
    t.add_argument("--workers", type=int, default=24)
    t.add_argument("--cap", type=float, required=True)
    t.add_argument("--ledger", required=True)
    e = sp.add_parser("effort")
    e.add_argument("--dirs", required=True)
    e.add_argument("--budget", type=int, default=8000)
    e.add_argument("--answer-cap", type=int, default=1024)
    e.add_argument("--out", required=True)
    r = sp.add_parser("report")
    r.add_argument("--pilot", required=True)
    r.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.cmd == "pick-train":
        pick_train(a.problems, a.out, a.n_repair, a.n_headroom, a.exclude)
    elif a.cmd == "select":
        select(a.src, a.out, a.n_repair, a.n_headroom, a.think_budget)
    elif a.cmd == "teacher":
        run_teacher(a)
    elif a.cmd == "effort":
        rep = effort_report(a.dirs, a.budget, a.answer_cap)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1)
        print(json.dumps({lvl: {"fit_rate": v["fit_rate"],
                                "per_family": {f: round(x["fit_rate"], 3) for f, x in v["per_family"].items()},
                                "think_p50": v["think_qwen_all"]["p50"], "think_p90": v["think_qwen_all"]["p90"]}
                          for lvl, v in rep["levels"].items()}))
        print("chosen per family:", rep["chosen_per_family"], "->", rep["effort_arg"])
    else:
        report(a.pilot, a.out)


if __name__ == "__main__":
    main()
