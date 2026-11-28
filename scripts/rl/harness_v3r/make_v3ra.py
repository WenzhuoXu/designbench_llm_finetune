"""Build dataxp_policy_eval_v3ra.py from dataxp_policy_eval_v3rc.py (sha1 9c824185...): one opt-in flag, --budget B.
Without the flag the file behaves as v3rc. Every replacement must match exactly once. (api1, 2026-11-28; spec
analysis/plan_20261128/api1_method.md.)

--budget B (verb-spelled variants: the native engibench, grid2op, photonics and the verb-surface circuit2, frame3d2,
grid2, seir2, traffic2, ...). The model designs through the simulator API:
  - the user text of every turn gets one interface paragraph (SIMULATOR API), the API LOG (this episode's own calls and
    commits, one line each, from the simulator's output) and the line CALLS LEFT: b of B;
  - a reply whose last tag is <call>MOVE</call> simulates MOVE on a copy of the current design (the same rules as a
    commit, --open-rules as given; scored with the seed the next design is scored with, so a call predicts its commit
    exactly); the model gets the copy's CONSTRAINT STATUS and the move's EFFECT (before -> after) cut from the
    observation the copy would show (as v3rc's check_text), or the simulator's refusal, as the next user message of
    the same conversation, and replies again;
  - a reply whose last tag is <action>MOVE</action> commits MOVE;
  - costs: every <call> costs 1, refused calls included (an unreadable call reaches no simulator and costs 0); an
    <action> costs 1, except an <action> of a move already called at the current design, which is free (cached: the
    called copy becomes the design). The cache holds while the design is unchanged (a refused commit keeps it);
  - at most --calls-per-turn (4) calls before each commit; a <call> past that cap, or with no budget left, is taken
    as the commit of that move; an uncalled commit with no budget left is not applied (fail over_budget);
  - the episode ends when the design is feasible, the budget is spent (at the start of a turn), or --max-replies (40)
    replies have been made;
  - --think-cap C (default 3000; 0 = none): a reply's thinking is capped at C tokens with a forced close: the request
    asks for C tokens; if it stops on length inside the think block, '\\n</think>\\n\\n' (the server's own tokens,
    /tokenize) is appended and the reply is continued through /v1/completions on the token ids for up to
    --answer-cap tokens (a reply stopped on length after its think block is continued the same way, with nothing
    appended). The record marks the forced tokens (forced = [start, end) in token_ids), which are not the policy's;
  - sampling: --temperature, and --top-p / --top-k when T > 0; --api-seed s seeds reply k with s + 1000003 k;
  - requests go through the urlopen captured when this file is imported, so an rl_dataxp Recorder (which would
    rewrite max_tokens) does not touch them; token ids are kept in the turn record with --keep-token-ids;
  - no REFUSED MOVES note (--open-rules' note): the API LOG lists every refused call and commit;
  - a server error that outlasts the client's retries raises (the episode is recorded as crashed, never scored as
    the model's failure);
  - the record: each turn gets api = true, design, calls_left (before), calls [{i, text, parse | move, refused |
    feasible/phi/viol, charged, result}], replies [{kind, finish, completion_tokens, prompt_tokens, think_forced,
    reasoning, answer (+ prompt_token_ids, token_ids, forced)}], commit {text, move, cached, charged, refused |
    applied}, charged (k: the turn's simulator charges), used_after, state0 (what one-turn mode needs to start at this
    turn: t, design, used, replies, log, commits, phi), V when sigma is known; the episode gets api {budget, used,
    replies, end} and calls_to_feasible.

One-turn mode (training samples): a spec carrying api1_state = {commits, t, used, replies, log, budget, phi, sigma,
bad0 (photonics), nudge, seed} replays the applied commits (each scored with its own turn seed), checks the potential
against phi (replay_mismatch otherwise), runs exactly one turn and records V, the commit outcome:
  refused or no readable commit -0.5; feasible +1; applied and infeasible 0.25 clip(dPhi / sigma, -2, 2) (photonics
  under the open rules: +0.5 / -0.5 when the count of fabrication-rule pixels falls / rises, else the same formula;
  the potential gives every invalid design a flat objective, so dPhi cannot rank those moves, scripts/rl_screen/
  open_rules.py). nudge adds one line, "This turn, call at least one move before committing." (training only).
A spec may also carry api1_budget (the episode's own B, for the training budgets 8 / 16 / 24).

usage: python make_v3ra.py <v3rc> <out>
"""
import hashlib
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src, encoding="utf-8").read()
assert hashlib.sha1(open(src, "rb").read()).hexdigest() == "9c82418581a045d6655648315bfcddd2112765c8", "not the expected v3rc"


def rep(old, new):
    global s
    assert s.count(old) == 1, "%d matches for %r" % (s.count(old), old[:70])
    s = s.replace(old, new)


# 1. the API, before the observation section
rep('''# ------------------------------------------------------------------ observation
''', '''# ------------------------------------------------------------------ simulator API (--budget)
# v3ra (2026-11-28). Without --budget this file behaves as dataxp_policy_eval_v3rc.py (sha1 9c824185).

TAG_API = re.compile(r"<(action|call)>\\s*(.*?)\\s*</\\1>", re.S)
FORCE_CLOSE = "\\n</think>\\n\\n"
_URLOPEN = urllib.request.urlopen          # the real one, captured at import (before any Recorder)
_TOKCACHE = {}
API_NUDGE = "This turn, call at least one move before committing."


def api_rule(B, cap):
    """The interface paragraph appended to the user text of every turn under --budget."""
    return ("\\n\\nSIMULATOR API: before you commit a move you may simulate any move of this problem on a copy of the "
            "current design: end your reply with <call>VERB(arg, ...)</call> instead of the <action> line. The "
            "simulator applies the move to a copy and shows you what the design would show after it; the design "
            "itself stays as it is, and you then reply again. Commit a move by ending your reply with "
            "<action>VERB(arg, ...)</action>. This episode has a budget of %d simulator calls: every <call> costs 1, "
            "a call the simulator refuses included; an <action> costs 1, except an <action> of a move you already "
            "called at the current design, which is free. At most %d calls before each commit. The episode ends when "
            "the design is feasible or the budget is spent.\\n" % (B, cap))


def api_block(B, used, log, nudge=False):
    """API LOG + CALLS LEFT (+ the training nudge)."""
    lines = ["", "API LOG (this episode's calls and commits, oldest first)"]
    lines += ["  " + x for x in log] if log else ["  (none yet)"]
    lines += ["", "CALLS LEFT: %d of %d" % (B - used, B)]
    if nudge:
        lines.append(API_NUDGE)
    return "\\n".join(lines) + "\\n"


def api_tag(answer):
    """(kind, text) of the last <action>/<call> tag of the answer, or (None, None)."""
    m = TAG_API.findall(answer or "")
    return (m[-1][0], " ".join(m[-1][1].split())) if m else (None, None)


def api_post(a, path, body):
    url = a.base_url.rstrip("/") + path
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    last = None
    for attempt in range(4):
        try:
            with _URLOPEN(req, timeout=3600) as r:
                return json.load(r)
        except Exception as e:                       # noqa: BLE001
            last = e
            if attempt < 3:
                time.sleep(5 * (attempt + 1))
    return {"err": str(last)[:300]}


def api_tokens(a, text):
    """The server's token ids of text (vLLM /tokenize, no special tokens added), cached per process."""
    key = (a.base_url, a.model, text)
    if key not in _TOKCACHE:
        root = a.base_url.rstrip("/")
        root = root[:-3] if root.endswith("/v1") else root
        req = urllib.request.Request(root + "/tokenize", json.dumps(
            {"model": a.model, "prompt": text, "add_special_tokens": False}).encode(), {"Content-Type": "application/json"})
        with _URLOPEN(req, timeout=600) as r:
            _TOKCACHE[key] = [int(x) for x in json.load(r)["tokens"]]
    return _TOKCACHE[key]


def api_reply(llm, msgs, seed=None):
    """One model reply to a conversation, thinking capped at --think-cap tokens with a forced close (see --budget)."""
    a = llm.a
    cap = int(getattr(a, "think_cap", 0) or 0)
    samp = {"temperature": a.temperature}
    if a.temperature > 0:
        samp.update(top_p=float(a.top_p), top_k=int(a.top_k))
    if seed is not None:
        samp["seed"] = int(seed) % (2 ** 31)
    body = dict(samp, model=a.model, messages=msgs, max_tokens=cap if cap > 0 else a.max_tokens,
                chat_template_kwargs={"enable_thinking": not a.no_think}, return_token_ids=True)
    j = api_post(a, "/chat/completions", body)
    if "err" in j:
        return {"err": j["err"]}
    ch = j["choices"][0]
    msg = ch.get("message") or {}
    if msg.get("reasoning_content") or msg.get("reasoning"):
        return {"err": "the server splits off the reasoning (--reasoning-parser); v3ra reads the raw text"}
    text = msg.get("content") or ""
    p_ids, c_ids = j.get("prompt_token_ids"), ch.get("token_ids")
    finish = ch.get("finish_reason")
    u = j.get("usage") or {}
    ntok, ptok = int(u.get("completion_tokens") or 0), int(u.get("prompt_tokens") or 0)
    forced = None
    if cap > 0 and finish == "length" and not a.no_think:
        if not p_ids or c_ids is None:
            return {"err": "no token ids from the server (return_token_ids): a capped reply cannot be continued"}
        closed = "</think>" in text
        extra = [] if closed else api_tokens(a, FORCE_CLOSE)
        body2 = dict(samp, model=a.model, prompt=[int(x) for x in p_ids] + [int(x) for x in c_ids] + extra,
                     max_tokens=int(a.answer_cap), return_token_ids=True)
        if "seed" in body2:
            body2["seed"] = (body2["seed"] + 7) % (2 ** 31)
        j2 = api_post(a, "/completions", body2)
        if "err" in j2:
            return {"err": j2["err"]}
        ch2 = j2["choices"][0]
        ids2 = ch2.get("token_ids")
        if ids2 is None:
            return {"err": "no token ids from /completions (return_token_ids)"}
        if not closed:
            forced = [len(c_ids), len(c_ids) + len(extra)]
            text = text + FORCE_CLOSE
        text = text + (ch2.get("text") or "")
        c_ids = list(c_ids) + extra + list(ids2)
        finish = ch2.get("finish_reason")
        ntok += int((j2.get("usage") or {}).get("completion_tokens") or 0)
    with LOCK:
        llm.tokens["prompt"] += ptok
        llm.tokens["completion"] += ntok
    reasoning, closed = "", True
    if "</think>" in text:
        reasoning, text = text.rsplit("</think>", 1)
    elif not a.no_think:
        closed = False
    out = {"answer": text, "reasoning": reasoning.replace("<think>", "").strip(), "think_closed": closed,
           "finish": finish, "completion_tokens": ntok, "prompt_tokens": ptok, "think_forced": forced is not None}
    if getattr(a, "keep_token_ids", False):
        out.update(prompt_token_ids=p_ids, token_ids=c_ids, forced=forced)
    return out


def api_apply(R, domain, variant, st, mv, opening):
    """(child, history item, None), or (None, None, the simulator's reason): the parsed move mv applied to a copy of
    st under the rules a commit is applied with."""
    child = domain.clone(st)
    if is_native(domain):
        try:
            open_apply(domain, variant, child, mv, opening)
        except Exception as e:                       # noqa: BLE001
            return None, None, str(e)[:300]
        ad = mv.as_dict()
        return child, (R._label_for(domain, child, ad), ad), None
    if not mv.is_set_param:
        return None, None, "not an operation of this problem"
    d = mv.as_dict()
    m = {"i": int(d["i"]), "p": d["p"], "v": float(d["v"])}
    ok, why, v_old = check_move(domain, st, m)
    if not ok:
        return None, None, str(why)
    try:
        domain.set(child, m["i"], m["p"], m["v"])
    except Exception as e:                           # noqa: BLE001
        return None, None, str(e)[:300]
    v_new = float(domain.get(child, m["i"], m["p"]))
    applied = {"i": m["i"], "p": m["p"], "v": v_new, "v_old": v_old}
    return child, (domain.element_label(child, m["i"]), applied), None


def api_replay(D, R, domain, variant, child, move, opening):
    """Apply a recorded applied commit (Move.as_dict or {i, p, v, v_old}) to child in place; the history item."""
    if is_native(domain):
        open_apply(domain, variant, child, D.Move.from_dict(move), opening)
        return (R._label_for(domain, child, move), dict(move))
    domain.set(child, int(move["i"]), move["p"], float(move["v"]))
    return (domain.element_label(child, int(move["i"])), dict(move))


def api_text(C, L, domain, spec, child, sc, hist, history, metrics, variant, native_prompt, ev, fmt):
    """The CALL RESULT of an applied call: CONSTRAINT STATUS of the copy and the move's EFFECT (before -> after), cut
    from the observation the copy would show (v3rc check_text, for every verb-spelled family)."""
    cm = {k: float(v) for k, v in sc.agg_metrics.items()}
    _, u2 = observation_native(C, domain, spec, child, cm, L._binding_constraint(ev.program, cm),
                               list(history) + [hist], metrics, variant, native_prompt)
    i, j = u2.find("CONSTRAINT STATUS"), u2.find("CHANGES ALREADY MADE")
    k, e = u2.find("OBSERVED EFFECT OF THE LAST CHANGE"), u2.find("YOUR MOVE")
    if e < 0:
        e = len(u2)
    if not (0 <= i < j <= k < e):
        raise RuntimeError("api_text: observation sections not found in order (%d %d %d %d)" % (i, j, k, e))
    status = u2[i:j].strip().replace("CONSTRAINT STATUS (current design)", "CONSTRAINT STATUS (after this move)")
    effect = u2[k:e].strip().replace("OBSERVED EFFECT OF THE LAST CHANGE", "EFFECT OF THIS MOVE")
    lines = ["CALL RESULT for %s (simulated on a copy; the current design is unchanged)" % fmt, status, effect]
    bad = float(cm.get("min_feature_violations") or 0.0) if variant == "photonics" else 0.0
    if bad > 0:
        lines.append("FABRICATION: after this move the design breaks the minimum feature rule at %d pixels; it does "
                     "not count as feasible until that is 0." % int(round(bad)))
    lines.append("Feasible after this move: %s." % ("yes" if sc.feasible else "no"))
    return "\\n\\n".join(lines)


def api_log_line(R, spec, variant, n, design, kind, fmt, before, after=None, feasible=None, why=None):
    """One API LOG line from the simulator's output: refused, or feasible yes/no and every constraint metric violated
    before or after, before -> after."""
    head = "%d. design %d, %s %s" % (n, design, kind, fmt)
    if why is not None:
        return head + ": refused: %s" % " ".join(str(why).split())[:240]
    goals = spec.get("goals") or {}
    lim_b, lim_a = R._limits(goals, before), R._limits(goals, after)
    parts = []
    for key in sorted(after):
        lim = lim_a.get(key) or lim_b.get(key)
        if key not in before:
            continue
        if not lim:
            if variant == "photonics" and key == "min_feature_violations" and (before[key] or after[key]):
                parts.append("%s %s -> %s" % (key, R._fmtv(before[key]), R._fmtv(after[key])))
            continue
        vb = float(before[key]) < lim[1] if lim[0] == ">=" else float(before[key]) > lim[1]
        va = float(after[key]) < lim[1] if lim[0] == ">=" else float(after[key]) > lim[1]
        if vb or va:
            parts.append("%s %s -> %s%s" % (key, R._fmtv(before[key]), R._fmtv(after[key]), " VIOLATED" if va else ""))
    what = "applied on a copy" if kind == "call" else "applied"
    return head + ": %s; feasible %s%s" % (what, "yes" if feasible else "no", ("; " + ", ".join(parts)) if parts else "")


def api_value(variant, phi0, phi1, sigma, bad0, bad1):
    """V of an applied, infeasible commit (see the module docstring)."""
    if variant == "photonics" and bad0 is not None and bad1 is not None and int(round(bad1)) != int(round(bad0)):
        return 0.5 if bad1 < bad0 else -0.5
    d = float(phi1) - float(phi0)
    if sigma is None or not sigma > 0:
        z = 0.0 if abs(d) <= 1e-12 else math.copysign(2.0, d)
    else:
        z = d / float(sigma)
    return 0.25 * max(-2.0, min(2.0, z))


def api_episode(mods, variant, spec, a, llm):
    """--budget: one episode through the simulator API, or one turn (spec api1_state). Called with SIM held."""
    D, L, R, get_domain = mods
    domain = get_domain(variant)
    if not speaks_verbs(D, domain):
        raise SystemExit("--budget takes verb-spelled variants only (got %s)" % variant)
    if a.policy != "llm":
        raise SystemExit("--budget runs the llm policy only")
    if int(getattr(a, "checks", 0) or 0) > 0:
        raise SystemExit("--budget and --checks are two different turn forms; give one")
    C = import_common()
    native = is_native(domain)
    spec = dict(spec)
    s0 = spec.pop("api1_state", None)
    B = int(spec.pop("api1_budget", None) or a.budget)
    pid = spec["problem_id"]
    ev = D.PhiEvaluator(domain, spec)
    st = domain.load(spec)
    opening = bool(getattr(a, "open_rules", False))
    native_prompt = getattr(a, "native_prompt", "served")
    keep = getattr(a, "record_prompts", False) or getattr(a, "keep_token_ids", False)
    cap, maxr = int(a.calls_per_turn), int(a.max_replies)
    okey = ev.program.objective_key
    cur = ev.score(st, seed0=D.stable_seed(pid, "eval", "s", 0))
    out = {"variant": variant, "problem_id": pid, "policy": a.policy_label or a.policy,
           "feasible_start": bool(cur.feasible), "first_feasible_turn": None, "obj_at_first_feasible": None,
           "reference": L._ref_of(domain, spec), "phi_start": float(cur.mean), "valid_start": float(cur.valid_frac),
           "native": native, "verb_surface": not native, "instruction_sha1": C.instruction_for(domain)[1],
           "native_prompt": native_prompt, "calls_to_feasible": None}
    if opening:
        out["open_rules"] = True
    history, prev_metrics, log, commits = [], None, [], []
    t = used = replies = design = 0
    if s0 is not None:
        B = int(s0.get("budget") or B)
        for c in s0["commits"]:
            if not c.get("applied"):
                continue
            child = domain.clone(st)
            hist = api_replay(D, R, domain, variant, child, c["move"], opening)
            prev_metrics = dict(cur.agg_metrics)
            history.append(hist)
            st = child
            cur = ev.score(st, seed0=D.stable_seed(pid, "eval", "s", int(c.get("score_t", c["t"])) + 1))
            design += 1
        t, used, replies = int(s0["t"]), int(s0["used"]), int(s0["replies"])
        log, commits = list(s0.get("log") or []), list(s0["commits"])
        if s0.get("phi") is not None and abs(float(cur.mean) - float(s0["phi"])) > 1e-6 * max(1.0, abs(float(s0["phi"]))):
            out["replay_mismatch"] = [float(cur.mean), float(s0["phi"])]
        out["api_state"] = {k: s0.get(k) for k in ("sid", "t", "used", "replies", "budget", "sigma", "nudge", "seed")}
    seed = s0.get("seed") if s0 is not None else getattr(a, "api_seed", None)
    one_turn = s0 is not None
    called = {}                                   # move text -> what calling it at the current design returned
    turns, end = [], None
    while True:
        if cur.feasible:
            end = "feasible"
            break
        if used >= B:
            end = "budget"
            break
        if replies >= maxr:
            end = "replies"
            break
        if one_turn and turns:
            end = "turn"
            break
        metrics = dict(cur.agg_metrics)
        binding = L._binding_constraint(ev.program, metrics)
        system, user = observation_native(C, domain, spec, st, metrics, binding, history, prev_metrics, variant,
                                          native_prompt)
        if opening:
            system, user = open_rules_prompt(variant, system, user, metrics)
        nudge = bool(s0 is not None and s0.get("nudge"))
        user = user + api_rule(B, cap) + api_block(B, used, log, nudge)
        bad0 = float(metrics.get("min_feature_violations") or 0.0) if variant == "photonics" else None
        rec = {"t": t, "design": design, "binding": binding, "api": True, "calls_left": B - used,
               "state0": {"t": t, "design": design, "used": used, "replies": replies, "log": list(log),
                          "commits": list(commits), "phi": float(cur.mean), "budget": B, "bad0": bad0}}
        if nudge:
            rec["nudge"] = True
        if getattr(a, "record_prompts", False):
            rec.update(system=system, user=user)
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        calls, reps, k, ncalls = [], [], 0, 0
        commit_text, why = None, None
        while True:
            if replies >= maxr:
                why = "reply_cap"
                break
            SIM.release()
            try:
                reply = api_reply(llm, msgs, None if seed is None else int(seed) + 1000003 * replies)
            finally:
                SIM.acquire()
            replies += 1
            rr = {k2: reply.get(k2) for k2 in ("finish", "completion_tokens", "prompt_tokens", "think_forced")}
            rr["reasoning"] = reply.get("reasoning", "") if keep else (reply.get("reasoning") or "")[:4000]
            rr["answer"] = reply.get("answer", "") if keep else (reply.get("answer") or "")[:600]
            if getattr(a, "keep_token_ids", False):
                rr.update(prompt_token_ids=reply.get("prompt_token_ids"), token_ids=reply.get("token_ids"),
                          forced=reply.get("forced"))
            reps.append(rr)
            if "err" in reply:                    # the server's failure, not the model's: no record of this episode
                raise RuntimeError("model server error after retries: %s" % reply["err"])
            if not reply.get("think_closed", True):
                why = "think_unclosed"
                break
            kind, text = api_tag(reply.get("answer"))
            rr["kind"] = kind
            if kind == "call" and ncalls < cap and used < B:
                ncalls += 1
                ent = {"i": len(calls), "text": text, "charged": 0}
                mv, pwhy = C.parse_reply(domain, "<action>%s</action>" % text)
                if mv is None:
                    ent["parse"] = pwhy
                    result = ("CALL RESULT: the move %s could not be read (%s); write it exactly as the operations list "
                              "gives it. Nothing was simulated and nothing was charged." % (text, pwhy))
                else:
                    fmt = domain.format_move(mv)
                    child, hist, rwhy = api_apply(R, domain, variant, st, mv, opening)
                    used += 1
                    k += 1
                    ent.update(move=fmt, charged=1)
                    if child is None:
                        ent["refused"] = rwhy
                        called[fmt] = {"why": rwhy}
                        result = ("CALL RESULT for %s: refused by the simulator: %s. The current design is unchanged."
                                  % (fmt, rwhy))
                        log.append(api_log_line(R, spec, variant, len(log) + 1, design, "call", fmt, metrics, why=rwhy))
                    else:
                        sc = ev.score(child, seed0=D.stable_seed(pid, "eval", "s", t + 1))
                        cm = {kk: float(vv) for kk, vv in sc.agg_metrics.items()}
                        viol = float(cm.get("min_feature_violations") or 0.0) if variant == "photonics" else 0.0
                        ent.update(feasible=bool(sc.feasible), phi=float(sc.mean), viol=viol)
                        called[fmt] = {"child": child, "sc": sc, "hist": hist, "t_scored": t}
                        result = api_text(C, L, domain, spec, child, sc, hist, history, metrics, variant,
                                          native_prompt, ev, fmt)
                        log.append(api_log_line(R, spec, variant, len(log) + 1, design, "call", fmt, metrics, cm,
                                                sc.feasible))
                ent["result"] = result
                calls.append(ent)
                lb, lc = B - used, cap - ncalls
                if lb <= 0:
                    tail = ("CALLS LEFT: 0 of %d. No calls left: commit with the <action> line a move you called at "
                            "this design (free); any other move would need a simulator call and cannot be applied." % B)
                elif lc <= 0:
                    tail = ("CALLS LEFT: %d of %d. No more calls before this commit: commit a move now with the "
                            "<action> line." % (lb, B))
                else:
                    tail = ("CALLS LEFT: %d of %d. You may call %d more move%s before you commit, or commit one with "
                            "the <action> line." % (lb, B, lc, "" if lc == 1 else "s"))
                msgs += [{"role": "assistant", "content": reply.get("answer", "")},
                         {"role": "user", "content": result + "\\n\\n" + tail}]
                continue
            if kind == "call":                    # past the cap or the budget: the call is the commitment
                rec["call_as_action"] = True
                kind = "action"
            if kind != "action":
                why = "no_action"
                break
            commit_text = text
            break
        rec["calls"], rec["replies"] = calls, reps
        rec["finish"] = reps[-1].get("finish") if reps else None
        rec["completion_tokens"] = sum(int(x.get("completion_tokens") or 0) for x in reps)
        V, phi0 = None, float(cur.mean)
        com = {"text": commit_text}
        mv = None
        if commit_text is not None:
            mv, pwhy = C.parse_reply(domain, "<action>%s</action>" % commit_text)
            if mv is None:
                why = pwhy
        if mv is None:
            rec["fail"] = why
            V = -0.5
            commits.append({"t": t, "move": None, "applied": False})
        else:
            fmt = domain.format_move(mv)
            hit = called.get(fmt)
            com.update(move=fmt, cached=hit is not None)
            if hit is None and used >= B:
                rec["fail"] = "over_budget"
                com["charged"] = 0
                V = -0.5
                commits.append({"t": t, "move": None, "applied": False})
            else:
                charge = 0 if hit is not None else 1
                t_scored = hit.get("t_scored", t) if hit is not None else t
                used += charge
                k += charge
                com["charged"] = charge
                if hit is not None:
                    child, rwhy = hit.get("child"), hit.get("why")
                    sc, hist = hit.get("sc"), hit.get("hist")
                else:
                    child, hist, rwhy = api_apply(R, domain, variant, st, mv, opening)
                    sc = ev.score(child, seed0=D.stable_seed(pid, "eval", "s", t + 1)) if child is not None else None
                if child is None:
                    rec["fail"] = "illegal:%s" % str(rwhy)[:80]
                    com["refused"] = rwhy
                    V = -0.5
                    log.append(api_log_line(R, spec, variant, len(log) + 1, design, "commit", fmt, metrics, why=rwhy)
                               + ("; free (called)" if hit is not None else ""))
                    commits.append({"t": t, "move": None, "applied": False})
                else:
                    cm = {kk: float(vv) for kk, vv in sc.agg_metrics.items()}
                    log.append(api_log_line(R, spec, variant, len(log) + 1, design, "commit", fmt, metrics, cm,
                                            sc.feasible) + ("; free (called)" if hit is not None else ""))
                    history.append(hist)
                    prev_metrics = metrics
                    st = child
                    cur = sc
                    design += 1
                    called = {}
                    commits.append({"t": t, "score_t": t_scored, "move": hist[1], "applied": True})
                    com["applied"] = True
                    rec.update(move=hist[1], action=hist[1],
                               noop=(cm == {kk: float(vv) for kk, vv in metrics.items()}))
                    if cur.feasible:
                        V = 1.0
                        if out["first_feasible_turn"] is None:
                            out["first_feasible_turn"] = t + 1
                            out["calls_to_feasible"] = used
                            ob = cur.agg_metrics.get(okey) if okey else None
                            out["obj_at_first_feasible"] = float(ob) if ob is not None else None
                    elif s0 is not None:
                        bad1 = float(cm.get("min_feature_violations") or 0.0) if variant == "photonics" else None
                        V = api_value(variant, phi0, cur.mean, s0.get("sigma"), s0.get("bad0", bad0), bad1)
            if "fail" not in rec:
                rec["fail"] = None
        rec["commit"] = com
        rec["charged"] = k
        rec["used_after"] = used
        if s0 is not None or V is not None:
            rec["V"] = V
        rec["feasible_after"] = bool(cur.feasible)
        rec["phi_after"] = float(cur.mean)
        rec["valid_after"] = float(cur.valid_frac)
        rec["metrics_after"] = {kk: float(vv) for kk, vv in cur.agg_metrics.items()}
        turns.append(rec)
        t += 1
    out["turns"] = turns
    out["api"] = {"budget": B, "used": used, "replies": replies, "end": end, "calls_per_turn": cap,
                  "max_replies": maxr, "think_cap": int(getattr(a, "think_cap", 0) or 0)}
    for kk in (12, 20):
        out["feasible@%d" % kk] = out["first_feasible_turn"] is not None and out["first_feasible_turn"] <= kk
    ref = out["reference"]
    out["obj_over_ref"] = (out["obj_at_first_feasible"] / ref
                           if out["obj_at_first_feasible"] is not None and ref not in (None, 0) else None)
    return out


# ------------------------------------------------------------------ observation
''')

# 2. the episode entry point
rep('''    with SIM:
        return _run_episode(mods, variant, spec, a, llm, instruction)
''', '''    with SIM:
        if int(getattr(a, "budget", 0) or 0) > 0:
            return api_episode(mods, variant, spec, a, llm)
        return _run_episode(mods, variant, spec, a, llm, instruction)
''')

# 3. the flags
rep('''    ap.add_argument("--checks", type=int, default=0,''',
    '''    ap.add_argument("--budget", type=int, default=0,
                    help="episodes, llm, verb-spelled variants (v3ra): design through the simulator API with a budget "
                         "of B simulator calls per episode (<call> simulates on a copy, <action> commits; see "
                         "make_v3ra.py)")
    ap.add_argument("--think-cap", type=int, default=3000,
                    help="with --budget: thinking capped at this many tokens, then closed and continued (0 = none)")
    ap.add_argument("--answer-cap", type=int, default=1024,
                    help="with --budget: tokens after a forced or capped think block")
    ap.add_argument("--calls-per-turn", type=int, default=4, help="with --budget: calls before each commit")
    ap.add_argument("--max-replies", type=int, default=40, help="with --budget: replies per episode")
    ap.add_argument("--top-p", type=float, default=0.95, help="with --budget, T > 0")
    ap.add_argument("--top-k", type=int, default=20, help="with --budget, T > 0 (0 = off)")
    ap.add_argument("--api-seed", type=int, default=None, help="with --budget: reply k is seeded s + 1000003 k")
    ap.add_argument("--keep-token-ids", action="store_true",
                    help="with --budget: keep every reply's prompt and completion token ids (training)")
    ap.add_argument("--checks", type=int, default=0,''')

open(dst, "w", encoding="utf-8", newline="").write(s)
print("wrote %s (sha1 %s)" % (dst, hashlib.sha1(open(dst, "rb").read()).hexdigest()))
