"""Plumbing checks of harness v3ra against fake_api_server.py (no model).

    python test_v3ra.py episodes <episodes.jsonl> <requests.jsonl> <B>
        accounting, prompts, API LOG, forced close, episode ends
    python test_v3ra.py turn <v3ra> <harness argv json> <episodes.jsonl> <problems.jsonl> <out.jsonl>
        one-turn mode from recorded turn starts: replay, state, V

Prints one line per check and exits 1 when any fails.
"""
import json
import re
import sys

FAILS = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def episodes(ep_path, req_path, B):
    eps = [json.loads(l) for l in open(ep_path)]
    reqs = [json.loads(l) for l in open(req_path)]
    chats = [r for r in reqs if r["kind"] == "chat"]
    comps = [r for r in reqs if r["kind"] == "completions"]
    check(len(eps) > 0, "%d episodes" % len(eps))
    n_forced = n_cached = n_unread = n_refused_call = n_uncalled = 0
    for ep in eps:
        v = ep["variant"]
        api = ep.get("api") or {}
        used = 0
        for t in ep["turns"]:
            check(t.get("calls_left") == api.get("budget", B) - used,
                  "%s t%d calls_left %s = B - used %d" % (v, t["t"], t.get("calls_left"), api.get("budget", B) - used))
            k = 0
            for c in t["calls"]:
                if c.get("parse"):
                    n_unread += 1
                    check(c["charged"] == 0, "%s t%d unreadable call charged 0" % (v, t["t"]))
                else:
                    check(c["charged"] == 1, "%s t%d call %s charged 1" % (v, t["t"], c.get("move")))
                    n_refused_call += int(bool(c.get("refused")))
                k += c["charged"]
            com = t.get("commit") or {}
            if com.get("cached"):
                n_cached += 1
                check(com.get("charged") == 0, "%s t%d cached commit free" % (v, t["t"]))
            elif com.get("move") and t.get("fail") != "over_budget":
                n_uncalled += 1
                check(com.get("charged") == 1, "%s t%d uncalled commit charged 1" % (v, t["t"]))
            k += int(com.get("charged") or 0)
            check(t["charged"] == k, "%s t%d turn charge %d = calls + commit %d" % (v, t["t"], t["charged"], k))
            used += k
            check(t["used_after"] == used, "%s t%d used_after" % (v, t["t"]))
            for r in t["replies"]:
                if r.get("think_forced"):
                    n_forced += 1
                    f = r.get("forced")
                    check(f is not None and f[1] - f[0] == 3 and len(r["token_ids"]) == f[1] + 5,
                          "%s t%d forced span %s of %d ids" % (v, t["t"], f, len(r.get("token_ids") or [])))
                    check(r.get("kind") == "call", "%s t%d forced reply parsed (kind %s)" % (v, t["t"], r.get("kind")))
        check(used == api.get("used"), "%s used %d = api.used %s" % (v, used, api.get("used")))
        check(used <= api.get("budget", B), "%s within budget" % v)
        end = api.get("end")
        ok_end = (end == "feasible" and ep["turns"] and ep["turns"][-1]["feasible_after"]) or \
                 (end == "budget" and used >= api.get("budget", B)) or (end == "replies" and api["replies"] >= api["max_replies"])
        check(bool(ok_end), "%s end %s (used %d, replies %d)" % (v, end, used, api.get("replies")))
        if ep["turns"]:
            log_n = len(ep["turns"][-1]["state0"]["log"])
            want = sum(1 for t in ep["turns"][:-1] for c in t["calls"] if not c.get("parse")) + \
                sum(1 for t in ep["turns"][:-1] if (t.get("commit") or {}).get("move") and t.get("fail") != "over_budget")
            check(log_n == want, "%s API LOG lines %d = readable calls + executed commits %d" % (v, log_n, want))
    check(n_forced > 0 and len(comps) == n_forced and all(c["ends_with_close"] for c in comps),
          "forced closes %d, completions requests %d, each ending with the close ids" % (n_forced, len(comps)))
    check(all(c["max_tokens"] == 1024 for c in comps), "continuation max_tokens 1024")
    check(all(c["max_tokens"] == 3000 for c in chats), "chat max_tokens 3000 (think cap)")
    check(all(c["return_token_ids"] for c in chats), "chat requests ask for token ids")
    check(all(c["top_p"] == 0.95 and c["top_k"] == 20 and c["temperature"] == 0.8 for c in chats), "sampling T .8 / .95 / 20")
    check(n_cached > 0 and n_unread > 0 and n_uncalled > 0,
          "cached commits %d, unreadable calls %d, uncalled commits %d, refused calls %d" % (n_cached, n_unread, n_uncalled, n_refused_call))
    firsts = [c for c in chats if c["n_user"] == 1]
    pat = re.compile(r"CALLS LEFT: (\d+) of (\d+)")
    check(all(pat.search(c["messages"][1]["content"]) for c in firsts), "every first prompt has CALLS LEFT")
    check(all("SIMULATOR API:" in c["messages"][1]["content"] and "API LOG (" in c["messages"][1]["content"] for c in firsts),
          "every first prompt has the interface paragraph and the API LOG")
    check(not any("REFUSED MOVES" in c["messages"][1]["content"] for c in firsts), "no REFUSED MOVES note under --budget")
    later = [c for c in chats if c["n_user"] > 1]
    check(all("CALL RESULT" in c["messages"][-1]["content"] and pat.search(c["messages"][-1]["content"]) for c in later),
          "every later message of a turn is a CALL RESULT with CALLS LEFT")
    check(all(c["messages"][-2]["role"] == "assistant" and "<think>" not in c["messages"][-2]["content"] for c in later),
          "earlier replies are sent as their answer text only")


def turn_mode(h_path, argv_json, ep_path, probs_path, out_path):
    sys.path.insert(0, ".")
    from llm_finetune.rl_dataxp import harness as HG
    argv = json.load(open(argv_json))
    specs = {json.loads(l)["spec"]["problem_id"]: json.loads(l) for l in open(probs_path)}
    fo = open(out_path, "w")
    n = 0
    for ep in (json.loads(l) for l in open(ep_path)):
        if len(ep["turns"]) < 2:
            continue
        t1 = ep["turns"][1]
        s0 = dict(t1["state0"], sigma=0.5, nudge=True, seed=12345, sid="test/%s" % ep["problem_id"])
        spec = dict(specs[ep["problem_id"]]["spec"], api1_state=s0)
        res = HG.run_one({"script": h_path, "argv": argv, "variant": ep["variant"], "spec": spec, "inject": {},
                          "seed": None, "require_token_ids": False})
        e2 = res["episode"]
        fo.write(json.dumps(e2) + "\n")
        n += 1
        v = ep["variant"]
        check("replay_mismatch" not in e2, "%s replay: potential %s vs recorded %s" % (v, e2.get("replay_mismatch"), s0["phi"]))
        check(len(e2["turns"]) == 1, "%s one turn" % v)
        if not e2["turns"]:
            continue
        r = e2["turns"][0]
        check(r["t"] == s0["t"] and r["calls_left"] == s0["budget"] - s0["used"] and r["design"] == s0["design"],
              "%s state restored (t %d, calls_left %d, design %d)" % (v, r["t"], r["calls_left"], r["design"]))
        check(r.get("nudge") is True, "%s nudge recorded" % v)
        check(r["state0"]["log"] == s0["log"], "%s API LOG carried" % v)
        check(r.get("V") is not None, "%s V = %s (fail %s, commit %s)" % (v, r.get("V"), r.get("fail"), r.get("commit")))
        if r.get("V") is not None and (r.get("commit") or {}).get("applied") and not r["feasible_after"] and v != "photonics":
            want = 0.25 * max(-2, min(2, (r["phi_after"] - s0["phi"]) / 0.5))
            check(abs(r["V"] - want) < 1e-9, "%s V %.6f = 0.25 clip(dPhi/sigma) %.6f" % (v, r["V"], want))
        if (r.get("commit") or {}).get("refused") or r.get("fail"):
            check(r["V"] == -0.5, "%s refused / unreadable commit V -0.5" % v)
    check(n > 0, "%d one-turn samples" % n)


if __name__ == "__main__":
    if sys.argv[1] == "episodes":
        episodes(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        turn_mode(*sys.argv[2:7])
    print("TEST_V3RA %s (%d failed)" % ("FAILED" if FAILS else "PASSED", len(FAILS)))
    sys.exit(1 if FAILS else 0)
