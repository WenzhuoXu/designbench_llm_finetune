"""con1stage1-planner (coordinator's order 12-01, owner's curiosity run): can con1's stage-1 adapter (the no-think
consequence predictor) choose design moves? No training. Runs in the simulator env (corpus_env); the adapter is served
by vLLM as in drc_arm.sh; token ids come from the server's /tokenize (the chat template, generation prompt on), checked
at start against conseq_format.prompt_ids on fixed sample prompts (made by --make-samples in the vLLM env).

    python planner1.py --make-samples --problems P --subset S --out samples.json        (vLLM env: tokenizer)
    python planner1.py --problems P --subset S --base-url URL --model stage1 --samples samples.json --out episodes.jsonl

Problems: the 60 of --subset (pref1_subset.tsv: the first 15 ids per family of circuit2, frame3d2, grid2, seir2 in
pref1's request.json); specs from --problems (drc gen/in/bench_problems.jsonl, checked equal to pref1's by sha1).
Episode: conseq_lib.State (harness v3r open-rules bookkeeping), up to 20 turns, stop at the first feasible design. Each
turn: one k=0 question per move of s.legal() (consequence_user(state user) + targets.question('facetm', move, True),
no defined terms; temperature 0, the answer after '</think>'); moves predicted refused and unreadable answers dropped;
predicted after-values = facets.pred_facets(...)['after'] (before x (1 +- the geometric middle of the size bin);
metrics not stated keep their before-value); ranked by FEASIBLE AFTER = yes, then s.phi_of_metrics(predicted), both
descending, ties by menu order; s.commit(best) = the turn's one simulator call. A turn with no kept move is spent
without a call (s.skip_turn, counted).
One line per problem: problem_id, variant, calls_to_feasible (None: not feasible within the turns), calls, turns
[{t, n_legal, n_refused_pred, n_unread, n_kept, move, pred_feasible, pred_phi, commit_fail, feasible_after, phi_after}].
Resumable by problem. Stops early (finishing nothing in flight) when --yield-file exists (kshot3 needs GPU 4).
"""
import argparse
import json
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CODE = "/storage/wxu/rl_fc/harness/dataxp_code_v3"
HARNESS = "/storage/wxu/con1/gen/h/dataxp_policy_eval_v3rc.py"
LOCK = threading.Lock()


def read_subset(path):
    out = []
    for l in open(path, encoding="utf-8"):
        if l.startswith("#") or not l.strip():
            continue
        p, v, h, a, b = l.rstrip("\n").split("\t")
        out.append((p, v, h))
    return out


def read_specs(path, want):
    import hashlib
    specs = {}
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        s = r.get("spec", r)
        if s["problem_id"] in want:
            specs[s["problem_id"]] = s
    for p, h in want.items():
        got = hashlib.sha1(json.dumps(specs[p], sort_keys=True, default=str).encode()).hexdigest()[:16]
        if got != h:
            raise SystemExit("%s: spec sha1 %s, pref1's %s" % (p, got, h))
    return specs


def messages(system, user_cu, move):
    import targets
    return [{"role": "system", "content": system},
            {"role": "user", "content": user_cu + targets.question("facetm", move, True, None, defined=False)}]


def post(url, body, timeout=3600):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except Exception as e:                                       # noqa: BLE001
            if attempt == 5:
                raise RuntimeError("%s: %s" % (url, str(e)[:200]))
            time.sleep(5 * (attempt + 1))


def tokenize(base, model, msgs):
    j = post(base.rstrip("/").rsplit("/v1", 1)[0] + "/tokenize",
             {"model": model, "messages": msgs, "add_generation_prompt": True, "add_special_tokens": False})
    return j["tokens"]


def ask(base, model, msgs, max_tokens, im_end):
    ids = tokenize(base, model, msgs)
    j = post(base.rstrip("/") + "/completions", {"model": model, "prompt": ids, "max_tokens": max_tokens,
                                                 "temperature": 0.0, "stop_token_ids": [im_end],
                                                 "skip_special_tokens": False})
    gen = j["choices"][0].get("text") or ""
    if "</think>" not in gen:
        return None, len(ids)
    return gen.rsplit("</think>", 1)[1].replace("<|im_end|>", "").strip(), len(ids)


def episode(job):
    a, pid, v, spec = job
    import facets as F
    from conseq_lib import Env, State, consequence_user
    global _ENV
    if "_ENV" not in globals():
        _ENV = Env(CODE, HARNESS)
    s = State(_ENV, v, spec)
    rec = {"problem_id": pid, "variant": v, "feasible_start": bool(s.cur.feasible), "turns": [], "calls": 0,
           "skipped_turns": 0, "calls_to_feasible": 0 if s.cur.feasible else None, "questions": 0}
    t0 = time.time()
    pool = ThreadPoolExecutor(a.threads)
    for _ in range(a.turns):
        if s.cur.feasible or os.path.exists(a.yield_file):
            break
        system, user = s.prompt()
        cu = consequence_user(user)
        legal = s.legal()
        texts = [s.fmt(mv) for mv in legal]
        q = {"metrics0": s.metrics, "variant": v, "user": cu}
        answers = list(pool.map(lambda t: ask(a.base_url, a.model, messages(system, cu, t), a.max_tokens, a.im_end),
                                texts))
        rec["questions"] += len(texts)
        cand, n_ref, n_unread = [], 0, 0
        for i, (ans, _) in enumerate(answers):
            pf = F.pred_facets(ans, "facetm", q) if ans is not None else {"regime": "unreadable"}
            reg = pf["regime"]
            if reg == "unreadable":
                n_unread += 1
                continue
            if not reg.startswith("applied"):
                n_ref += 1
                continue
            pred = {k: float(x) for k, x in pf["after"].items()}
            phi = s.phi_of_metrics(pred)
            cand.append((reg == "applied-feasible", phi if phi == phi else float("-inf"), -i, i))   # NaN last
        tr = {"t": s.t, "n_legal": len(texts), "n_refused_pred": n_ref, "n_unread": n_unread, "n_kept": len(cand)}
        if not cand:
            s.skip_turn()
            rec["skipped_turns"] += 1
            tr["move"] = None
            rec["turns"].append(tr)
            continue
        feas, phi, _, i = max(cand)
        why = s.commit(legal[i])
        rec["calls"] += 1
        tr.update(move=texts[i], pred_feasible=feas, pred_phi=phi, commit_fail=why, feasible_after=bool(s.cur.feasible),
                  phi_after=float(s.cur.mean))
        rec["turns"].append(tr)
        if s.cur.feasible:
            rec["calls_to_feasible"] = rec["calls"]
    pool.shutdown()
    rec["yielded"] = os.path.exists(a.yield_file) and not s.cur.feasible and len(rec["turns"]) < a.turns
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def make_samples(a):
    """Sample prompts (each family's first problem, turn 0, its first 2 legal moves) with the token ids
    conseq_format.prompt_ids gives them (the layout stage 1 was asked in): the planner checks /tokenize against them."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
    from transformers import AutoTokenizer
    from llm_finetune.rl_dataxp.conseq_format import prompt_ids
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    S = json.load(open(a.sample_msgs))
    out = {"im_end": tok.convert_tokens_to_ids("<|im_end|>"), "samples": []}
    for m in S:
        out["samples"].append({"messages": m, "ids": prompt_ids(tok, m)})
    json.dump(out, open(a.out, "w"))
    print("samples: %d prompts, im_end %d" % (len(S), out["im_end"]))


def sample_msgs(a):
    """(simulator env) the sample messages for make_samples."""
    from conseq_lib import Env, State, consequence_user
    sub = read_subset(a.subset)
    specs = read_specs(a.problems, {p: h for p, v, h in sub})
    env = Env(CODE, HARNESS)
    out, seen = [], set()
    for p, v, h in sub:
        if v in seen:
            continue
        seen.add(v)
        s = State(env, v, specs[p])
        system, user = s.prompt()
        for mv in s.legal()[:2]:
            out.append(messages(system, consequence_user(user), s.fmt(mv)))
    json.dump(out, open(a.out, "w"))
    print("sample messages: %d" % len(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems")
    ap.add_argument("--subset")
    ap.add_argument("--base-url")
    ap.add_argument("--model", default="stage1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples")
    ap.add_argument("--sample-msgs")
    ap.add_argument("--tokenizer")
    ap.add_argument("--mode", choices=["run", "sample-msgs", "make-samples"], default="run")
    ap.add_argument("--turns", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--yield-file", default="/storage/wxu/con1/kshot3/NEED_GPU")
    a = ap.parse_args()
    if a.mode == "sample-msgs":
        return sample_msgs(a)
    if a.mode == "make-samples":
        return make_samples(a)
    import targets
    targets.DEFINED_DEFAULT = False
    smp = json.load(open(a.samples))
    a.im_end = int(smp["im_end"])
    for x in smp["samples"]:
        got = tokenize(a.base_url, a.model, x["messages"])
        if got != x["ids"]:
            raise SystemExit("/tokenize differs from conseq_format.prompt_ids (%d vs %d tokens)" % (len(got), len(x["ids"])))
    print("tokenize check: %d sample prompts identical to conseq_format.prompt_ids" % len(smp["samples"]), flush=True)
    sub = read_subset(a.subset)
    specs = read_specs(a.problems, {p: h for p, v, h in sub})
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out, encoding="utf-8"):
            r = json.loads(l)
            if not r.get("yielded"):
                done.add(r["problem_id"])
    jobs = [(a, p, v, specs[p]) for p, v, h in sub if p not in done]
    print("planner1: %d problems to run (%d done)" % (len(jobs), len(done)), flush=True)
    from multiprocessing import Pool
    t0, n = time.time(), 0
    with Pool(a.procs) as pool, open(a.out, "a", encoding="utf-8") as fo:
        for rec in pool.imap_unordered(episode, jobs, chunksize=1):
            if rec.get("yielded"):
                print("yielded %s (kshot3 needs GPU 4)" % rec["problem_id"], flush=True)
                continue
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
            n += 1
            print("%s done %d/%d: %s calls_to_feasible %s (%d questions, %d skipped turns, %.0f s) | %.0f s" % (
                time.strftime("%F %T"), n, len(jobs), rec["problem_id"], rec["calls_to_feasible"], rec["questions"],
                rec["skipped_turns"], rec["seconds"], time.time() - t0), flush=True)
    print("PLANNER1_DONE %d problems in %.0f s" % (n, time.time() - t0))


if __name__ == "__main__":
    main()
