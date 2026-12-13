# lab27_collect_t1c.py = lab27_collect.py (2ed5d7ca) + shown_view for the 27B role (T1pub, 12-13); nothing else changed.
"""lab27 step 1 collection (coordinator 12-10 10:25): short continuations from cs3's feasible train states.

Unit = (state, actor, sample). From the state (pool prefix, restored as every learner prefix: Episode.from_log(upto,
resolve=False, branch=True)) the actor continues in the student's harness (harness 55159df: build_messages / fit_messages,
k_recent 3, think budget of the problem force-closed, answer cap 1,024, serving length 131072) for 6 counted calls, at
most 12 decisions (2 H), or to the end of the 40-call budget.
  role g27  Qwen3.8-27B base, 2 samples (seeds 1000, 1001), its own measured sampler (T .6, top-p .95, top-k 20, min-p 0),
            rendered with its own chat template; reasoning_effort "medium" adds no text, so the prompt text equals the
            student's (checked at start against the 9B render; the client aborts if they differ).
  role cs3  merged_run3, the student's sampler (T 1.0, top-p .95, top-k 20, presence 1.5); 3 fresh samples (seeds
            2001-2003) per state; the 4th cs3 sample is the state's own stored episode continuation. States with stored
            hzn1 sibling paths (same model, sampler, harness, start) take those instead of fresh samples.
Units are claimed per file (O_EXCL) by any client process of any job; a claim whose job is gone (or restarted, or
silent for STALE_S) is taken over and its decision checkpoint (.partial) resumed. Every decision is checkpointed. A
unit's log is finished by os.link to C/<unit>.jsonl, so a unit run twice by mistake can never corrupt the result.

  PYTHONPATH=<harness> $DOPT_PY lab27_collect.py --states S.jsonl --pool POOL --out RUN --role g27|cs3 --base-url U \
      --tokenizer MODEL_DIR [--ref-tokenizer 9B_DIR] --conc C --solve-slots K
"""
from __future__ import annotations

import argparse
import functools
import glob
import json
import os
import socket
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from dopt import context as dctx
from dopt.context import context_record, fit_messages, render_ids
from dopt.episode import Episode
from dopt.families import make_env
from dopt.fmt import require_format_v2
from dopt.llm import ContextOverflow, LLMActor, decision_seed, load_tokenizer
from dopt.replay import read_log

K_CALLS, K_DEC = 6, 12
STALE_S = 1200
ROLES = {
    "g27": {"samples": [0, 1], "seed0": 1000,
            "sampling": dict(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0),
            "template_extra": {"reasoning_effort": "medium"}},
    "cs3": {"samples": [1, 2, 3], "seed0": 2000,
            "sampling": dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5),
            "template_extra": {}},
}


def jdump(obj, path):
    tmp = f"{path}.tmp{os.getpid()}_{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, sort_keys=True)
    os.replace(tmp, path)


def shown_view(msgs):
    """T1pub (coordinator 12-13 10:3x, "each prompt is the one the model saw"): past assistant turns as the student's template
    shows them. The 9B template (preserve_thinking False) renders a past assistant content holding '</think>' as the text
    after its last '</think>' with leading newlines stripped; the 27B template renders such content whole (HoiLee_AFFC
    s1 decision 0: a forced close at 8,000 think tokens left a literal </think> in the stored answer). The 27B gets this
    view; the stored context record stays that of the unchanged messages (the rebuild's hash), and check_render compares
    the 27B render of this view with the 9B render of the messages."""
    out = []
    for m in msgs:
        c = m.get("content")
        if m.get("role") == "assistant" and isinstance(c, str) and "</think>" in c:
            m = dict(m, content=c.split("</think>")[-1].lstrip("\n"))
        out.append(m)
    return out


def jload(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


@functools.lru_cache(maxsize=512)
def _records(path):
    return tuple(read_log(path)[0])


class Claims:
    def __init__(self, d, att):
        self.d, self.att = d, att
        os.makedirs(d, exist_ok=True)
        self.held = set()
        self.lock = threading.Lock()
        self._jobs, self._jobs_t = set(), 0.0
        threading.Thread(target=self._beat, daemon=True).start()

    def _running_jobs(self):
        if time.time() - self._jobs_t > 60:
            try:
                out = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-t", "R,CG", "-o", "%i"],
                                     capture_output=True, text=True, timeout=30).stdout
                self._jobs = {x.strip() for x in out.split() if x.strip()}
                self._jobs_t = time.time()
            except Exception:                                   # noqa: BLE001  squeue down: rely on mtime
                pass
        return self._jobs

    def _stale(self, p):
        try:
            st = os.stat(p)
            info = json.load(open(p))
        except (OSError, ValueError):
            return True
        if time.time() - st.st_mtime > STALE_S:
            return True
        job, rst = str(info.get("job")), int(info.get("restart", 0))
        if job == self.att["job"] and job != "-":
            return rst < int(self.att["restart"])               # this job was requeued: the old run is gone
        if job != "-" and self._jobs_t and job not in self._running_jobs():
            return True
        return False

    def claim(self, unit):
        p = os.path.join(self.d, unit)
        for _ in range(2):
            try:
                fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                with os.fdopen(fd, "w") as f:
                    json.dump(self.att, f)
                with self.lock:
                    self.held.add(p)
                return True
            except FileExistsError:
                self._running_jobs()
                if not self._stale(p):
                    return False
                try:
                    os.rename(p, f"{p}.dead.{self.att['tag']}")
                except OSError:
                    return False
        return False

    def touch(self, unit):
        try:
            os.utime(os.path.join(self.d, unit))
        except OSError:
            pass

    def release(self, unit):
        p = os.path.join(self.d, unit)
        with self.lock:
            self.held.discard(p)

    def _beat(self):
        while True:
            time.sleep(240)
            with self.lock:
                held = list(self.held)
            for p in held:
                try:
                    os.utime(p)
                except OSError:
                    pass


class Run:
    def __init__(self, a):
        self.a = a
        self.cfg = ROLES[a.role]
        dctx.TEMPLATE_KWARGS.update(self.cfg["template_extra"])     # the dict llm.py and render_ids read
        self.tok = load_tokenizer(a.tokenizer)
        self.solve = threading.Semaphore(a.solve_slots)
        self.lock = threading.Lock()
        self.n = {"done": 0, "failed": 0, "decisions": 0, "taken_over": 0}
        self.t0 = time.time()
        job = os.environ.get("SLURM_JOB_ID", "-")
        rst = os.environ.get("SLURM_RESTART_COUNT", "0")
        self.att = {"job": job, "restart": int(rst), "host": socket.gethostname(), "pid": os.getpid(),
                    "tag": f"{job}r{rst}_{socket.gethostname()}_{os.getpid()}", "t": time.time()}
        self.claims = Claims(os.path.join(a.out, "claims"), self.att)
        for d in ("runs", "C", "done"):
            os.makedirs(os.path.join(a.out, d), exist_ok=True)

    def actor(self, seed):
        a, s = self.a, self.cfg["sampling"]
        return LLMActor(a.base_url, "base", self.tok, answer_cap=1024, max_model_len=131072, seed=seed,
                        actor_id=a.actor_id, checkpoint=a.checkpoint, keep_token_ids=False, **s)

    def check_render(self, e):
        """The 27B's rendered prompt text must equal the student's (9B template, harness kwargs)."""
        if not self.a.ref_tokenizer:
            return
        ref = load_tokenizer(self.a.ref_tokenizer)
        env = make_env(e["family"])
        ep, mism = Episode.from_log([dict(r) for r in _records(os.path.join(self.a.pool, e["log"]))], env,
                                    upto=int(e["upto"]), resolve=False, branch=True, actor={"kind": "check"},
                                    method="lab27")
        msgs, _k, _n = fit_messages(ep, None, None, ep.think_budget, 1024)
        mine = self.tok.decode(render_ids(self.tok, shown_view(msgs)))
        saved = dict(dctx.TEMPLATE_KWARGS)
        dctx.TEMPLATE_KWARGS.clear()
        dctx.TEMPLATE_KWARGS.update({"preserve_thinking": False})
        theirs = ref.decode(render_ids(ref, msgs))
        dctx.TEMPLATE_KWARGS.clear()
        dctx.TEMPLATE_KWARGS.update(saved)
        if mine != theirs:
            i = next((j for j, (x, y) in enumerate(zip(mine, theirs)) if x != y), min(len(mine), len(theirs)))
            raise SystemExit(f"ABORT: rendered prompt differs from the student's at char {i}: "
                             f"{mine[max(0, i - 80):i + 120]!r} vs {theirs[max(0, i - 80):i + 120]!r}")
        print(f"render check: prompt text equals the student's ({len(mine)} chars, {e['sid']})", flush=True)

    def cont(self, ep, actor, unit, start_calls, n_dec, partial):
        while True:
            if ep.done:
                return "done", n_dec
            if ep.calls - start_calls >= K_CALLS:
                return "calls", n_dec
            if n_dec >= K_DEC:
                return "decisions", n_dec
            msgs, k_used, plen = fit_messages(ep, actor.count, actor.max_model_len, ep.think_budget,
                                              actor.answer_cap + len(actor.close_ids))
            ctx = context_record(msgs, k_used, plen)
            ctx.pop("messages", None)
            try:
                rep = actor.reply(shown_view(msgs) if self.a.role == "g27" else msgs, ep.think_budget,
                                  decision_seed(ep, actor.seed))
            except ContextOverflow:
                return "overflow", n_dec
            with self.solve:
                ep.step_reply(rep, context=ctx, actor=actor.meta)
            n_dec += 1
            tmp = f"{partial}.tmp{threading.get_ident()}"
            ep.write(tmp)
            os.replace(tmp, partial)
            self.claims.touch(unit)
            with self.lock:
                self.n["decisions"] += 1

    def task(self, e, j):
        a = self.a
        unit = f"{e['sid']}__{a.role}_{j}"
        final = os.path.join(a.out, "C", unit + ".jsonl")
        done_p = os.path.join(a.out, "done", unit + ".json")
        try:
            meta_p = os.path.join(a.out, "runs", unit + ".meta")
            meta = jload(meta_p)
            actor = self.actor(seed=self.cfg["seed0"] + j)
            env = make_env(e["family"])
            ep = None
            parts = sorted(glob.glob(os.path.join(a.out, "runs", unit + ".*.partial")))
            best = None
            for p in parts:                                   # resume the longest checkpoint of an earlier attempt
                try:
                    recs = list(read_log(p)[0])
                except Exception:                             # noqa: BLE001  torn checkpoint: skip it
                    continue
                if best is None or len(recs) > len(best[1]):
                    best = (p, recs)
            if meta and best:
                ep, mism = Episode.from_log(best[1], env, resolve=False)
                if mism:
                    ep = None
                else:
                    with self.lock:
                        self.n["taken_over"] += 1
            if ep is None:
                src, upto = os.path.join(a.pool, e["log"]), int(e["upto"])
                ep, mism = Episode.from_log([dict(r) for r in _records(src)], env, upto=upto, resolve=False,
                                            branch=True, actor=actor.meta, method=f"lab27_{a.role}")
                if mism:
                    jdump({"unit": unit, "final_fail": f"restore mismatch {mism[:2]}"}, done_p)
                    return
                meta = {"unit": unit, "sid": e["sid"], "role": a.role, "sample": j, "seed": actor.seed,
                        "src": src, "src_upto": upto, "start_calls": int(ep.calls), "start_decisions": len(ep.records),
                        "B": int(ep.B), "k_calls": K_CALLS, "k_dec_max": K_DEC, "episode_id": ep.episode_id,
                        "prefix_id": e["prefix_id"], "problem_id": e["problem_id"], "family_id": e["family_id"],
                        "remaining0": int(e["remaining"]), "s_P": e["s_P"], "sampling": self.cfg["sampling"],
                        "template_kwargs": dict(dctx.TEMPLATE_KWARGS), "tokenizer": a.tokenizer,
                        "started": time.time(), "attempt": self.att["tag"]}
                jdump(meta, meta_p)
            partial = os.path.join(a.out, "runs", f"{unit}.{self.att['tag']}.partial")
            tmp = f"{partial}.tmp{threading.get_ident()}"
            ep.write(tmp)
            os.replace(tmp, partial)
            n_dec = len(ep.records) - int(meta["start_decisions"])
            why, n_dec = self.cont(ep, actor, unit, int(meta["start_calls"]), n_dec, partial)
            out = os.path.join(a.out, "runs", f"{unit}.{self.att['tag']}.jsonl")
            ep.write(out)
            try:
                os.link(out, final)
            except FileExistsError:
                pass                                          # a duplicate attempt finished first: keep that one
            meta.update({"end": time.time(), "why": why, "n_dec": n_dec, "end_calls": int(ep.calls),
                         "calls_made": int(ep.calls) - int(meta["start_calls"]), "done": bool(ep.done),
                         "attempt_end": self.att["tag"]})
            jdump(meta, done_p)
            for p in glob.glob(os.path.join(a.out, "runs", unit + ".*.partial")):
                try:
                    os.remove(p)
                except OSError:
                    pass
            with self.lock:
                self.n["done"] += 1
        finally:
            self.claims.release(unit)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--role", required=True, choices=sorted(ROLES))
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--ref-tokenizer", default=None)
    ap.add_argument("--actor-id", default=None)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--conc", type=int, default=24)
    ap.add_argument("--solve-slots", type=int, default=4)
    ap.add_argument("--max-states", type=int, default=0)
    a = ap.parse_args()
    require_format_v2()
    states = [json.loads(l) for l in open(a.states, encoding="utf-8") if l.strip()]
    states.sort(key=lambda e: int(e["order"]))
    if a.max_states:
        states = states[:a.max_states]
    if os.path.exists(os.path.join(a.out, "ORDER_REVERSE")):    # a second site works from the end of the order
        states.reverse()
    R = Run(a)
    R.check_render(states[0])
    units = []
    for e in states:
        if a.role == "cs3" and e.get("hzn1"):
            continue                                          # stored hzn1 sibling paths serve as cs3 samples
        for j in R.cfg["samples"]:
            units.append((e, j))
    done = lambda e, j: os.path.exists(os.path.join(a.out, "done", f"{e['sid']}__{a.role}_{j}.json"))
    stop = os.path.join(a.out, "STOP")
    print(f"{a.role}: {len(units)} units over {len(states)} states, conc {a.conc}, solve slots {a.solve_slots}, "
          f"attempt {R.att['tag']}", flush=True)
    with ThreadPoolExecutor(a.conc) as ex:
        fut, last, idle0 = {}, 0.0, None
        while True:
            if not os.path.exists(stop):
                for e, j in units:
                    if len(fut) >= a.conc:
                        break
                    if done(e, j) or any(v == (e["sid"], j) for v in fut.values()):
                        continue
                    if R.claims.claim(f"{e['sid']}__{a.role}_{j}"):
                        fut[ex.submit(R.task, e, j)] = (e["sid"], j)
            left = sum(1 for e, j in units if not done(e, j))
            if not fut:
                if left == 0 or os.path.exists(stop):
                    break
                idle0 = idle0 or time.time()
                if time.time() - idle0 > STALE_S + 300:      # every claim of a dead run is stale by now: others hold the rest
                    print(f"{time.strftime('%F %T')} {a.role}: {left} units held by live claims elsewhere; exiting",
                          flush=True)
                    break
                time.sleep(120)                               # the rest is held by live claims: wait, then retry
                continue
            idle0 = None
            fin, _ = wait(list(fut), timeout=60, return_when=FIRST_COMPLETED)
            for f in fin:
                sid, j = fut.pop(f)
                try:
                    f.result()
                except Exception:                             # noqa: BLE001  endpoint / harness failure: retried later
                    R.n["failed"] += 1
                    print(f"FAILED {sid} {a.role}_{j}: {traceback.format_exc()[-1500:]}", flush=True)
            if time.time() - last > 300:
                last = time.time()
                print(f"{time.strftime('%F %T')} {a.role}: {json.dumps(R.n)} in flight {len(fut)} units left {left} "
                      f"elapsed {int(time.time() - R.t0)} s", flush=True)
    print(f"{time.strftime('%F %T')} {a.role}: finished pass: {json.dumps(R.n)}", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
