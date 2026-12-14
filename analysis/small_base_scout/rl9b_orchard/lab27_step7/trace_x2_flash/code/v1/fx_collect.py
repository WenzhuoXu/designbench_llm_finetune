# fx_collect.py = flash_collect_t1c.py (draft 6ae899f9) + make_collect.py's five changes (12-14).
# flash_collect_t1c.py = lab27_collect_t1c.py (md5 d126e8b4) with ONE change (owner 12-14): the stronger-model reply comes from
# OpenRouter model deepseek/deepseek-v4.1-flash-1017 instead of the local Qwen3.8-27B server. Unit, claim, checkpoint and file
# layout, state restore, prompt (fit_messages + shown_view), window (6 counted calls / 12 decisions), samples per state (2),
# simulator and harness are the 27B unit's. The units keep the stronger-model slot name of the scorer: <sid>__g27_<j>.
"""Stronger-model units of a T1pub state list through OpenRouter (DeepSeek V4.1 Flash), in the 27B unit's files.

Request (the Flash teacher loop's, dopt/teacher.py as run for flash9b on T1): model deepseek/deepseek-v4.1-flash-1017,
provider order [deepinfra/fp8], allow_fallbacks false, require_parameters true, transforms [], temperature 1, top_p 1,
max_tokens 32768, reasoning.effort from --effort (the cold-start pilot rule), usage.include true. No tools, no seed, no user / title / referer fields. One draw
per decision (the 27B unit has no redraw either).

Reply record = the student reply record of dopt/llm.py (what Episode.step_reply, lab27_score.py and build_rows_t1c.py read):
  reasoning   the reasoning the API returns openly: the reasoning.text blocks of message.reasoning_details in order, else
              message.reasoning; verbatim, never truncated; "" when any block is not open text (api.reasoning_withheld)
              or the reply holds DeepSeek special-token text (api.provider_artefact)
  answer      message.content, stripped
  think_end 'closed', forced_close False (the API reply is never force-closed); think_tokens = 9B tokens of the stripped
  reasoning; finish_reason = the API's; prompt_tokens = 9B tokens of the fitted messages; answer_tokens = 9B tokens of
  answer + '<|im_end|>'
  api         {provider, model (as answered), requested_model, id, native_finish_reason, reasoning_types,
               think_qwen_tokens (9B tokens of reasoning + '\\n</think>'), answer_qwen_tokens, over_think_budget,
               over_answer_cap, request_params}
  usage       [the API usage object, with cost]; raw_response: the response JSON (holds no key)
A reply whose reasoning is longer than the think budget still plays (its action is the model's move), and is never a row:
build_rows_t1c.py step A5 drops it on the 9B token count.

Money: every HTTP answer that carries usage is one ledger line (ts, unit, decision, id, provider, model, prompt, completion,
reasoning and cached tokens, cost USD, finish, latency). Spent = max(ledger total, key usage read from /api/v1/key minus the
baseline). A state is admitted (both samples) only while spent + the projected cost of the units in flight + of the two
new units fits the cap; a call is refused when spent + reserved calls would pass the cap (the unit keeps its decision
checkpoint and is resumed by a later run). The key is read from the key file for each request and goes only into the
Authorization header.

  PYTHONPATH=<harness> python flash_collect_t1c.py --states S.jsonl --pool POOL --out RUN --tokenizer 9B_DIR \\
      --ledger LEDGER.tsv --usage0 USD --cap USD [--conc C --solve-slots K --sids a,b --max-states N]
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
import urllib.error
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from dopt import context as dctx
from dopt.context import CLOSE_TEXT, context_record, fit_messages, render_ids
from dopt.episode import Episode
from dopt.families import make_env
from dopt.fmt import require_format_v2
from dopt.llm import ContextOverflow, EndpointError, load_tokenizer, post_json
from dopt.replay import read_log

K_CALLS, K_DEC = 6, 12
STALE_S = 1200
ROLE = "g27"                                  # the scorer's stronger-model slot
SAMPLES = [0, 1]
MODEL = "deepseek/deepseek-v4.1-flash-1017"
PROVIDER_ORDER = ["deepinfra/fp8"]
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
KEY_URL = "https://openrouter.ai/api/v1/key"
PARAMS = {"model": MODEL, "max_tokens": 32768, "transforms": [],
          "provider": {"order": PROVIDER_ORDER, "allow_fallbacks": False, "require_parameters": True},
          "usage": {"include": True}, "temperature": 1.0, "top_p": 1.0, "reasoning": {"effort": None}}   # set by --effort
ANSWER_CAP, MAX_MODEL_LEN = 1024, 131072
CALL_MAX_USD = 0.012                          # one call at the request's limits: 32,768 out + ~130k in at the page price
PAY_WAIT_S = 1800                             # HTTP 402 for this long: halt (reported, not worked around)


class CapReached(RuntimeError):
    pass


class Halt(RuntimeError):
    pass


def jdump(obj, path):
    tmp = f"{path}.tmp{os.getpid()}_{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, sort_keys=True)
    os.replace(tmp, path)


def jload(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def shown_view(msgs):
    """lab27_collect_t1c.py shown_view, unchanged: past assistant turns as the student's template shows them (content
    after the last '</think>', leading newlines stripped). The stored context record stays that of the unchanged messages."""
    out = []
    for m in msgs:
        c = m.get("content")
        if m.get("role") == "assistant" and isinstance(c, str) and "</think>" in c:
            m = dict(m, content=c.split("</think>")[-1].lstrip("\n"))
        out.append(m)
    return out


@functools.lru_cache(maxsize=512)
def _records(path):
    return tuple(read_log(path)[0])


class Money:
    """Ledger, cap and admission. All amounts USD from the API's own usage fields."""

    def __init__(self, ledger, cap, usage0, key_file, out):
        self.ledger, self.cap, self.usage0, self.key_file, self.out = ledger, float(cap), float(usage0), key_file, out
        self.lock = threading.Lock()
        self.spent_ledger, self.n_calls, self.tok_in, self.tok_out = 0.0, 0, 0, 0
        if os.path.exists(ledger):
            for l in open(ledger, encoding="utf-8"):
                c = l.rstrip("\n").split("\t")
                if len(c) >= 11 and not l.startswith("#"):
                    self.spent_ledger += float(c[10])
                    self.n_calls += 1
                    self.tok_in += int(c[6])
                    self.tok_out += int(c[7])
        self.key_spent, self.key_t = 0.0, 0.0
        self.reserved = 0                      # calls in flight
        self.dec_cost_sum, self.dec_n = 0.0, 0
        self.first_402 = None
        self.halt = None
        self.read_key(force=True)

    def auth(self):
        with open(self.key_file, encoding="utf-8") as f:
            return {"Authorization": "Bearer " + f.read().strip()}

    def read_key(self, force=False):
        if not force and time.time() - self.key_t < 60:
            return
        try:
            req = urllib.request.Request(KEY_URL, headers=self.auth())
            d = json.loads(urllib.request.urlopen(req, timeout=30).read())["data"]
            with self.lock:
                self.key_spent = float(d.get("usage") or 0.0) - self.usage0
                self.key_t = time.time()
                self.key_remaining = d.get("limit_remaining")
        except Exception as e:                                  # noqa: BLE001  the ledger still counts
            self.key_t = time.time() if not force else 0.0
            print(f"{time.strftime('%F %T')} key read failed: {type(e).__name__}", flush=True)

    @property
    def spent(self):
        return max(self.spent_ledger, self.key_spent)

    def mean_dec(self):
        return (self.dec_cost_sum / self.dec_n) if self.dec_n >= 20 else max(0.005, self.dec_cost_sum / max(1, self.dec_n))

    def admit_state(self, left_in_flight_decisions, n_new_units):
        """Room for the decisions still expected of the units in flight plus 9 decisions for each new unit (x1.2)."""
        with self.lock:
            need = (left_in_flight_decisions + 9 * n_new_units) * self.mean_dec() * 1.2
            return self.spent + need <= self.cap

    def reserve_call(self):
        with self.lock:
            if self.halt:
                raise Halt(self.halt)
            if self.spent + (self.reserved + 1) * CALL_MAX_USD > self.cap:
                raise CapReached(f"spent {self.spent:.4f} + {self.reserved + 1} reserved calls would pass the cap {self.cap}")
            self.reserved += 1

    def release_call(self):
        with self.lock:
            self.reserved -= 1

    def book(self, unit, t, r, latency, finish):
        u = (r.get("usage") or {}) if isinstance(r, dict) else {}
        if not u:
            return 0.0
        cost = float(u.get("cost") or 0.0)
        ctd = u.get("completion_tokens_details") or {}
        ptd = u.get("prompt_tokens_details") or {}
        line = "\t".join(str(x) for x in (
            time.strftime("%Y-%m-%dT%H:%M:%S"), unit, t, r.get("id"), r.get("provider"), r.get("model"),
            int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0), int(ctd.get("reasoning_tokens") or 0),
            int(ptd.get("cached_tokens") or 0), f"{cost:.8f}", finish, f"{latency:.1f}"))
        with self.lock:
            with open(self.ledger, "a", encoding="utf-8", newline="\n") as f:
                f.write(line + "\n")
            self.spent_ledger += cost
            self.n_calls += 1
            self.tok_in += int(u.get("prompt_tokens") or 0)
            self.tok_out += int(u.get("completion_tokens") or 0)
        return cost

    def pay_wait(self, what):
        """HTTP 402 (no credit / in-flight budget): wait for the top-up; halt after PAY_WAIT_S of it."""
        with self.lock:
            self.first_402 = self.first_402 or time.time()
            waited = time.time() - self.first_402
            if waited > PAY_WAIT_S:
                self.halt = f"HTTP 402 for {int(waited)} s: {what[:200]}"
                jdump({"t": time.strftime("%F %T"), "halt": self.halt}, os.path.join(self.out, "HALT_402.json"))
                raise Halt(self.halt)
        time.sleep(60)

    def paid_ok(self):
        with self.lock:
            self.first_402 = None


class FlashActor:
    def __init__(self, tok, money, sample):
        self.tok, self.money, self.sample = tok, money, sample
        self.answer_cap, self.max_model_len = ANSWER_CAP, MAX_MODEL_LEN
        self.close_ids = tok.encode(CLOSE_TEXT, add_special_tokens=False)      # counted when fitting k, as for the student
        self.seed = None
        self.meta = {"kind": "llm", "actor_id": f"{MODEL}@{','.join(PROVIDER_ORDER)} (OpenRouter)", "model": MODEL,
                     "checkpoint": None, "base_url": OPENROUTER_URL, "api": "openrouter", "request_params": PARAMS,
                     "sampling": {"temperature": PARAMS["temperature"], "top_p": PARAMS["top_p"]},
                     "answer_cap": ANSWER_CAP, "max_model_len": MAX_MODEL_LEN, "seed": None, "sample": sample,
                     "think_mode": "api reasoning, one draw, no forced close, never truncated",
                     "render": "provider chat template from the messages (shown_view); student counts by apply_chat_template",
                     "chat_template_kwargs": dict(dctx.TEMPLATE_KWARGS)}

    def count(self, messages):
        return len(render_ids(self.tok, messages))

    def _post(self, body, unit, t):
        wait_s, t_end = 10.0, time.time() + 900.0
        while True:
            t0 = time.time()
            try:
                r = post_json(OPENROUTER_URL, body, self.money.auth(), 900.0, 1800.0)
            except EndpointError as e:
                if "HTTP 402" in str(e):
                    self.money.pay_wait(str(e))
                    t_end = time.time() + 900.0
                    continue
                raise
            if r.get("choices"):
                self.money.paid_ok()
                return r, time.time() - t0
            self.money.book(unit, t, r, time.time() - t0, "no_choices")
            err = r.get("error") or {}
            code = err.get("code") if isinstance(err, dict) else None
            msg = str(err.get("message") if isinstance(err, dict) else err)
            if code == 402 or "in_flight_budget" in msg:
                self.money.pay_wait(msg)
                t_end = time.time() + 900.0
                continue
            retryable = code in (408, 429, 500, 502, 503, 504) or "timed out" in msg.lower()
            if not retryable or time.time() + wait_s > t_end:
                raise EndpointError(f"no choices in the response: {str(r.get('error'))[:300]}")
            time.sleep(wait_s)
            wait_s = min(120.0, wait_s * 1.5)

    def reply(self, messages, think_budget, unit, t):
        t0 = time.time()
        P = render_ids(self.tok, messages)
        if len(P) + think_budget + len(self.close_ids) + self.answer_cap > self.max_model_len:
            raise ContextOverflow(f"prompt {len(P)} + think {think_budget} + answer {self.answer_cap} "
                                  f"> max_model_len {self.max_model_len}")
        self.money.reserve_call()
        try:
            r, lat = self._post(dict(PARAMS, messages=shown_view(messages)), unit, t)
        finally:
            self.money.release_call()
        ch = r["choices"][0]
        msg = ch.get("message") or {}
        details = msg.get("reasoning_details") or []
        types = [d.get("type") for d in details]
        texts = [d.get("text") or "" for d in details if d.get("type") == "reasoning.text"]
        open_ok = all(t == "reasoning.text" for t in types)
        reasoning = ("".join(texts) if texts else (msg.get("reasoning") or "")) if open_ok else ""
        answer = (msg.get("content") or "").strip()
        artefact = "\uff5c" in reasoning or "\uff5c" in answer      # DeepSeek special-token text (fullwidth bar)
        if artefact:
            reasoning = ""
        cost = self.money.book(unit, t, r, lat, ch.get("finish_reason"))
        with self.money.lock:
            self.money.dec_cost_sum += cost
            self.money.dec_n += 1
        tq = len(self.tok.encode(reasoning.strip() + "\n</think>", add_special_tokens=False))
        at = len(self.tok.encode(answer + "<|im_end|>", add_special_tokens=False))
        return {"model": r.get("model") or MODEL, "seed": None, "latency_s": round(time.time() - t0, 3),
                "reasoning": reasoning, "answer": answer, "think_end": "closed",
                "think_tokens": len(self.tok.encode(reasoning.strip(), add_special_tokens=False)),
                "think_budget": think_budget, "forced_close": False, "finish_reason": ch.get("finish_reason"),
                "prompt_tokens": len(P), "answer_tokens": at, "ids_method": ["api", "api"], "usage": [r.get("usage")],
                "server": OPENROUTER_URL, "error": None,
                "api": {"provider": r.get("provider"), "model": r.get("model"), "requested_model": MODEL,
                        "id": r.get("id"), "native_finish_reason": ch.get("native_finish_reason"),
                        "reasoning_types": types, "reasoning_from": "reasoning_details" if texts else "message.reasoning",
                        "reasoning_withheld": not open_ok, "provider_artefact": artefact,
                        "think_qwen_tokens": tq, "answer_qwen_tokens": at, "over_think_budget": tq > think_budget,
                        "over_answer_cap": at > self.answer_cap, "request_params": PARAMS},
                "raw_response": r}


class Claims:
    """lab27_collect_t1c.py Claims, unchanged."""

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
            return rst < int(self.att["restart"])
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
    def __init__(self, a, money):
        self.a, self.money = a, money
        self.tok = load_tokenizer(a.tokenizer)
        self.solve = threading.Semaphore(a.solve_slots)
        self.lock = threading.Lock()
        self.n = {"done": 0, "failed": 0, "decisions": 0, "taken_over": 0, "cap_stopped": 0}
        self.prog = {}                                         # unit -> decisions made (admission projection)
        self.t0 = time.time()
        job = os.environ.get("SLURM_JOB_ID", "-")
        rst = os.environ.get("SLURM_RESTART_COUNT", "0")
        self.att = {"job": job, "restart": int(rst), "host": socket.gethostname(), "pid": os.getpid(),
                    "tag": f"{job}r{rst}_{socket.gethostname()}_{os.getpid()}", "t": time.time()}
        self.claims = Claims(os.path.join(a.out, "claims"), self.att)
        for d in ("runs", "C", "done"):
            os.makedirs(os.path.join(a.out, d), exist_ok=True)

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
                rep = actor.reply(msgs, ep.think_budget, unit, len(ep.records))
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
                self.prog[unit] = n_dec

    def task(self, e, j):
        a = self.a
        unit = f"{e['sid']}__{ROLE}_{j}"
        final = os.path.join(a.out, "C", unit + ".jsonl")
        done_p = os.path.join(a.out, "done", unit + ".json")
        try:
            meta_p = os.path.join(a.out, "runs", unit + ".meta")
            meta = jload(meta_p)
            actor = FlashActor(self.tok, self.money, j)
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
                                            branch=True, actor=actor.meta, method=f"lab27_{ROLE}")
                if mism:
                    jdump({"unit": unit, "final_fail": f"restore mismatch {mism[:2]}"}, done_p)
                    return
                meta = {"unit": unit, "sid": e["sid"], "role": ROLE, "sample": j, "seed": None,
                        "src": src, "src_upto": upto, "start_calls": int(ep.calls), "start_decisions": len(ep.records),
                        "B": int(ep.B), "k_calls": K_CALLS, "k_dec_max": K_DEC, "episode_id": ep.episode_id,
                        "prefix_id": e["prefix_id"], "problem_id": e["problem_id"], "family_id": e["family_id"],
                        "remaining0": int(e["remaining"]), "s_P": e["s_P"],
                        "sampling": {"temperature": PARAMS["temperature"], "top_p": PARAMS["top_p"]},
                        "model": MODEL, "provider_order": PROVIDER_ORDER, "request_params": PARAMS,
                        "template_kwargs": dict(dctx.TEMPLATE_KWARGS), "tokenizer": a.tokenizer,
                        "started": time.time(), "attempt": self.att["tag"]}
                jdump(meta, meta_p)
            partial = os.path.join(a.out, "runs", f"{unit}.{self.att['tag']}.partial")
            tmp = f"{partial}.tmp{threading.get_ident()}"
            ep.write(tmp)
            os.replace(tmp, partial)
            n_dec = len(ep.records) - int(meta["start_decisions"])
            with self.lock:
                self.prog[unit] = n_dec
            try:
                why, n_dec = self.cont(ep, actor, unit, int(meta["start_calls"]), n_dec, partial)
            except CapReached as ex:
                with self.lock:
                    self.n["cap_stopped"] += 1
                print(f"{time.strftime('%F %T')} CAP {unit}: {ex} (checkpoint kept, {len(ep.records) - int(meta['start_decisions'])} decisions)",
                      flush=True)
                return
            out = os.path.join(a.out, "runs", f"{unit}.{self.att['tag']}.jsonl")
            ep.write(out)
            try:
                os.link(out, final)
            except FileExistsError:
                pass                                          # a duplicate attempt finished first: keep that one
            provs = sorted({((r.get("reply") or {}).get("api") or {}).get("provider") or "?"
                            for r in ep.records[int(meta["start_decisions"]):]})
            meta.update({"end": time.time(), "why": why, "n_dec": n_dec, "end_calls": int(ep.calls),
                         "calls_made": int(ep.calls) - int(meta["start_calls"]), "done": bool(ep.done),
                         "providers_answered": provs, "attempt_end": self.att["tag"]})
            jdump(meta, done_p)
            for p in glob.glob(os.path.join(a.out, "runs", unit + ".*.partial")):
                try:
                    os.remove(p)
                except OSError:
                    pass
            with self.lock:
                self.n["done"] += 1
        finally:
            with self.lock:
                self.prog.pop(unit, None)
            self.claims.release(unit)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--usage0", type=float, required=True, help="key usage (USD) before this task's first call")
    ap.add_argument("--cap", type=float, required=True, help="USD of new usage allowed in total (ledger and key)")
    ap.add_argument("--key-file", default=os.path.expanduser("~/.openrouter_key"))
    ap.add_argument("--conc", type=int, default=48)
    ap.add_argument("--solve-slots", type=int, default=20)
    ap.add_argument("--max-states", type=int, default=0)
    ap.add_argument("--sids", default="")
    ap.add_argument("--effort", required=True, choices=("max", "xhigh", "high", "medium", "low"))
    a = ap.parse_args()
    PARAMS["reasoning"]["effort"] = a.effort
    require_format_v2()
    states = [json.loads(l) for l in open(a.states, encoding="utf-8") if l.strip()]
    states.sort(key=lambda e: int(e["order"]))
    if a.sids:
        want = set(a.sids.split(","))
        states = [e for e in states if e["sid"] in want]
    if a.max_states:
        states = states[:a.max_states]
    os.makedirs(a.out, exist_ok=True)
    money = Money(a.ledger, a.cap, a.usage0, a.key_file, a.out)
    R = Run(a, money)
    done = lambda e, j: os.path.exists(os.path.join(a.out, "done", f"{e['sid']}__{ROLE}_{j}.json"))
    stop = os.path.join(a.out, "STOP")
    n_units = len(states) * len(SAMPLES)
    print(f"flash {MODEL} via {PROVIDER_ORDER}: {n_units} units over {len(states)} states, conc {a.conc}, solve slots "
          f"{a.solve_slots}, cap {a.cap} USD, spent so far {money.spent:.4f} (ledger {money.spent_ledger:.4f}, key "
          f"{money.key_spent:.4f}), attempt {R.att['tag']}", flush=True)
    cap_closed = False
    with ThreadPoolExecutor(a.conc) as ex:
        fut, last, idle0 = {}, 0.0, None
        while True:
            money.read_key()
            if not os.path.exists(stop) and not money.halt and not cap_closed:
                for e in states:
                    todo = [j for j in SAMPLES if not done(e, j) and not any(v == (e["sid"], j) for v in fut.values())]
                    if not todo:
                        continue
                    if len(fut) + len(todo) > a.conc:
                        break
                    with R.lock:
                        left = sum(max(1, 9 - d) for d in R.prog.values()) + 9 * max(0, len(fut) - len(R.prog))
                    if not money.admit_state(left, len(todo)):
                        cap_closed = True
                        print(f"{time.strftime('%F %T')} CAP: no room for another state (spent {money.spent:.4f} of "
                              f"{a.cap}, mean per decision {money.mean_dec():.5f}, {len(fut)} units in flight); "
                              f"next state {e['sid']} not started", flush=True)
                        break
                    for j in todo:
                        if R.claims.claim(f"{e['sid']}__{ROLE}_{j}"):
                            fut[ex.submit(R.task, e, j)] = (e["sid"], j)
            left_u = sum(1 for e in states for j in SAMPLES if not done(e, j))
            if not fut:
                if left_u == 0 or os.path.exists(stop) or money.halt or cap_closed:
                    break
                idle0 = idle0 or time.time()
                if time.time() - idle0 > STALE_S + 300:
                    print(f"{time.strftime('%F %T')} {left_u} units held by live claims elsewhere; exiting", flush=True)
                    break
                time.sleep(120)
                continue
            idle0 = None
            fin, _ = wait(list(fut), timeout=30, return_when=FIRST_COMPLETED)
            for f in fin:
                sid, j = fut.pop(f)
                try:
                    f.result()
                except Halt as ex_:
                    print(f"{time.strftime('%F %T')} HALT {sid} {ROLE}_{j}: {ex_}", flush=True)
                except Exception:                             # noqa: BLE001  endpoint / harness failure: retried later
                    R.n["failed"] += 1
                    print(f"FAILED {sid} {ROLE}_{j}: {traceback.format_exc()[-1500:]}", flush=True)
                    if R.n["failed"] > 40 + R.n["done"]:
                        money.halt = money.halt or "more failed unit attempts than finished units + 40"
            if R.n["cap_stopped"]:
                cap_closed = True
            if time.time() - last > 300:
                last = time.time()
                print(f"{time.strftime('%F %T')} {json.dumps(R.n)} in flight {len(fut)} units left {left_u} spent "
                      f"{money.spent:.4f} (ledger {money.spent_ledger:.4f}, key {money.key_spent:.4f}) calls "
                      f"{money.n_calls} tok in {money.tok_in} out {money.tok_out} elapsed {int(time.time() - R.t0)} s",
                      flush=True)
    money.read_key(force=True)
    end = {"t": time.strftime("%F %T"), "counts": R.n, "units_left": sum(1 for e in states for j in SAMPLES if not done(e, j)),
           "states": len(states), "spent": money.spent, "spent_ledger": money.spent_ledger, "spent_key": money.key_spent,
           "cap": a.cap, "cap_closed": cap_closed, "halt": money.halt, "api_calls_ledger": money.n_calls,
           "tokens_in": money.tok_in, "tokens_out": money.tok_out, "elapsed_s": int(time.time() - R.t0),
           "attempt": R.att["tag"]}
    jdump(end, os.path.join(a.out, f"pass_{R.att['tag']}.json"))
    print(f"{time.strftime('%F %T')} finished pass: {json.dumps(end)}", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
