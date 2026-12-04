"""Teacher actor: DeepSeek-V4.1-Flash-1017 through OpenRouter, playing the
student's own harness (coldstart_format_v1 §2-3).

- messages are the shared build_messages list, byte-identical to what is
  stored with the decision (the row prefix is that stored list).
- Request: model deepseek/deepseek-v4.1-flash-1017 (teacher selection 12-03: other
  models through --model); provider pinned to one endpoint, or an ordered list of
  endpoints (default "deepinfra/fp8"; the first-party "deepseek" endpoint is excluded by
  the account's data policy) with allow_fallbacks
  false and require_parameters true; no tools; transforms []; temperature
  1.0; top_p 1.0; max_tokens >= 32k; reasoning.effort set per run (the pilot
  picks the highest of max/high/low at which >= 90% of first draws fit).
- Stored per draw: provider, model, id, finish_reason, usage (with cost),
  the reasoning (reasoning_details text blocks in order, else
  message.reasoning) and its block types, content, and the Qwen token counts
  used by acceptance. The request parameters are stored once per decision.
- A draw that is not accepted gets one free redraw at the same prefix, before
  anything executes and without a solver call; while the only failure is
  over-budget thinking, up to 4 redraws (format v2 #7). Episode.step_reply
  picks the draw to execute (accept.choose_draw).
- Each draw also stores the raw response JSON (format v2 #10); it holds no key.
- eval_only (coordinator 12-03 11:30, gpt-6.2-sol): an evaluation actor, never rows (actor kind
  'teacher_eval', which rows.build skips). The model returns no raw reasoning and none is requested
  (reasoning.exclude); acceptance drops the reasoning-text checks and counts the think budget on the
  usage's completion_tokens_details.reasoning_tokens (the rule travels with each reply as `acceptance`,
  so replay re-derives the executed draw). temperature / top_p None: omitted (endpoint default sampling).
- api 'openai' (coordinator 12-03 ~12:15, A3; owner accepted OpenAI's terms risk, GPT outputs may become
  training data): the OpenAI Responses API directly (key file ~/.openai_key), store false, reasoning
  effort only (no summary requested: only the visible output comes back), max_output_tokens = max_tokens,
  no temperature / top_p. Actor kind 'teacher'; acceptance as eval_only (no reasoning-text checks, think
  budget on output_tokens_details.reasoning_tokens). Cost per draw from OpenAI's list prices
  (OPENAI_PRICES, developers.openai.com/api/docs/pricing, read 12-03), stored in the draw's usage as
  `cost` with the rates used.
- The API key is read from key_file only. It is sent in the Authorization
  header and never logged, printed or stored.
"""

from __future__ import annotations

import os
import time
from typing import List, Optional

from .accept import DEFAULT_SPECIAL, choose_draw, over_budget_only
from .context import CLOSE_TEXT, MAX_MODEL_LEN, TEMPLATE_KWARGS, context_record, fit_messages, render_ids
from .llm import ContextOverflow, EndpointError, post_json

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENAI_URL = "https://api.openai.com/v1/responses"
# USD per 1M tokens, standard tier (developers.openai.com/api/docs/pricing, read 2026-12-03):
# short context (<= 272K input tokens) and long context: input, cached input, 30 m cache write, 12 h write, output
OPENAI_PRICES = {"gpt-6.2-sol": {"short": {"input": 2.00, "cached": 0.10, "write_30m": 2.50, "write_12h": 5.00,
                                           "output": 10.00},
                                 "long": {"input": 4.00, "cached": 0.20, "write_30m": 5.00, "write_12h": 10.00,
                                          "output": 15.00},
                                 "long_above_input_tokens": 272000}}


def openai_cost(model: str, usage: dict) -> dict:
    """List-price cost of one Responses API call from its usage (input_tokens includes cached and written)."""
    pr = OPENAI_PRICES[model]
    it = int(usage.get("input_tokens") or 0)
    ind = usage.get("input_tokens_details") or {}
    cached = int(ind.get("cached_tokens") or 0)
    wd = ind.get("cache_write_tokens_details") or {}
    w30, w12 = int(wd.get("ttl_30m_tokens") or 0), int(wd.get("ttl_12h_tokens") or 0)
    wr = int(ind.get("cache_write_tokens") or 0)
    if wr > w30 + w12:                       # write tokens without a ttl split: priced at the 30 m rate
        w30 += wr - w30 - w12
    tier = "long" if it > pr["long_above_input_tokens"] else "short"
    r = pr[tier]
    plain = max(0, it - cached - w30 - w12)
    ot = int(usage.get("output_tokens") or 0)
    usd = (plain * r["input"] + cached * r["cached"] + w30 * r["write_30m"] + w12 * r["write_12h"]
           + ot * r["output"]) / 1e6
    return {"usd": usd, "tier": tier, "rates_per_M": r, "tokens": {"input_plain": plain, "cached": cached,
                                                                 "write_30m": w30, "write_12h": w12, "output": ot}}
TEACHER_MODEL = "deepseek/deepseek-v4.1-flash-1017"
FREE_REDRAWS = 1            # for any failure
OVER_BUDGET_REDRAWS = 4     # while the only failure is over-budget thinking (format v2 #7)


class TeacherActor:
    def __init__(self, tokenizer, *, key_file: str = "~/.openrouter_key", model: str = TEACHER_MODEL,
                 provider: str = "deepinfra/fp8", effort: str = "high", max_tokens: int = 32768,
                 answer_cap: int = 1024, max_model_len: int = MAX_MODEL_LEN, temperature: Optional[float] = 1.0,
                 top_p: Optional[float] = 1.0, retry_window_s: float = 900.0, timeout_s: float = 1800.0,
                 eval_only: bool = False, api: str = "openrouter"):
        if max_tokens < 32768:
            raise ValueError("coldstart_format_v1 §2: max_tokens >= 32k")
        self.tok = tokenizer
        self.key_file = os.path.expanduser(key_file)
        self.answer_cap = answer_cap
        self.max_model_len = max_model_len
        # k is fitted exactly as the student will be served: the forced-close ids count too (format v2 #4)
        self.close_len = len(tokenizer.encode(CLOSE_TEXT, add_special_tokens=False))
        self.fit_cap = answer_cap + self.close_len
        self.retry_window_s, self.timeout_s = retry_window_s, timeout_s
        self.api = api
        if api == "openai":
            if model not in OPENAI_PRICES:
                raise ValueError(f"no OpenAI list price for {model}")
            self.params = {"model": model, "store": False, "max_output_tokens": max_tokens}
            if effort and effort != "default":
                self.params["reasoning"] = {"effort": effort}
            self.acceptance = {"reasoning_text": False, "think_count": "usage.reasoning_tokens"}
            self._finish_init(tokenizer, model, "openai-direct", answer_cap, max_model_len, eval_only)
            return
        order = [x.strip() for x in provider.split(",") if x.strip()] if isinstance(provider, str) else list(provider)
        self.params = {"model": model, "max_tokens": max_tokens, "transforms": [],
                       "provider": {"order": order, "allow_fallbacks": False, "require_parameters": True},
                       "usage": {"include": True}}
        if temperature is not None:
            self.params["temperature"] = temperature
        if top_p is not None:
            self.params["top_p"] = top_p
        if effort and effort != "default":       # 'default': the model's own template effort (no reasoning field)
            self.params["reasoning"] = {"effort": effort}
            if eval_only:
                self.params["reasoning"]["exclude"] = True
        self.acceptance = {"reasoning_text": False, "think_count": "usage.reasoning_tokens"} if eval_only else None
        self._finish_init(tokenizer, model, ",".join(order), answer_cap, max_model_len, eval_only)

    def _finish_init(self, tokenizer, model, where, answer_cap, max_model_len, eval_only):
        added = [v.content for v in getattr(tokenizer, "added_tokens_decoder", {}).values()]
        self.special = sorted(set(DEFAULT_SPECIAL) | {s for s in added if s.strip()})
        self.meta = {"kind": "teacher_eval" if eval_only else "teacher", "actor_id": f"{model}@{where}",
                     "api": self.api, "request_params": self.params,
                     "answer_cap": answer_cap, "max_model_len": max_model_len, "fit_extra_ids": self.close_len,
                     "render": "apply_chat_template", "chat_template_kwargs": dict(TEMPLATE_KWARGS),
                     "redraws": {"free": FREE_REDRAWS, "over_budget": OVER_BUDGET_REDRAWS}}
        if self.acceptance:
            self.meta["acceptance"] = self.acceptance
        if eval_only:
            self.meta["use"] = "evaluation only; never rows or training data"
        if self.api == "openai":
            self.meta["prices"] = {"source": "developers.openai.com/api/docs/pricing (read 2026-12-03)",
                                   "usd_per_M": OPENAI_PRICES[self.params["model"]]}

    def _auth(self) -> dict:
        with open(self.key_file, encoding="utf-8") as f:
            return {"Authorization": "Bearer " + f.read().strip()}

    def count(self, messages: List[dict]) -> int:
        return len(render_ids(self.tok, messages))

    def _draw_openai(self, messages: List[dict]) -> dict:
        t0 = time.time()
        body = dict(self.params, input=messages)
        wait, t_end = 10.0, time.time() + self.retry_window_s
        while True:
            r = post_json(OPENAI_URL, body, self._auth(), self.retry_window_s, self.timeout_s)
            if r.get("status") in ("completed", "incomplete"):
                break
            err = r.get("error") or {}
            msg = str(err.get("message") if isinstance(err, dict) else err)
            if time.time() + wait > t_end:
                raise EndpointError(f"response status {r.get('status')!r}: {msg[:300]}")
            time.sleep(wait)                         # a 'failed' response (server error): retry
            wait = min(120.0, wait * 1.5)
        out = r.get("output") or []
        types = [it.get("type") for it in out]
        content = "".join(c.get("text") or "" for it in out if it.get("type") == "message"
                          for c in (it.get("content") or []) if c.get("type") == "output_text")
        inc = (r.get("incomplete_details") or {}).get("reason")
        finish = "stop" if r.get("status") == "completed" else ("length" if inc == "max_output_tokens" else inc)
        u = dict(r.get("usage") or {})
        c = openai_cost(self.params["model"], u)
        u["cost"], u["cost_basis"] = c["usd"], {k: c[k] for k in ("tier", "rates_per_M", "tokens")}
        tt = len(self.tok.encode("\n</think>", add_special_tokens=False))
        at = len(self.tok.encode(content.strip() + "<|im_end|>", add_special_tokens=False))
        ut = (u.get("output_tokens_details") or {}).get("reasoning_tokens")
        return {"provider": "OpenAI (direct)", "model": r.get("model"), "id": r.get("id"),
                "finish_reason": finish, "native_finish_reason": r.get("status"),
                "usage": u, "reasoning": "", "reasoning_types": types, "content": content,
                "think_qwen_tokens": tt, "answer_qwen_tokens": at, "think_usage_tokens": ut,
                "latency_s": round(time.time() - t0, 2), "error": None, "raw_response": r}

    def draw(self, messages: List[dict]) -> dict:
        if self.api == "openai":
            return self._draw_openai(messages)
        t0 = time.time()
        body = dict(self.params, messages=messages)
        wait, t_end = 10.0, time.time() + self.retry_window_s
        while True:
            r = post_json(OPENROUTER_URL, body, self._auth(), self.retry_window_s, self.timeout_s)
            if r.get("choices"):
                break
            err = r.get("error") or {}
            code = err.get("code") if isinstance(err, dict) else None
            msg = str(err.get("message") if isinstance(err, dict) else err)
            retryable = code in (408, 429, 500, 502, 503, 504) or "timed out" in msg.lower() or "in_flight_budget" in msg
            if not retryable or time.time() + wait > t_end:   # an in-body provider error (e.g. 504 timeout): retry
                raise EndpointError(f"no choices in the response: {str(r.get('error'))[:300]}")
            time.sleep(wait)
            wait = min(120.0, wait * 1.5)
        ch = r["choices"][0]
        msg = ch.get("message") or {}
        details = msg.get("reasoning_details") or []
        types = [d.get("type") for d in details]
        texts = [d.get("text") or "" for d in details if d.get("type") == "reasoning.text"]
        reasoning = "".join(texts) if texts else (msg.get("reasoning") or "")
        content = msg.get("content") or ""
        tt = len(self.tok.encode(reasoning.strip() + "\n</think>", add_special_tokens=False))
        at = len(self.tok.encode(content.strip() + "<|im_end|>", add_special_tokens=False))
        ut = ((r.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens")
        return {"provider": r.get("provider"), "model": r.get("model"), "id": r.get("id"),
                "finish_reason": ch.get("finish_reason"), "native_finish_reason": ch.get("native_finish_reason"),
                "usage": r.get("usage"), "reasoning": reasoning, "reasoning_types": types, "content": content,
                "think_qwen_tokens": tt, "answer_qwen_tokens": at, "think_usage_tokens": ut, "latency_s": round(time.time() - t0, 2),
                "error": None, "raw_response": r}

    def reply(self, messages: List[dict], ep) -> dict:
        rep = {"draws": [], "answer_cap": self.answer_cap, "special_strings": self.special,
               "request_params": self.params}
        if self.acceptance:
            rep["acceptance"] = self.acceptance
        rep["draws"].append(self.draw(messages))
        redraws = 0
        while True:
            _i, ok, v = choose_draw(rep, len(ep.nodes), ep.think_budget, ep.grammar)
            if ok:
                break
            if over_budget_only(v[-1]["failures"]) and redraws < OVER_BUDGET_REDRAWS:
                pass
            elif redraws < FREE_REDRAWS:
                pass
            else:
                break
            rep["draws"].append(self.draw(messages))        # redraw at the same prefix
            redraws += 1
        rep["cost"] = sum(((d.get("usage") or {}).get("cost") or 0.0) for d in rep["draws"])
        return rep


def run_teacher_episode(ep, teacher: TeacherActor, max_new_calls: Optional[int] = None, on_decision=None):
    start = ep.calls
    while not ep.done and (max_new_calls is None or ep.calls - start < max_new_calls):
        msgs, k, n = fit_messages(ep, teacher.count, teacher.max_model_len, ep.think_budget, teacher.fit_cap)
        if n is not None and n + ep.think_budget + teacher.fit_cap > teacher.max_model_len:
            ep.fail(f"ContextOverflow: prompt {n} tokens with k=0 does not fit max_model_len {teacher.max_model_len}")
            break
        ctx = context_record(msgs, k, n)
        try:
            rep = teacher.reply(msgs, ep)
        except (EndpointError, ContextOverflow) as e:
            ep.fail(f"{type(e).__name__}: {e}")
            break
        rec = ep.step_reply(rep, context=ctx, actor=teacher.meta)
        if on_decision:
            on_decision(rec)
    return ep
