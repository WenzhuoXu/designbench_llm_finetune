"""Student actor on a vLLM OpenAI-compatible server (Qwen3.8-27B with thinking is
the measurement setting; the same path serves the base comparator).

Prompt: the shared build_messages, rendered client-side by the shared
render_ids (coldstart_format_v1 §1), so measurement, RL and SFT rows see the
same ids. Thinking budget (spec_v1 §10, the kshot3 form): forced close.
  1. think: /v1/completions from the prompt ids, up to think_budget tokens,
     stopping at the '</think>' id. think_end is 'closed', 'budget' or 'im_end'.
  2. answer: continued from token ids, never retokenised text: prompt ids +
     think ids + ('</think>' when the sample closed it, otherwise the forced
     close ids of '\\n</think>\\n\\n', not sampled, weight 0 in training), up to
     answer_cap tokens.
Endpoint failures and context overflow are not the model's calls: they raise,
and the runner ends the episode as failed (logged, not scored).
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
import zlib
from typing import List, Optional

from .context import CLOSE_TEXT, MAX_MODEL_LEN, TEMPLATE_KWARGS, context_record, fit_messages, render_ids

# CLOSE_TEXT and MAX_MODEL_LEN live in context.py (one definition for every actor)


class EndpointError(RuntimeError):
    pass


class ContextOverflow(RuntimeError):
    pass


def load_tokenizer(path: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path)


def post_json(url: str, body: dict, headers: dict, retry_window_s: float, timeout_s: float) -> dict:
    t_end, wait = time.time() + retry_window_s, 5.0
    while True:
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json", **headers})
            with urllib.request.urlopen(req, timeout=timeout_s) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:2000]
            if e.code == 400 and ("maximum context length" in msg or "max_model_len" in msg
                                  or "context length" in msg):
                raise ContextOverflow(msg)
            if e.code < 500 and e.code not in (408, 429):
                raise EndpointError(f"HTTP {e.code}: {msg}")
            err = f"HTTP {e.code}: {msg[:300]}"
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
            err = f"{type(e).__name__}: {e}"
        if time.time() > t_end:
            raise EndpointError(f"unreachable for {retry_window_s:.0f} s: {err}")
        time.sleep(wait)
        wait = min(60.0, wait * 1.5)


class LLMActor:
    def __init__(self, base_url: str, model: str, tokenizer, *, answer_cap: int = 1024,
                 max_model_len: int = MAX_MODEL_LEN, temperature: float = 0.6, top_p: float = 0.95,
                 top_k: int = 20, min_p: float = 0.0, seed: int = 0, actor_id: Optional[str] = None,
                 checkpoint: Optional[str] = None, keep_token_ids: bool = True,
                 retry_window_s: float = 1800.0, timeout_s: float = 6 * 3600):
        self.root = base_url.rstrip("/")
        if self.root.endswith("/v1"):
            self.root = self.root[:-3]
        self.model = model
        self.tok = tokenizer
        self.answer_cap = answer_cap
        self.max_model_len = max_model_len
        self.sampling = {"temperature": temperature, "top_p": top_p, "top_k": top_k, "min_p": min_p}
        self.seed = seed
        self.keep_ids = keep_token_ids
        self.retry_window_s, self.timeout_s = retry_window_s, timeout_s
        self.think_end = tokenizer.convert_tokens_to_ids("</think>")
        self.im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.close_ids = tokenizer.encode(CLOSE_TEXT, add_special_tokens=False)
        self.meta = {"kind": "llm", "actor_id": actor_id or model, "model": model, "checkpoint": checkpoint,
                     "base_url": base_url, "sampling": self.sampling, "answer_cap": answer_cap,
                     "max_model_len": max_model_len, "seed": seed, "think_mode": "forced_close_kshot3",
                     "close_text": CLOSE_TEXT, "render": "apply_chat_template",
                     "chat_template_kwargs": dict(TEMPLATE_KWARGS)}

    def count(self, messages: List[dict]) -> int:
        return len(render_ids(self.tok, messages))

    def _complete(self, prompt_ids: List[int], max_tokens: int, seed: int, stop_ids: List[int]) -> dict:
        body = {"model": self.model, "prompt": prompt_ids, "max_tokens": max_tokens, "seed": seed,
                **self.sampling, "stop_token_ids": stop_ids, "skip_special_tokens": False,
                "include_stop_str_in_output": True, "return_token_ids": True}
        r = post_json(self.root + "/v1/completions", body, {}, self.retry_window_s, self.timeout_s)
        ch = r["choices"][0]
        ids = ch.get("token_ids")
        method = "server"
        if ids is None:          # older servers: retokenise the text (logged)
            ids = self.tok.encode(ch.get("text") or "", add_special_tokens=False)
            method = "retokenised"
        return {"text": ch.get("text") or "", "ids": list(ids), "finish": ch.get("finish_reason"),
                "stop_reason": ch.get("stop_reason"), "ids_method": method, "usage": r.get("usage")}

    def reply(self, messages: List[dict], think_budget: int, seed: int) -> dict:
        t0 = time.time()
        P = render_ids(self.tok, messages)
        if len(P) + think_budget + len(self.close_ids) + self.answer_cap > self.max_model_len:
            raise ContextOverflow(f"prompt {len(P)} + think {think_budget} + answer {self.answer_cap} "
                                  f"> max_model_len {self.max_model_len}")
        th = self._complete(P, think_budget, seed, [self.think_end])
        tids = th["ids"]
        if tids and tids[-1] == self.think_end:
            end, tids, close = "closed", tids[:-1], [self.think_end]
        elif th["finish"] == "stop" and th["stop_reason"] == self.think_end:
            end, close = "closed", [self.think_end]
        elif th["finish"] == "length":
            end, close = "budget", list(self.close_ids)
        else:
            end, close = "im_end", list(self.close_ids)
            if tids and tids[-1] == self.im_end:
                tids = tids[:-1]
        thinking = th["text"]
        for s in ("</think>", "<|im_end|>"):
            if thinking.endswith(s):
                thinking = thinking[: -len(s)]
        an = self._complete(P + tids + close, self.answer_cap, seed + 1, [self.im_end])
        aids = an["ids"]
        answer = an["text"].replace("<|im_end|>", "").strip()
        rec = {"model": self.model, "seed": seed, "latency_s": round(time.time() - t0, 3),
               "reasoning": thinking, "answer": answer, "think_end": end, "think_tokens": len(tids),
               "think_budget": think_budget, "forced_close": end != "closed",
               "finish_reason": an["finish"], "prompt_tokens": len(P), "answer_tokens": len(aids),
               "ids_method": [th["ids_method"], an["ids_method"]], "usage": [th["usage"], an["usage"]],
               "error": None}
        if self.keep_ids:
            rec["token_ids"] = {"think": tids, "close": close, "answer": aids}
        return rec


def decision_seed(ep, actor_seed: int) -> int:
    """Distinct per episode id (branches get fresh ids), decision index and actor seed."""
    return zlib.crc32(f"{ep.episode_id}|{len(ep.records)}|{actor_seed}".encode()) & 0x7FFFFFFF


def run_llm_episode(ep, actor: LLMActor, max_new_calls: Optional[int] = None, on_decision=None):
    """Drive an episode (or a short continuation of at most max_new_calls counted
    calls from a restored prefix) with the student actor."""
    start = ep.calls
    while not ep.done and (max_new_calls is None or ep.calls - start < max_new_calls):
        msgs, k, n = fit_messages(ep, actor.count, actor.max_model_len, ep.think_budget,
                                  actor.answer_cap + len(actor.close_ids))
        ctx = context_record(msgs, k, n)
        try:
            rep = actor.reply(msgs, ep.think_budget, decision_seed(ep, actor.seed))
        except (EndpointError, ContextOverflow) as e:
            ep.fail(f"{type(e).__name__}: {e}")
            break
        rec = ep.step_reply(rep, context=ctx, actor=actor.meta)
        if on_decision:
            on_decision(rec)
    return ep
