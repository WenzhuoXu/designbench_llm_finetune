"""LLM actor on an OpenAI-compatible endpoint (vLLM serving Qwen3.8-27B with
thinking is the measurement setting).

One request per decision with max_tokens = think_budget + answer_budget. The
thinking is split out (vLLM reasoning parser -> `reasoning_content`, or inline
<think>...</think>), its length is counted with the server's /tokenize, and
parse.classify_reply decides 'unfinished' from the logged fields: not closed,
over the budget, cut at the limit, or an endpoint error. Everything the
endpoint returned is kept in the reply record.
"""

from __future__ import annotations

import json
import time
import urllib.request
from typing import List, Optional

from .context import build_messages, context_record
from .parse import split_thinking


class LLMActor:
    def __init__(self, base_url: str, model: str, *, answer_budget: int = 2048,
                 temperature: float = 0.6, top_p: float = 0.95, top_k: int = 20,
                 min_p: float = 0.0, seed: Optional[int] = None, api_key: str = "EMPTY",
                 actor_id: Optional[str] = None, checkpoint: Optional[str] = None,
                 timeout_s: float = 6 * 3600, retries: int = 4):
        from openai import OpenAI
        self.cli = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout_s, max_retries=0)
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.answer_budget = answer_budget
        self.sampling = {"temperature": temperature, "top_p": top_p, "top_k": top_k, "min_p": min_p}
        self.seed = seed
        self.retries = retries
        self.meta = {"kind": "llm", "actor_id": actor_id or model, "model": model,
                     "checkpoint": checkpoint, "base_url": base_url, "sampling": self.sampling,
                     "answer_budget": answer_budget, "seed": seed}

    def _tokens(self, text: str) -> Optional[int]:
        if not text:
            return 0
        root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        body = json.dumps({"model": self.model, "prompt": text, "add_special_tokens": False}).encode()
        try:
            req = urllib.request.Request(root + "/tokenize", data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.loads(r.read())
            return int(d.get("count", len(d.get("tokens", []))))
        except Exception:
            return None

    def reply(self, messages: List[dict], think_budget: int, decision_seed: Optional[int] = None) -> dict:
        kw = dict(model=self.model, messages=messages, max_tokens=think_budget + self.answer_budget,
                  temperature=self.sampling["temperature"], top_p=self.sampling["top_p"],
                  extra_body={"top_k": self.sampling["top_k"], "min_p": self.sampling["min_p"]})
        if decision_seed is not None:
            kw["seed"] = decision_seed
        t0, r, err = time.time(), None, None
        for attempt in range(self.retries + 1):
            try:
                r = self.cli.chat.completions.create(**kw)
                err = None
                break
            except Exception as e:      # noqa: BLE001 - logged, not swallowed
                err = f"{type(e).__name__}: {e}"
                time.sleep(min(60, 5 * (attempt + 1)))
        rec = {"model": self.model, "max_tokens": kw["max_tokens"], "latency_s": round(time.time() - t0, 3),
               "seed": decision_seed}
        if r is None:
            rec.update({"error": err, "raw": None, "reasoning": None, "answer": None,
                        "finish_reason": None, "think_closed": False, "think_tokens": None})
            return rec
        ch = r.choices[0]
        msg = ch.message
        reasoning = getattr(msg, "reasoning_content", None)
        if reasoning is None:
            reasoning = getattr(msg, "reasoning", None)
        content = msg.content
        thinking, answer, closed = split_thinking(reasoning, content)
        n_think = self._tokens(thinking)
        u = getattr(r, "usage", None)
        rec.update({
            "error": None, "raw": {"content": content, "reasoning_content": reasoning},
            "reasoning": thinking, "answer": answer, "finish_reason": ch.finish_reason,
            "think_closed": closed, "think_tokens": n_think,
            "think_tokens_method": "server_tokenize" if n_think is not None else "unavailable",
            "usage": {"prompt_tokens": getattr(u, "prompt_tokens", None),
                      "completion_tokens": getattr(u, "completion_tokens", None)} if u else None,
        })
        if n_think is None and u is not None:
            # Upper bound when /tokenize is unavailable: all completion tokens.
            rec["think_tokens"] = getattr(u, "completion_tokens", None)
            rec["think_tokens_method"] = "completion_tokens_upper_bound"
        return rec


def run_llm_episode(ep, actor: LLMActor, on_decision=None):
    """Drive one episode to its end with the LLM actor."""
    t = 0
    while not ep.done:
        msgs = build_messages(ep)
        ctx = context_record(msgs)
        seed = None if actor.seed is None else actor.seed * 100003 + t
        rep = actor.reply(msgs, ep.think_budget, decision_seed=seed)
        rec = ep.step_reply(rep, context=ctx, actor=actor.meta)
        if on_decision:
            on_decision(rec)
        t += 1
    return ep
