"""LLM actor on a vLLM OpenAI-compatible server (Qwen3.8-27B with thinking is the
measurement setting).

Thinking budget (spec_v1 §10, the kshot3 form): forced close at the budget.
  1. think: /tokenize renders the chat prompt to ids; /v1/completions samples up
     to think_budget tokens, stopping at the '</think>' id. think_end is
     'closed' (the sample wrote '</think>'), 'budget' (cut at the budget) or
     'im_end' (the turn ended inside the thinking).
  2. answer: continued from token ids, never from retokenised text: prompt ids
     + think ids + ('</think>' when the sample closed it, otherwise the forced
     close ids of '\\n</think>\\n\\n', not sampled), up to answer_budget tokens.
The answer (rationale, ACTION, PARENT) is parsed by the episode; the thinking is
logged and never re-enters a prompt. Token ids of all three parts are logged so
training replays exact sequences (forced close ids carry loss mask 0 there).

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

from .context import build_messages, context_record

CLOSE_TEXT = "\n</think>\n\n"


class EndpointError(RuntimeError):
    pass


class ContextOverflow(RuntimeError):
    pass


class LLMActor:
    def __init__(self, base_url: str, model: str, *, answer_budget: int = 2048,
                 temperature: float = 0.6, top_p: float = 0.95, top_k: int = 20, min_p: float = 0.0,
                 seed: int = 0, actor_id: Optional[str] = None, checkpoint: Optional[str] = None,
                 chat_template_kwargs: Optional[dict] = None, keep_token_ids: bool = True,
                 retry_window_s: float = 1800.0, timeout_s: float = 6 * 3600):
        self.root = base_url.rstrip("/")
        if self.root.endswith("/v1"):
            self.root = self.root[:-3]
        self.model = model
        self.answer_budget = answer_budget
        self.sampling = {"temperature": temperature, "top_p": top_p, "top_k": top_k, "min_p": min_p}
        self.seed = seed
        self.ctk = chat_template_kwargs or {}
        self.keep_ids = keep_token_ids
        self.retry_window_s = retry_window_s
        self.timeout_s = timeout_s
        self.meta = {"kind": "llm", "actor_id": actor_id or model, "model": model, "checkpoint": checkpoint,
                     "base_url": base_url, "sampling": self.sampling, "answer_budget": answer_budget,
                     "seed": seed, "chat_template_kwargs": self.ctk, "think_mode": "forced_close_kshot3",
                     "close_text": CLOSE_TEXT}
        self._ids = None

    # ── http ────────────────────────────────────────────────────────────
    def _post(self, path: str, body: dict) -> dict:
        t_end, wait = time.time() + self.retry_window_s, 5.0
        while True:
            try:
                req = urllib.request.Request(self.root + path, data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                msg = e.read().decode(errors="replace")[:2000]
                if e.code == 400 and ("maximum context length" in msg or "max_model_len" in msg
                                      or "context length" in msg):
                    raise ContextOverflow(msg)
                if e.code < 500 and e.code != 429:
                    raise EndpointError(f"HTTP {e.code} on {path}: {msg}")
                err = f"HTTP {e.code}: {msg[:300]}"
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
                err = f"{type(e).__name__}: {e}"
            if time.time() > t_end:
                raise EndpointError(f"{path} unreachable for {self.retry_window_s:.0f} s: {err}")
            time.sleep(wait)
            wait = min(60.0, wait * 1.5)

    def _tok_text(self, text: str) -> List[int]:
        return self._post("/tokenize", {"model": self.model, "prompt": text, "add_special_tokens": False})["tokens"]

    def special_ids(self) -> dict:
        if self._ids is None:
            te = self._tok_text("</think>")
            if len(te) != 1:
                raise EndpointError(f"'</think>' is not a single token for {self.model}: {te}")
            im = self._tok_text("<|im_end|>")
            self._ids = {"think_end": te[0], "close": self._tok_text(CLOSE_TEXT),
                         "im_end": im[0] if len(im) == 1 else None}
        return self._ids

    def _complete(self, prompt_ids: List[int], max_tokens: int, seed: int, stop_ids: List[int]) -> dict:
        body = {"model": self.model, "prompt": prompt_ids, "max_tokens": max_tokens, "seed": seed,
                "temperature": self.sampling["temperature"], "top_p": self.sampling["top_p"],
                "top_k": self.sampling["top_k"], "min_p": self.sampling["min_p"],
                "stop_token_ids": stop_ids, "skip_special_tokens": False,
                "include_stop_str_in_output": True, "return_token_ids": True}
        r = self._post("/v1/completions", body)
        ch = r["choices"][0]
        ids = ch.get("token_ids")
        method = "server"
        if ids is None:          # older servers: retokenise the text (logged)
            ids = self._tok_text(ch.get("text") or "")
            method = "retokenised"
        return {"text": ch.get("text") or "", "ids": list(ids), "finish": ch.get("finish_reason"),
                "stop_reason": ch.get("stop_reason"), "ids_method": method, "usage": r.get("usage")}

    # ── one decision ────────────────────────────────────────────────────
    def reply(self, messages: List[dict], think_budget: int, seed: int) -> dict:
        t0 = time.time()
        sp = self.special_ids()
        tk = self._post("/tokenize", {"model": self.model, "messages": messages, "add_generation_prompt": True,
                                      "add_special_tokens": False, "chat_template_kwargs": self.ctk})
        P = tk["tokens"]
        mml = tk.get("max_model_len")
        if mml and len(P) + think_budget + len(sp["close"]) + self.answer_budget > mml:
            raise ContextOverflow(f"prompt {len(P)} + think {think_budget} + answer {self.answer_budget} "
                                  f"> max_model_len {mml}")
        th = self._complete(P, think_budget, seed, [sp["think_end"]])
        tids = th["ids"]
        if tids and tids[-1] == sp["think_end"]:
            end, tids, close = "closed", tids[:-1], [sp["think_end"]]
        elif th["finish"] == "stop" and th["stop_reason"] == sp["think_end"]:
            end, close = "closed", [sp["think_end"]]
        elif th["finish"] == "length":
            end, close = "budget", list(sp["close"])
        else:
            end, close = "im_end", list(sp["close"])
            if tids and sp["im_end"] is not None and tids[-1] == sp["im_end"]:
                tids = tids[:-1]
        thinking = th["text"]
        for s in ("</think>", "<|im_end|>"):
            if thinking.endswith(s):
                thinking = thinking[: -len(s)]
        an = self._complete(P + tids + close, self.answer_budget, seed + 1,
                            [sp["im_end"]] if sp["im_end"] is not None else [])
        answer = an["text"].replace("<|im_end|>", "").strip()
        aids = an["ids"]
        rec = {"model": self.model, "seed": seed, "latency_s": round(time.time() - t0, 3),
               "reasoning": thinking, "answer": answer, "think_end": end, "think_tokens": len(tids),
               "think_budget": think_budget, "forced_close": end != "closed",
               "finish_reason": an["finish"], "prompt_tokens": len(P),
               "answer_tokens": len(aids), "ids_method": [th["ids_method"], an["ids_method"]],
               "usage": [th["usage"], an["usage"]], "error": None}
        if self.keep_ids:
            rec["token_ids"] = {"think": tids, "close": close, "answer": aids}
        return rec


def decision_seed(ep, actor_seed: int) -> int:
    """Distinct per episode id (branches get fresh ids), decision index and actor seed."""
    return zlib.crc32(f"{ep.episode_id}|{len(ep.records)}|{actor_seed}".encode()) & 0x7FFFFFFF


def run_llm_episode(ep, actor: LLMActor, on_decision=None):
    """Drive one episode to its end. Endpoint failure / context overflow end the
    episode as failed (Episode.fail), never as a charged call."""
    while not ep.done:
        msgs = build_messages(ep)
        ctx = context_record(msgs)
        try:
            rep = actor.reply(msgs, ep.think_budget, decision_seed(ep, actor.seed))
        except (EndpointError, ContextOverflow) as e:
            ep.fail(f"{type(e).__name__}: {e}")
            break
        rec = ep.step_reply(rep, context=ctx, actor=actor.meta)
        if on_decision:
            on_decision(rec)
    return ep
