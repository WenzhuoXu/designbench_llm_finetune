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

Several servers (coordinator 12-03, rule 8 infra): base_url may be a comma list. Each decision (its think
and answer calls together) goes to the least-loaded server by running + waiting requests from the server's
/metrics (cached 1 s per process, plus the requests this process has just sent), staying on the episode's
previous server while that is within STICKY_MARGIN requests of the least loaded (prefix-cache reuse);
round robin when no server reports. No family is pinned to a server.
"""

from __future__ import annotations

import itertools
import json
import threading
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


STICKY_MARGIN = 2
_LOAD_LOCK = threading.Lock()
_LOADS: dict = {}            # root -> (time read, running + waiting) for this process
_RR = itertools.count()


_AUTH: Optional[dict] = None


def auth_headers() -> dict:
    """Bearer key of a keyed endpoint (the owner's Colab vLLM behind a tunnel, analysis/colab_infra): the
    environment's DOPT_API_KEY, else line 2 of the file named by DOPT_ENDPOINT_FILE (the ~/.colab_vllm format:
    line 1 URL, line 2 key). Keys never go on a command line. {} when neither is set (local servers)."""
    global _AUTH
    if _AUTH is None:
        import os
        key = os.environ.get("DOPT_API_KEY") or ""
        f = os.environ.get("DOPT_ENDPOINT_FILE")
        if not key and f:
            lines = open(os.path.expanduser(f)).read().splitlines()
            key = lines[1].strip() if len(lines) > 1 else ""
        _AUTH = {"Authorization": "Bearer " + key} if key else {}
    return _AUTH


def server_load(root: str) -> Optional[float]:
    """Running + waiting requests of a vLLM server from /metrics (None when it does not answer)."""
    now = time.time()
    with _LOAD_LOCK:
        c = _LOADS.get(root)
        if c and now - c[0] < 1.0:
            return c[1]
    load = None
    try:
        with urllib.request.urlopen(urllib.request.Request(root + "/metrics", headers=auth_headers()), timeout=5) as r:
            txt = r.read().decode(errors="replace")
        load = 0.0
        for line in txt.splitlines():       # exact names (not e.g. num_requests_waiting_by_reason)
            if line.startswith(("vllm:num_requests_running{", "vllm:num_requests_running ",
                                "vllm:num_requests_waiting{", "vllm:num_requests_waiting ")):
                try:
                    load += float(line.rsplit(" ", 1)[1])
                except ValueError:
                    pass
    except Exception:
        load = None
    with _LOAD_LOCK:
        _LOADS[root] = (now, load)
    return load


def _sent(root: str) -> None:
    with _LOAD_LOCK:
        t, l = _LOADS.get(root, (0.0, None))
        _LOADS[root] = (t, (l or 0.0) + 1.0)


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
                 top_k: int = 20, min_p: float = 0.0, presence_penalty: float = 0.0,
                 seed: int = 0, actor_id: Optional[str] = None,
                 checkpoint: Optional[str] = None, keep_token_ids: bool = True,
                 retry_window_s: float = 1800.0, timeout_s: float = 6 * 3600):
        roots = []
        for u in base_url.split(","):
            u = u.strip().rstrip("/")
            if u:
                roots.append(u[:-3] if u.endswith("/v1") else u)
        self.roots, self.root, self._last = roots, roots[0], None
        self.model = model
        self.tok = tokenizer
        self.answer_cap = answer_cap
        self.max_model_len = max_model_len
        self.sampling = {"temperature": temperature, "top_p": top_p, "top_k": top_k, "min_p": min_p}
        if presence_penalty:         # only when a model card asks for it (Qwen3.5 thinking mode: 1.5)
            self.sampling["presence_penalty"] = presence_penalty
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
        if len(roots) > 1:
            self.meta["dispatch"] = {"servers": len(roots), "rule": "least loaded per decision by /metrics "
                                     "running+waiting, sticky within %d" % STICKY_MARGIN}

    def _pick(self) -> str:
        if len(self.roots) == 1:
            return self.roots[0]
        loads = {r: server_load(r) for r in self.roots}
        known = {r: l for r, l in loads.items() if l is not None}
        if not known:
            r = self.roots[next(_RR) % len(self.roots)]
        else:
            m = min(known.values())
            if self._last in known and known[self._last] <= m + STICKY_MARGIN:
                r = self._last
            else:
                best = [x for x, l in known.items() if l == m]
                r = best[next(_RR) % len(best)]
        _sent(r)
        self._last = r
        return r

    def count(self, messages: List[dict]) -> int:
        return len(render_ids(self.tok, messages))

    def _complete(self, prompt_ids: List[int], max_tokens: int, seed: int, stop_ids: List[int],
                  root: Optional[str] = None) -> dict:
        body = {"model": self.model, "prompt": prompt_ids, "max_tokens": max_tokens, "seed": seed,
                **self.sampling, "stop_token_ids": stop_ids, "skip_special_tokens": False,
                "include_stop_str_in_output": True, "return_token_ids": True}
        r = post_json((root or self.root) + "/v1/completions", body, auth_headers(), self.retry_window_s, self.timeout_s)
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
        root = self._pick()
        th = self._complete(P, think_budget, seed, [self.think_end], root)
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
        an = self._complete(P + tids + close, self.answer_cap, seed + 1, [self.im_end], root)
        aids = an["ids"]
        answer = an["text"].replace("<|im_end|>", "").strip()
        rec = {"model": self.model, "seed": seed, "latency_s": round(time.time() - t0, 3),
               "reasoning": thinking, "answer": answer, "think_end": end, "think_tokens": len(tids),
               "think_budget": think_budget, "forced_close": end != "closed",
               "finish_reason": an["finish"], "prompt_tokens": len(P), "answer_tokens": len(aids),
               "ids_method": [th["ids_method"], an["ids_method"]], "usage": [th["usage"], an["usage"]],
               "server": root,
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
