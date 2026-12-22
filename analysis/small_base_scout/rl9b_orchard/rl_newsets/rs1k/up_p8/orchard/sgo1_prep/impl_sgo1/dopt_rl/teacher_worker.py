"""sgo1 teacher pass (STAGE13_GEMINI_v2.md 3.2 item 3, 3.7; coordinator gate amendments 3 and 6): the frozen base Qwen3.8-27B
scores the 9B's sampled first-turn replies.

Scope: method and data only. Placement (amendment 6, the one that already runs): the collection's two vLLM servers of the
27B (tensor parallel 2 on GPUs {0,1} and {2,3}, envs/verl's vLLM), started by scripts/sgo_stage_9b.sh before the trainer
with --enable-sleep-mode and VLLM_SERVER_DEV_MODE=1, put to sleep (level 1) at once. The trainer wakes them after the
rollout (the 9B replicas sleep, the FSDP actor is offloaded), scores, and puts them back to sleep.

Per row: prompt = x_T + y (token ids), max_tokens 1, prompt_logprobs K (top K entries plus the sampled token at every
position, raw model log-probs: temperature 1, no penalty, no truncation). For every response position t:
    lp_T[t]    = log pi_T(y_t | x_T, y_<t)
    pstop_T[t] = exp(log-prob of </think>) when </think> is among the returned entries, else 0 (amendment 6)
Prompt alignment (3.2 item 3): x_S (the 9B render) and x_T (the harness render with the 27B tokenizer) end in the
assistant turn; when x_S ends with the '<think>\\n' ids and x_T does not, they are appended to x_T; when x_T ends with them
and x_S does not, the reply's leading '<think>\\n' ids are dropped from y (those positions get no teacher value). Any other
difference of the last turn's opening leaves the row unscored (reported).
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Sequence

try:
    import orjson as _json_fast
except Exception:                                           # noqa: BLE001
    _json_fast = None

NAN = float("nan")


def _post(url: str, body: Optional[dict], timeout: float) -> bytes:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": "application/json"} if data is not None else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _get(url: str, timeout: float) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def align(x_S: Sequence[int], x_T: Sequence[int], y: Sequence[int], think_open: Sequence[int]):
    """(prompt_T, y_T, offset) or None (module docstring)."""
    k = len(think_open)
    to = list(think_open)
    s_end = k > 0 and list(x_S[-k:]) == to
    t_end = k > 0 and list(x_T[-k:]) == to
    if s_end == t_end:
        return list(x_T), list(y), 0
    if s_end and not t_end:
        return list(x_T) + to, list(y), 0
    if list(y[:k]) == to:                                   # x_T ends with '<think>\n', x_S does not
        return list(x_T), list(y[k:]), k
    return None


class Teacher:
    def __init__(self, urls: List[str], stop_id: int, think_open: Sequence[int], topk: int = 5, conc: int = 8,
                 vocab_shared: int = 248044, timeout: float = 3600.0):
        self.urls = [u.rstrip("/") for u in urls]
        self.stop_id = int(stop_id)
        self.think_open = list(think_open)
        self.topk = int(topk)
        self.conc = int(conc)
        self.vocab_shared = int(vocab_shared)
        self.timeout = float(timeout)
        self._rr = 0
        self._lock = threading.Lock()

    # ── sleep / wake ──────────────────────────────────────────────────────────
    def _sleeping(self, u: str) -> Optional[bool]:
        try:
            return bool(json.loads(_get(u + "/is_sleeping", 30)).get("is_sleeping"))
        except Exception:                                   # noqa: BLE001
            return None

    def wake(self) -> float:
        t = time.time()
        for u in self.urls:
            _post(u + "/wake_up", None, 900)
        for u in self.urls:
            for _ in range(180):
                if self._sleeping(u) is False:
                    break
                time.sleep(5)
            else:
                raise RuntimeError(f"27B server {u} did not wake")
        return time.time() - t

    def sleep(self) -> float:
        t = time.time()
        for u in self.urls:
            _post(u + "/sleep?level=1", None, 900)
        for u in self.urls:
            for _ in range(180):
                if self._sleeping(u) is True:
                    break
                time.sleep(5)
            else:
                raise RuntimeError(f"27B server {u} did not sleep")
        return time.time() - t

    # ── scoring ───────────────────────────────────────────────────────────────
    def _url(self) -> str:
        with self._lock:
            u = self.urls[self._rr % len(self.urls)]
            self._rr += 1
        return u

    def _one(self, row: dict) -> dict:
        a = align(row["x_S"], row["x_T"], row["y"], self.think_open)
        n = len(row["y"])
        if a is None:
            return {"ok": False, "error": "prompt openings differ", "lp": [NAN] * n, "pstop": [NAN] * n}
        pT, yT, off = a
        body = {"model": "rl9b", "prompt": pT + yT, "max_tokens": 1, "temperature": 1.0,
                "prompt_logprobs": self.topk, "skip_special_tokens": False}
        last = None
        for attempt in range(3):
            try:
                raw = _post(self._url() + "/v1/completions", body, self.timeout)
                break
            except Exception as e:                          # noqa: BLE001
                last = e
                time.sleep(10 * (attempt + 1))
        else:
            return {"ok": False, "error": f"request failed: {last!r}"[:300], "lp": [NAN] * n, "pstop": [NAN] * n}
        js = _json_fast.loads(raw) if _json_fast is not None else json.loads(raw)
        pl = js["choices"][0].get("prompt_logprobs") or js.get("prompt_logprobs")
        if pl is None or len(pl) != len(pT) + len(yT):
            return {"ok": False, "error": f"prompt_logprobs length {None if pl is None else len(pl)}",
                    "lp": [NAN] * n, "pstop": [NAN] * n}
        lp, ps = [NAN] * n, [NAN] * n
        sid = str(self.stop_id)
        base = len(pT)
        for i, tok in enumerate(yT):
            ent = pl[base + i] or {}
            e = ent.get(str(tok))
            if e is None or tok >= self.vocab_shared:
                continue
            lp[off + i] = float(e["logprob"] if isinstance(e, dict) else e)
            s = ent.get(sid)
            ps[off + i] = math.exp(float(s["logprob"] if isinstance(s, dict) else s)) if s is not None else 0.0
        return {"ok": True, "lp": lp, "pstop": ps, "offset": off, "prompt_T": len(pT)}

    def score(self, rows: List[dict]) -> List[dict]:
        if not rows:
            return []
        with ThreadPoolExecutor(max_workers=self.conc) as ex:
            return list(ex.map(self._one, rows))


def from_env() -> Optional[Teacher]:
    """The teacher of this run: DOPT_SGO_TEACHER_URLS (comma list), DOPT_SGO_STOP_ID, DOPT_SGO_THINK_OPEN (comma ids)."""
    urls = [u for u in os.environ.get("DOPT_SGO_TEACHER_URLS", "").split(",") if u]
    if not urls:
        return None
    return Teacher(urls, int(os.environ["DOPT_SGO_STOP_ID"]),
                   [int(x) for x in os.environ["DOPT_SGO_THINK_OPEN"].split(",") if x],
                   topk=int(os.environ.get("DOPT_SGO_TOPK", "5")), conc=int(os.environ.get("DOPT_SGO_CONC", "8")))
