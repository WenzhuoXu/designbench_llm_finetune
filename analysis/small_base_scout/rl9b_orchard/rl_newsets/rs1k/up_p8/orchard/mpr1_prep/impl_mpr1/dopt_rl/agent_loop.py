"""B1 rollout: a veRL AgentLoop that drives dopt's own Episode / context code (design_v2.md
section 3).

Scope: method and data only.

gpk1d (coordinator 12-23, after gpk1c2 update 1): when op end hands back "sgo_pending" (harness_worker.py DOPT_GPK_SGO_DEFER),
the deferred finish (txr1e) awaits those cache files after releasing the worker, then asks op sgo_value for the window value.
The rollout returns when every session's last decision is simulated; the values arrive in the defer files.

sgo1 (path stage 13, 12-22; STAGE13_GEMINI_v2.md 3.3 and 3.6 with the coordinator gate; the ONLY change against
impl_mfr1's agent_loop.py):
  - an anchor start (pool_sgo.py: T2pub and T3 anchors) gives ONE reply: session 0 only, sessions > 0 return no rows;
  - a start with info["value_fn"] == "sgo1": every row carries dopt["sgo"] = {cell, half, R_T} of the start; the first row
    (j = 0) also carries "x_T" (the harness's teacher render of its prompt) and the window's value: Gp = R, D, pv and
    "sgo_val" (harness_worker.py op_end "sgo" = dopt_rl.sgo_value.window_value).
    gpk1g (12-23): the trained return of an sgo1 window is G_U, D_U (pkb1's basin utilities, sgo_value.u_fields).

mfr1 (path stage 11, 12-21; STAGE11_GEMINI.md 3.3 A and 3.4 with the coordinator gate of 12-21; the ONLY change against
impl_cbr1's agent_loop.py):
  - a start with info["anchor"] (pool.py data.dopt_anchor_cells: T2pub|anchor on the stored T2pub prefixes) opens its state
    (no solver call), generates ONE reply and closes the session without a step: no simulator or operator call. Its one
    row carries dopt["kl_anchor"] = True, phase0 "anchor", r = u = 0 and no session record (trainer: A = 0, kept for the
    KL term only);
  - the first row's pk also carries c_last_G / c_drop (harness_worker.py mfr1) for the trained-turn rule (adv.mfr1_traj).

imp1d (12-16, coordinator 16:40; the ONLY change against impl_imp1c's agent_loop.py): a step whose lsv1 reward waits on a
local search returns "pending" cache paths (dopt_rl/harness_worker.py op_step; the searches run in their own processes).
After the session's last decision the loop awaits those files with asyncio (the harness worker serves other sessions
meanwhile), up to DOPT_LS_WAIT_S (default 3600 s; a <path>.fail file also ends the wait), then asks the worker for the
rewards of those rows (op_rewards: the same reward function, reading the cache) before the session returns are formed.

pkb1 (stage 6, 12-17; STAGE6_GEMINI.md 2.2 B, the ONLY change against impl_imp1d's agent_loop.py): every row's
extra_fields["dopt"] carries node / lin / c_abs / cls / k_calls (impl_t4d1), and the session's first row (j = 0) carries
the trained return: Gp, D and pv. Improve-origin session -> the harness's pkval.session_value (after the T1pub L_20
searches the open and the steps started, "pk_pending", are awaited as imp1d awaits its own); repair-origin session ->
Gp = sum over the replies of the first reply's lineage of gamma^(c_t - c_0) r_t (the cell's gamma, the rs1k per-call
reward), D = 0. The session record carries cls_end (pkval.end_class) for the learner store.

exr1 (stage 8, 12-19; the ONLY change against impl_txr1e's agent_loop.py): every row carries dopt["rep"] = the start's
info["replay"] (pool.py: the E_c record of a replay draw, else None); trees of T3 and T2pub starts run the same code
(their shape comes from data.dopt_cell_tree).

txr1 (stage 7, 12-17; STAGE7_GEMINI.md 2.3 A with PATH.md "Stage 7 (txr1), settled 12-17 23:00"; the ONLY change against
impl_pkb1's agent_loop.py): a start carrying info["tree"] (pool.py data.dopt_cell_tree: T1pub improve and repair) is a
prefix-sharing search tree. Of its rollout.n = 8 sessions the even ones (sess = 2b) each run trunk b: L1 counted calls from
the start (a repair start does not stop at its first feasible design), its state written with op end to
<step>/<uid>__s<sess>t.jsonl; then B1 = 2 leaves from that log, concurrently on their own harness workers, L2 counted calls
each, every leaf valued by the harness (op tree_need, the operator runs awaited as pkb1's searches; op end value "tree").
The odd sessions return no rows (the tree's 4 trunks and 8 leaves come from the 4 even sessions). A trunk that reached the
episode's cap (no call left) forks no leaf and is valued itself. Every row is trained: extra_fields["dopt"]["tree"] =
{b, seg: trunk | leaf | solo, l, first}; a segment's first row carries its return (Gp, D, pv, tv); each leaf's last row
carries its session record (learner store and archive), the trunk's none.

One run() = one sibling session = a short continuation of at most K_CALLS counted calls (and at most
K_CALLS + 1 decisions) from one replayed decision prefix. A repair-origin continuation (no feasible
design at the prefix) ends at its first feasible design (design_v2 section 2). run() returns one
AgentLoopOutput per decision: V1 accepts a list (verl/trainer/ppo/v1/agent_loop_tq.py:155-163) and
stores each element as its own row under key {uid}_{session}_{j} (agent_loop_tq.py:183-204),
because dopt rebuilds every prompt from episode state and drops past thinking (dopt/context.py
build_messages), so decision j+1's prompt is not a token continuation of decision j.

Two processes per session:
  harness   dopt_rl/harness_worker.py under the solver bundle's python ($DOPT_PYTHON), the stack
            measurement renders and solves with (transformers 5.25.1 / tokenizers 0.23.3 /
            jinja2 3.1.6, the dopt env's numpy / scipy / scikit-fem builds): prefix restore, fit and
            render, step_reply (the solver call), per-call reward, end-state fit, lean log.
            DOPT_AGENT_THREADS single-threaded workers per agent-loop worker process; a session is
            bound to one of them (the least loaded at its start) for its whole life.
  veRL      this module: generation only (vLLM through server_manager) and the AgentLoopOutput rows.

Per decision (the same distribution as dopt/llm.py LLMActor.reply, the measurement actor):
  P   = render_ids(fit_messages(ep, ...))   the harness render itself (dopt/context.py render_ids:
                                            preserve_thinking=False, template-default effort), with
                                            k fitted against think budget + answer cap + close ids
                                            (format v2 #4; dopt/llm.py run_llm_episode), in the worker
  one generate: max_tokens = think_budget + answer_cap, stop at <|im_end|> (and generation-config EOS),
    sampler T / top_p / top_k from the rollout config, min_p 0 and the snapshot's generation-config
    repetition_penalty (measurement's vLLM OpenAI server fills fields the request omits from
    generation_config.json; dopt/llm.py sends temperature, top_p, top_k and min_p only)
    - '</think>' among the first think_budget tokens -> 'closed': think (incl. the sampled
      '</think>', mask 1) + answer cut at answer_cap or the first EOS, inclusive (mask 1)
    - an EOS before any '</think>' -> 'im_end': an <|im_end|> is dropped (dopt/llm.py drops only
      <|im_end|>; another EOS id stays a sampled think token), then forced close
    - no '</think>' in the first think_budget tokens -> 'budget': think = the first think_budget
      tokens, then forced close
    - forced close: the ids of '\\n</think>\\n\\n' (the worker's tokenizer, as measurement encodes
      them; mask 0, logprob 0), then a second generate for the answer from P + think + close with
      max_tokens = answer_cap.
  Cutting a longer sample at a token limit gives the distribution of a request that stops at that
  limit, so this is the two-request actor of dopt/llm.py with one prefill in the closed case.
With presence_penalty > 0 (agent_loops yaml kwarg; the Qwen3.5-9B measurement sampler uses 1.5) every decision
is the two requests of dopt/llm.py LLMActor.reply instead (_decide2): vLLM's presence penalty counts only the
request's own output tokens, so measurement's answer request is not penalised for tokens of its thinking, which a
single think + answer request would do.
    think   P, max_tokens = think_budget, stop at '</think>' (and the EOS ids), presence penalty on
    answer  P + think + ('</think>' sampled, mask 1 | forced-close ids, mask 0), max_tokens = answer_cap,
            stop at <|im_end|>, presence penalty on (counted over the answer request's own tokens only)
With presence_penalty 0 (the 27B run) the single-request path above is unchanged.
The prompt (system, brief, grammar, solver printouts as user turns) is never part of the response,
so observations carry no loss; the only mask-0 response tokens are the forced-close ids. The answer
text is decoded with special tokens kept and only <|im_end|> stripped, as measurement does.

mpr1 (path stage 15, 12-24): the only change against impl_gpk1i's file is _chain_rows (messages, the row's writer): a mixed visit of
any of the four cells holds sessions 0-5 (on-policy, plain prompt) and session 6 = the stored verified replies (pool_mpr1).
plus (12-24, sampler_true.py) the engine's kept ids of every generated token, stored beside its log-prob (AgentLoopOutput.as_dict)
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional
from uuid import uuid4

import dopt
import numpy as np
import torch
from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopMetrics
from verl.experimental.agent_loop.agent_loop import AgentLoopOutput as _VerlOutput

from dopt.context import CLOSE_TEXT, MAX_MODEL_LEN, TEMPLATE_KWARGS
from dopt.fmt import MARKER as FORMAT_V2_MARKER

from dopt_rl import sampler_true as ST
from dopt_rl.adv import GAMMA
from dopt_rl.reward import session_returns


class AgentLoopOutput(_VerlOutput):
    """veRL's row plus mpr1's field ST.FIELD [response length, N]: the engine's kept ids per token (extra_fields["kept"]), empty rows
    where the engine left no record (stored chains, forced closes)."""

    def as_dict(self) -> Dict[str, Any]:
        out = super().as_dict()
        n, k = len(out["responses"]), out["extra_fields"].pop("kept", None)
        k = ST.empty(n) if k is None else k
        if k.shape != (n, ST.N_SLOTS):
            raise RuntimeError(f"mpr1: kept rows {k.shape} for a reply of {n} tokens")
        out[ST.FIELD] = torch.from_numpy(np.ascontiguousarray(k, dtype=np.int32).copy())
        return out


logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_IMPL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HARNESS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(dopt.__file__)))
_LINE_LIMIT = 1 << 26          # asyncio StreamReader line limit (default 64 KiB; a prompt line is ~0.4 MB)


@functools.lru_cache(maxsize=4)
def _generation_defaults(model_path: str) -> tuple:
    """(EOS ids vLLM stops on besides stop_token_ids, repetition_penalty) from the snapshot's
    generation_config.json. Measurement's vLLM OpenAI server (no --generation-config flag,
    dopt_v4_measure_cs1_stage.sh) takes repetition_penalty from this file when the request omits it."""
    try:
        from transformers import GenerationConfig
        gc = GenerationConfig.from_pretrained(model_path)
    except Exception:          # noqa: BLE001  no generation config: tokenizer EOS ids, penalty 1.0
        return (), 1.0
    e = gc.eos_token_id
    eos = () if e is None else tuple(int(x) for x in (e if isinstance(e, (list, tuple)) else [e]))
    rp = getattr(gc, "repetition_penalty", None)
    return eos, (1.0 if rp is None else float(rp))


def _jd(o):
    """JSON fallback for values the dataloader may hand over as numpy / torch scalars."""
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def _global_steps(xfs: List[dict], fallback: int):
    """min / max weight versions over a decision's generate calls (veRL fills them per request,
    verl/workers/rollout/llm_server.py; V1 copies them into row tags, agent_loop_tq.py:221-223)."""
    lo = [x.get("min_global_steps") for x in xfs if x and x.get("min_global_steps") is not None]
    hi = [x.get("max_global_steps") for x in xfs if x and x.get("max_global_steps") is not None]
    return (min(lo) if lo else fallback), (max(hi) if hi else fallback)


# ───────────────────────── harness workers (bundle python) ─────────────────────────

class HarnessError(RuntimeError):
    """An op failed inside the harness worker (traceback in the message)."""


class _Proc:
    def __init__(self, idx: int):
        self.idx = idx
        self.proc: Optional[asyncio.subprocess.Process] = None
        self.gen = 0                    # incremented at every (re)start: sessions of a dead process fail
        self.dead = True
        self.active = 0                 # sessions bound to this process
        self.next_id = 0
        self.pending: Dict[int, asyncio.Future] = {}
        self.wlock = asyncio.Lock()
        self.slock = asyncio.Lock()
        self.reader: Optional[asyncio.Task] = None


class _HarnessPool:
    """DOPT_AGENT_THREADS harness workers for one agent-loop worker process. The launcher sets
    DOPT_AGENT_THREADS = max(1, (allocated CPUs - 16) // agent.num_workers), so all workers together
    never run more solver processes than the allocation has CPUs: T1 (ngspice, 180 s timeout) and T2
    (XFOIL in a fresh process, 60 s timeout) return a solver failure when a call times out under load."""

    def __init__(self, n: int, python: str, tokenizer: str):
        self.loop = asyncio.get_running_loop()
        self.python = python
        self.tokenizer = tokenizer
        self.procs = [_Proc(i) for i in range(max(1, n))]
        self.close_ids: Optional[List[int]] = None
        env = {k: v for k, v in os.environ.items()
               if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONUSERBASE", "PYTHONEXECUTABLE")}
        env.update({
            "PYTHONPATH": os.pathsep.join([_HARNESS_ROOT, _IMPL_ROOT]),
            "PYTHONNOUSERSITE": "1", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false",
            # the solver bundle's env.sh values, which measurement runs with (dopt_bundle_build.sh env.sh)
            "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "PYTHONHASHSEED": "0",
        })
        self.env = env

    async def _start(self, p: _Proc):
        async with p.slock:
            if not p.dead and p.proc is not None and p.proc.returncode is None:
                return
            p.proc = await asyncio.create_subprocess_exec(
                self.python, "-m", "dopt_rl.harness_worker", "--tokenizer", self.tokenizer,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=None,
                env=self.env, cwd=_IMPL_ROOT, limit=_LINE_LIMIT)
            p.gen += 1
            p.dead = False
            p.pending = {}
            p.reader = asyncio.ensure_future(self._read(p, p.proc, p.pending))
            try:
                hello = await self._request(p, "hello", {})
            except BaseException:
                p.dead = True
                if p.proc.returncode is None:
                    p.proc.kill()
                raise
            if self.close_ids is None:              # the measurement tokenizer's ids of CLOSE_TEXT
                self.close_ids = [int(x) for x in hello["close_ids"]]
                logger.warning("dopt harness worker: python %s, transformers %s, close ids %s",
                               hello.get("python"), hello.get("transformers"), self.close_ids)

    async def _read(self, p: _Proc, proc, pending: Dict[int, asyncio.Future]):
        try:
            while True:
                line = await proc.stdout.readline()
                if not line:
                    break
                try:
                    msg = json.loads(line)
                except ValueError:
                    logger.error("harness worker %d: unreadable line %r", p.idx, line[:200])
                    continue
                fut = pending.pop(msg.get("id"), None)
                if fut is not None and not fut.done():
                    fut.set_result(msg)
        except Exception:                                   # noqa: BLE001
            logger.exception("harness worker %d: reader failed", p.idx)
        finally:
            if p.proc is proc:
                p.dead = True
            err = RuntimeError(f"harness worker {p.idx} (pid {proc.pid}) exited")
            for fut in pending.values():
                if not fut.done():
                    fut.set_exception(err)
            pending.clear()
            try:
                if proc.returncode is None:                 # reader failed on a live process: replace it
                    proc.kill()
            except ProcessLookupError:
                pass
            try:
                rc = await proc.wait()
                logger.warning("harness worker %d (pid %s) exited with code %s", p.idx, proc.pid, rc)
            except Exception:                               # noqa: BLE001
                pass

    async def _request(self, p: _Proc, op: str, payload: dict) -> dict:
        if p.dead or p.proc is None:
            raise RuntimeError(f"harness worker {p.idx} is not running")
        p.next_id += 1
        rid = p.next_id
        fut = self.loop.create_future()
        pending = p.pending
        pending[rid] = fut
        line = (json.dumps({"id": rid, "op": op, **payload}, ensure_ascii=True, default=_jd) + "\n").encode("utf-8")
        try:
            async with p.wlock:
                p.proc.stdin.write(line)
                await p.proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError, RuntimeError) as e:
            pending.pop(rid, None)
            raise RuntimeError(f"harness worker {p.idx}: write failed: {e}") from e
        msg = await fut
        if not msg.get("ok"):
            raise HarnessError(f"harness worker {p.idx} op {op}: {msg.get('error')}")
        return msg["res"]

    async def acquire(self):
        p = min(self.procs, key=lambda q: (q.active, q.idx))
        p.active += 1
        try:
            if p.dead or p.proc is None or p.proc.returncode is not None:
                await self._start(p)
        except BaseException:
            p.active -= 1
            raise
        return p, p.gen

    def release(self, h):
        h[0].active -= 1

    async def call(self, h, op: str, **payload) -> dict:
        p, gen = h
        if p.gen != gen:
            raise RuntimeError(f"harness worker {p.idx} restarted: the session's state is gone")
        return await self._request(p, op, payload)

    def notify(self, h, op: str, **payload) -> None:
        """Fire and forget (close after a failure or a cancellation); the response is ignored."""
        p, gen = h
        if p.gen != gen or p.dead or p.proc is None:
            return
        try:
            p.proc.stdin.write((json.dumps({"id": 0, "op": op, **payload}, ensure_ascii=True, default=_jd)
                                + "\n").encode("utf-8"))
        except Exception:                                   # noqa: BLE001
            pass


_HP: Optional[_HarnessPool] = None


def _harness_pool(model_path: str) -> _HarnessPool:
    global _HP
    loop = asyncio.get_running_loop()
    if _HP is None or _HP.loop is not loop:
        python = os.environ.get("DOPT_PYTHON") or os.environ.get("DOPT_PY")
        if not python:
            raise RuntimeError("DOPT_PYTHON unset: source the solver bundle's env.sh (scripts/b1_stage.sh)")
        _HP = _HarnessPool(int(os.environ.get("DOPT_AGENT_THREADS", "2")), python, model_path)
    return _HP


# ───────────────────────────────────── the loop ─────────────────────────────────────

class DoptB1AgentLoop(AgentLoopBase):
    """Registered through configs/agent_loops.yaml (verl/experimental/agent_loop/agent_loop.py:563-569);
    hydra.utils.instantiate passes the yaml keys (incl. `name`) and the worker's objects as kwargs,
    one instance per session (agent_loop.py:713-724)."""

    def __init__(self, *args, k_calls: int = 2, answer_cap: int = 1024, log_dir: Optional[str] = None,
                 name: Optional[str] = None, presence_penalty: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.pp = float(presence_penalty or 0.0)                # > 0: two-request decisions (_decide2)
        if self.pp != ST.PP:
            raise RuntimeError(f"mpr1: presence_penalty {self.pp} of the rollout, {ST.PP} in the policy term (DOPT_MPR_PP)")
        if not os.path.exists(FORMAT_V2_MARKER):
            raise RuntimeError(f"dopt checkout lacks {FORMAT_V2_MARKER} (prompt format v2)")
        tok = self.tokenizer
        self.k = int(k_calls)
        self.k_dec_max = self.k + 1                             # bounds rows per session (free revisits)
        self.cap = int(answer_cap)
        self.max_len = MAX_MODEL_LEN                            # format v2 #4: one serving length for every actor
        self.model_path = str(self.config.actor_rollout_ref.model.path)
        self.think_end = tok.convert_tokens_to_ids("</think>")
        self.im_end = tok.convert_tokens_to_ids("<|im_end|>")
        eos, self.rep_pen = _generation_defaults(self.model_path)
        # generation_config.json of snapshot 1d4bf0f2 (read on Orchard 12-03): eos_token_id [248046 <|im_end|>,
        #   248044 <|endoftext|>], temperature 1.0 / top_k 20 / top_p 0.95, no repetition / presence / frequency
        #   penalty (so rep_pen = 1.0). The fallback below assumes the same two ids.
        eos = set(eos)
        if not eos:
            eos = {tok.convert_tokens_to_ids("<|endoftext|>")}
        self.eos_ids = frozenset(eos | {self.im_end})
        self.log_dir = log_dir
        self.close_text_ids = [int(x) for x in tok.encode(CLOSE_TEXT, add_special_tokens=False)]   # gpk1

    def _guided(self, P: List[int], g: dict, budget: int) -> dict:
        """gpk1 (STAGE14_GEMINI.md 3.2 B, gate amendment 1): the first decision of a guided session is the stored bridge
        y_g = z + CLOSE + answer, fcr1g17's own whole reply to the hinted prompt (thinking, rationale, its own ACTION and PARENT;
        STAGE14 "Final form of the guided replies"), as written by gpk1_prep/bridge_select4.py; ids = tok(z) + tok(CLOSE_TEXT) +
        tok(answer) + <|im_end|>, every token mask 1 (the ids bridge_gen4.py scored for log pi_ref). The harness steps it like any
        reply; the session then continues with the current policy for the cell's remaining calls."""
        tok = self.tokenizer
        z, answer = str(g["z"]), str(g["answer"])
        zt = [int(x) for x in tok.encode(z, add_special_tokens=False)]
        if len(zt) > budget:
            raise RuntimeError(f"gpk1: guided think {len(zt)} tokens > budget {budget}")
        think = zt + list(self.close_text_ids)
        ans = [int(x) for x in tok.encode(answer, add_special_tokens=False)] + [int(self.im_end)]
        return {
            "think": think, "tl": [0.0] * len(think), "close": [], "ans": ans, "al": [0.0] * len(ans), "n_req": 0,
            "xfs": [{}], "hidden_stop": 0,
            "reply": {
                "model": "b1_learner", "seed": None, "latency_s": 0.0, "reasoning": z, "answer": answer.strip(),
                "think_end": "closed", "think_tokens": len(zt), "think_budget": budget, "forced_close": False,
                "finish_reason": "stop", "prompt_tokens": len(P), "answer_tokens": len(ans),
                "ids_method": ["gpk1_guided", "gpk1_guided"], "usage": None, "error": None,
            },
        }

    def _chain_rows(self, sampling_params, info, ch: dict, step: int) -> List[AgentLoopOutput]:
        """mpr1 (STAGE15_GEMINI_v2.md gate, A5-A6): the stored chain of a mixed visit (verified replies of the base 27B or of Flash), one
        row per turn: the plain prompt ids the live harness function rendered at build time, the reply ids (z + CLOSE + answer +
        <|im_end|>, every token mask 1), and the window return stored with the chain (D = 0). Nothing is generated or stepped."""
        with open(ch["file"], encoding="utf-8") as f:
            c = json.load(f)
        if c["gid"] != ch["gid"] or len(c["turns"]) != int(c["L"]):
            raise RuntimeError(f"mpr1: chain file {ch['file']} does not hold {ch['gid']}")
        outs: List[AgentLoopOutput] = []
        gmin, gmax = _global_steps([{}], max(0, step - 1))
        for j, t in enumerate(c["turns"]):
            y = [int(x) for x in t["y"]]
            outs.append(AgentLoopOutput(
                prompt_ids=[int(x) for x in t["P"]], response_ids=y, response_mask=[1] * len(y),
                response_logprobs=[0.0] * len(y) if sampling_params.get("logprobs") else None,
                num_turns=2, metrics=AgentLoopMetrics(),
                extra_fields={
                    "min_global_steps": gmin, "max_global_steps": gmax,
                    "dopt": {
                        "j": j, "c": j, "r": 0.0, "u": 0.0, "kind": "solve", "call": None, "parent": t["parent"],
                        "action": t["action"], "think_end": "closed", "think_tokens": int(t["think_tokens"]),
                        "answer_tokens": int(t["answer_tokens"]), "gen_requests": 0, "hidden_stop": 0, "cached": None,
                        "prefix_id": info["prefix_id"], "stratum": info["stratum"], "family_id": info["family_id"],
                        "phase0": info.get("phase"), "prompt_len": len(t["P"]), "k_used": None, "node": None, "lin": True,
                        "c_abs": None, "cls": info.get("cls"), "k_calls": info.get("window"), "rep": None,
                        "sgo": {**{k: (info.get("sgo") or {}).get(k) for k in ("cell", "half", "R_T")}, "guided": 0,
                                "n_traces": 1, "gid": t["gid"], "chain": c["gid"], "L": int(c["L"]),
                                "writer": c.get("writer")}}}))
        outs[0].extra_fields["dopt"].update({"Gp": float(c["G"]), "D": float(c["D"]), "pv": True, "x_T": [],
                                             "sgo_val": {"R": float(c["R"]), "G_U": float(c["G"]), "D_U": float(c["D"]),
                                                         "mode": "stored_chain"}})
        last_out = outs[-1]
        last_out.reward_score = 0.0                     # metrics only, as for a deferred session
        last_out.extra_fields["reward_extra_info"] = {"R": 0.0, "G": 0.0, "n_dec": float(len(outs)), "feasible_end": 0.0}
        last_out.extra_fields["dopt_session"] = None
        return outs

    # ── one generate request ─────────────────────────────────────────────────────
    async def _gen(self, rid: str, prompt_ids: List[int], sp: dict, max_tokens: int,
                   stop: Optional[List[int]] = None):
        params = dict(sp)                                       # V1 shares sp across siblings: never mutate it
        params["max_tokens"] = int(max_tokens)
        params["stop_token_ids"] = list(stop) if stop else [self.im_end]
        params["min_p"] = 0.0                                   # dopt/llm.py LLMActor sends min_p 0.0
        params["repetition_penalty"] = self.rep_pen             # measurement server: generation_config.json
        if self.pp > 0:                                         # dopt/llm.py sends it on both requests
            params["presence_penalty"] = self.pp
        out = await self.server_manager.generate(rid, prompt_ids=list(prompt_ids), sampling_params=params)
        if out.stop_reason == "aborted":
            raise _Aborted()
        ids = [int(t) for t in out.token_ids]
        lps = [float(x) for x in out.log_probs] if out.log_probs is not None else [0.0] * len(ids)
        return ids, lps, dict(out.extra_fields or {})

    def _cut_answer(self, ids, lps):
        ids, lps = ids[: self.cap], lps[: self.cap]
        for e, t in enumerate(ids):
            if t in self.eos_ids:
                return ids[: e + 1], lps[: e + 1], "stop"
        return ids, lps, "length"

    async def _decide(self, rid: str, P: List[int], sp: dict, budget: int, close_ids: List[int]) -> dict:
        t0 = time.time()
        ids, lps, xf = await self._gen(rid, P, sp, budget + self.cap)
        xfs = [xf]
        head = ids[:budget]
        if self.think_end in head:                                   # natural close
            i = head.index(self.think_end)
            think, tl = ids[: i + 1], lps[: i + 1]                   # sampled '</think>' stays, mask 1
            ans, al, fin = self._cut_answer(ids[i + 1:], lps[i + 1:])
            close, end, n_req, n_think = [], "closed", 1, i
        else:
            eos = next((p for p, t in enumerate(head) if t in self.eos_ids), None)
            if eos is not None:
                end = "im_end"
                if head[eos] == self.im_end:                         # dropped, as dopt/llm.py
                    think, tl = ids[:eos], lps[:eos]
                else:                                                # dopt/llm.py keeps another EOS id
                    think, tl = ids[: eos + 1], lps[: eos + 1]
            else:
                end, think, tl = "budget", head, lps[:budget]
            close = list(close_ids)                                  # forced: mask 0
            a_ids, a_lps, xf2 = await self._gen(rid, P + think + close, sp, self.cap)
            xfs.append(xf2)
            ans, al, fin = self._cut_answer(a_ids, a_lps)
            n_req, n_think = 2, len(think)
        reasoning = self.tokenizer.decode(think[:n_think], skip_special_tokens=False,
                                          clean_up_tokenization_spaces=False)
        answer = self.tokenizer.decode(ans, skip_special_tokens=False,
                                       clean_up_tokenization_spaces=False).replace("<|im_end|>", "").strip()
        # TODO(confirm): tokenizer.decode(skip_special_tokens=False) equals the vLLM detokenised text
        #   that dopt/llm.py parses (relevant only for whitespace / special-token edge cases).
        return {
            "think": think, "tl": tl, "close": close, "ans": ans, "al": al, "n_req": n_req, "xfs": xfs,
            "reply": {   # the fields of dopt/llm.py LLMActor.reply (student reply record), no token ids
                "model": "b1_learner", "seed": None, "latency_s": round(time.time() - t0, 3),
                "reasoning": reasoning, "answer": answer, "think_end": end, "think_tokens": n_think,
                "think_budget": budget, "forced_close": end != "closed", "finish_reason": fin,
                "prompt_tokens": len(P), "answer_tokens": len(ans), "ids_method": ["server"] * n_req,
                "usage": None, "error": None,
            },
        }

    async def _decide2(self, rid: str, P: List[int], sp: dict, budget: int, close_ids: List[int]) -> dict:
        """dopt/llm.py LLMActor.reply as two generate requests (presence_penalty > 0)."""
        t0 = time.time()
        # think request: stop at '</think>'; <|im_end|> is listed as well, which equals measurement's stop
        # behaviour because <|im_end|> is a generation-config EOS id there (the server stops on it either way)
        ids, lps, xf = await self._gen(rid, P, sp, budget, stop=[self.think_end, self.im_end])
        kt = ST.pack(ids, xf)                         # mpr1: the engine's kept set and used bits per token
        xfs = [xf]
        ids, lps = ids[:budget], lps[:budget]
        kt = kt[:budget]
        hidden = 0
        if ids and ids[-1] == self.think_end:                        # natural close: sampled '</think>', mask 1
            end, think, tl, close = "closed", ids, lps, []
            n_think = len(ids) - 1
        elif ids and ids[-1] in self.eos_ids:                        # EOS before '</think>'
            end = "im_end"
            if ids[-1] == self.im_end:                               # dropped, as dopt/llm.py
                think, tl = ids[:-1], lps[:-1]
                kt = kt[:-1]
            else:                                                    # dopt/llm.py keeps another EOS id
                think, tl = ids, lps
            close, n_think = list(close_ids), len(think)
        elif len(ids) >= budget:                                     # think budget reached
            end, think, tl, close = "budget", ids, lps, list(close_ids)
            n_think = len(think)
        else:
            # stopped before the budget with no stop id in token_ids: the server returned the stop token
            # outside token_ids. '</think>' is the only stop id that is not an EOS, so the decision closed
            # naturally: append it (mask 1, log-prob 0; the rollout log-prob feeds metrics only in bypass mode)
            end, think, tl, close = "closed", ids + [self.think_end], lps + [0.0], []
            n_think, hidden = len(ids), 1
            kt = np.concatenate([kt, ST.empty(1)])                   # no engine record: outside the policy term
        # answer request from P + think (+ forced close), as dopt/llm.py: P + tids + close
        a_ids, a_lps, xf2 = await self._gen(rid, P + think + close, sp, self.cap, stop=[self.im_end])
        ka = ST.pack(a_ids, xf2)
        xfs.append(xf2)
        ans, al, fin = self._cut_answer(a_ids, a_lps)
        reasoning = self.tokenizer.decode(think[:n_think], skip_special_tokens=False,
                                          clean_up_tokenization_spaces=False)
        answer = self.tokenizer.decode(ans, skip_special_tokens=False,
                                       clean_up_tokenization_spaces=False).replace("<|im_end|>", "").strip()
        return {
            "think": think, "tl": tl, "close": close, "ans": ans, "al": al, "n_req": 2, "xfs": xfs,
            "hidden_stop": hidden,
            "kept": np.concatenate([kt, ST.empty(len(close)), ka[:len(ans)]]),
            "reply": {
                "model": "b1_learner", "seed": None, "latency_s": round(time.time() - t0, 3),
                "reasoning": reasoning, "answer": answer, "think_end": end, "think_tokens": n_think,
                "think_budget": budget, "forced_close": end != "closed", "finish_reason": fin,
                "prompt_tokens": len(P), "answer_tokens": len(ans), "ids_method": ["server", "server"],
                "usage": None, "error": None,
            },
        }

    # ── one session ──────────────────────────────────────────────────────────────
    async def run(self, sampling_params: dict[str, Any], **kwargs) -> List[AgentLoopOutput]:
        info = dict(kwargs["extra_info"])          # pool entry (pool.py), passed as a dataset field
        uid = str(kwargs["uid"])                   # agent_loop_tq.py:113, 131 (the row's uid is in **prompt)
        sess = int(kwargs["session_id"])
        step = int(kwargs.get("global_steps", 0) or 0)
        try:
            return await self._session(sampling_params, info, uid, sess, step)
        except _Aborted:
            logger.warning("generation aborted for %s_%s: session returns no rows", uid, sess)
            return []
        except Exception:                          # noqa: BLE001  harness / endpoint failure: no rows
            logger.exception("dopt session %s_%s (prefix %s) failed: no rows", uid, sess, info.get("prefix_id"))
            return []

    async def _session(self, sampling_params, info, uid, sess, step) -> List[AgentLoopOutput]:
        if info.get("anchor") and int(sess) > 0:   # sgo1: one reply per anchor start (session 0)
            return []
        if info.get("tree"):
            return await self._tree(sampling_params, info, uid, sess, step)
        ch = (info.get("gpk") or {}).get("chain")
        if ch is not None and int(sess) >= GPK_N_ON:   # gpk1i: the stored chain is session 6; session 7 is not run
            return self._chain_rows(sampling_params, info, ch, step) if int(sess) == GPK_N_ON else []
        hp = _harness_pool(self.model_path)
        sampling = {k: sampling_params.get(k) for k in ("temperature", "top_p", "top_k")}
        sampling.update({"min_p": 0.0, "repetition_penalty": self.rep_pen})
        if self.pp > 0:
            sampling["presence_penalty"] = self.pp
        decide = self._decide2 if self.pp > 0 else self._decide
        meta = {"kind": "llm", "actor_id": "b1_learner", "model": "b1_learner",
                "checkpoint": f"global_step_{step}", "sampling": sampling,
                "answer_cap": self.cap, "max_model_len": self.max_len,
                "think_mode": "forced_close_kshot3" if self.pp > 0 else "forced_close_kshot3_single_request",
                "close_text": CLOSE_TEXT,
                "render": "apply_chat_template", "chat_template_kwargs": dict(TEMPLATE_KWARGS)}
        key = f"{uid}_{sess}_{uuid4().hex[:8]}"
        h = await hp.acquire()
        opened = False
        handed = False
        try:
            res = await hp.call(h, "open", key=key, info=info, meta=meta, k_calls=self.k,
                                k_dec_max=self.k_dec_max, answer_cap=self.cap)
            if res.get("mismatch"):
                logger.warning("prefix %s restore mismatches %s: no rows", info.get("prefix_id"), res["mismatch"])
                return []      # the sampler retires a prefix whose draw returns no rows (pool.observe)
            opened = True
            budget, phase0 = int(res["think_budget"]), str(res["phase0"])
            close_ids = list(hp.close_ids)
            rid = uuid4().hex                       # sticky routing key for every request of the session
            if info.get("anchor"):                  # mfr1: T2pub|anchor, one reply, no step
                nxt = res["next"]
                if nxt.get("P") is None:
                    return []
                P = list(nxt["P"])
                d = await decide(rid, P, dict(sampling_params), budget, close_ids)
                resp = d["think"] + d["close"] + d["ans"]
                mask = [1] * len(d["think"]) + [0] * len(d["close"]) + [1] * len(d["ans"])
                lps = d["tl"] + [0.0] * len(d["close"]) + d["al"]
                gmin, gmax = _global_steps(d["xfs"], max(0, step - 1))
                o = AgentLoopOutput(
                    prompt_ids=P, response_ids=resp, response_mask=mask,
                    response_logprobs=lps if sampling_params.get("logprobs") else None,
                    num_turns=2, metrics=AgentLoopMetrics(),
                    extra_fields={
                        "min_global_steps": gmin, "max_global_steps": gmax,
                        "kept": d.get("kept"),
                        "dopt": {"j": 0, "c": 0, "r": 0.0, "u": 0.0, "kind": "anchor", "kl_anchor": True,
                                 "think_end": d["reply"]["think_end"], "think_tokens": d["reply"]["think_tokens"],
                                 "answer_tokens": len(d["ans"]), "gen_requests": d["n_req"],
                                 "hidden_stop": d.get("hidden_stop", 0),
                                 "cached": (d["xfs"][0] or {}).get("num_cached_tokens"),
                                 "prefix_id": info["prefix_id"], "stratum": info["stratum"],
                                 "family_id": info["family_id"], "phase0": "anchor", "prompt_len": len(P),
                                 "k_used": nxt.get("k_used"), "Gp": None, "D": None, "pv": False, "rep": None}})
                o.reward_score = 0.0
                o.extra_fields["reward_extra_info"] = {"R": 0.0, "G": 0.0, "n_dec": 1.0, "feasible_end": 0.0}
                o.extra_fields["dopt_session"] = None
                return [o]                          # finally: close (opened, not handed)
            outs: List[AgentLoopOutput] = []
            rs: List[float] = []
            cs: List[int] = []
            pend: Dict[int, List[str]] = {}         # imp1d: row index -> cache paths its reward waits on
            pkp: List[str] = list(res.get("pk_pending") or [])   # pkb1: L_20 searches the basin values need
            lins: List[bool] = []
            sp = dict(sampling_params)
            nxt = res["next"]
            gslot = _gpk_slot(info, sess)            # gpk1: the guided trace of this session (bridge starts, sess 6-7)
            while nxt.get("P") is not None:         # None: done / k calls / k + 1 decisions / feasible / overflow
                P, k_used = list(nxt["P"]), nxt["k_used"]
                if gslot is not None and not outs:
                    d = self._guided(P, gslot, budget)
                else:
                    d = await decide(rid, P, sp, budget, close_ids)
                st = await hp.call(h, "step", key=key, reply=d["reply"])
                r, u, c_before = float(st["r"]), float(st["u"]), int(st["c_before"])
                if st.get("pending"):
                    pend[len(outs)] = list(st["pending"])
                pkp.extend(st.get("pk_pending") or [])
                lins.append(bool(st.get("lin")))
                rs.append(r)
                cs.append(c_before)
                resp = d["think"] + d["close"] + d["ans"]
                mask = [1] * len(d["think"]) + [0] * len(d["close"]) + [1] * len(d["ans"])
                lps = d["tl"] + [0.0] * len(d["close"]) + d["al"]
                gmin, gmax = _global_steps(d["xfs"], max(0, step - 1))
                outs.append(AgentLoopOutput(                # verl/experimental/agent_loop/agent_loop.py:88-191
                    prompt_ids=P, response_ids=resp, response_mask=mask,
                    # V1 sets sampling_params["logprobs"] = rollout.calculate_log_probs (agent_loop_tq.py:66-72)
                    response_logprobs=lps if sampling_params.get("logprobs") else None,
                    num_turns=2, metrics=AgentLoopMetrics(),
                    extra_fields={
                        "min_global_steps": gmin, "max_global_steps": gmax,
                        "kept": d.get("kept"),
                        "dopt": {
                            "j": len(outs), "c": c_before, "r": r, "u": u, "kind": st["kind"],
                            "call": st.get("call"), "parent": st.get("parent"), "action": st.get("action"),
                            "think_end": d["reply"]["think_end"], "think_tokens": d["reply"]["think_tokens"],
                            "answer_tokens": len(d["ans"]), "gen_requests": d["n_req"],
                            "hidden_stop": d.get("hidden_stop", 0),
                            "cached": (d["xfs"][0] or {}).get("num_cached_tokens"),
                            "prefix_id": info["prefix_id"], "stratum": info["stratum"],
                            "family_id": info["family_id"], "phase0": phase0, "prompt_len": len(P),
                            "k_used": k_used,
                            "node": st.get("node"), "lin": bool(st.get("lin")), "c_abs": st.get("c_abs"),
                            "cls": info.get("cls"), "k_calls": res.get("window"),
                            "rep": info.get("replay"),            # exr1: the E_c record of a replay draw
                            "sgo": ({**{k: (info.get("sgo") or {}).get(k) for k in ("cell", "half", "R_T")},
                                     "guided": (None if gslot is None else int(gslot["trace"])),   # gpk1
                                     "n_traces": (None if gslot is None else int(gslot["n_traces"])),
                                     "gid": (None if gslot is None else gslot.get("gid"))}   # gpk1 final form
                                    if info.get("value_fn") == "sgo1" else None),   # sgo1
                        }}))
                if info.get("value_fn") == "sgo1" and len(outs) == 1:       # sgo1: the teacher's prompt of the j = 0 row
                    outs[0].extra_fields["dopt"]["x_T"] = list(res.get("x_T") or [])
                nxt = st["next"]

            if not outs:
                return []                               # V1 logs a warning, no rows (agent_loop_tq.py:161-163)
            log_path = None
            if self.log_dir:
                # keyed by the dataset row's uid: two draws of one prefix in an update never share a file
                log_path = os.path.join(self.log_dir, f"step{step:05d}", f"{uid}__s{sess}.jsonl")
            gam = float(info["gamma"]) if info.get("gamma") is not None else GAMMA

            async def fin() -> dict:
                """imp1d / pkb1 / txr1 session end, unchanged: the waits, the rewards, the harness end and the values.
                Owns the harness handle from here on."""
                done = False
                try:
                    r_upd: Dict[int, float] = {}
                    if pend:                            # imp1d: rewards of rows that waited on a local search
                        await _await_files({p for v in pend.values() for p in v})
                        idx = sorted(pend)
                        rr = await hp.call(h, "rewards", key=key, idx=idx)
                        for j, r in zip(idx, rr["r"]):
                            r_upd[j] = float(r)
                    rs2 = list(rs)
                    for j, r in r_upd.items():
                        rs2[j] = r
                    # imp1: the cell's gamma (pool.py stamps data.dopt_cell_gamma as extra_info["gamma"]; absent: GAMMA)
                    total, R = session_returns(rs2, cs, gam)
                    # end state as a learner prefix (admitted only if a further k calls fit) and the lean log
                    if pkp and phase0 != "repair":      # pkb1: the basin values read these searches
                        await _await_files(set(pkp))
                    en = await hp.call(h, "end", key=key, log_path=log_path, value=True)
                    done = True
                finally:
                    if not done:
                        hp.notify(h, "close", key=key)
                    hp.release(h)
                if en.get("sgo_pending"):               # gpk1d: the value's runs, awaited without holding the worker
                    await _await_files(set(en["sgo_pending"]))
                    try:
                        en["sgo"] = await hp.call(h, "sgo_value", key=key)
                    except Exception as e:              # noqa: BLE001  the worker restarted: the session is unvalued
                        en["sgo"] = {"error": f"sgo_value: {e!r}"[-1000:]}
                # pkb1: the session's one trained return, on its first row
                pk = en.get("pk")
                sg = en.get("sgo") if info.get("value_fn") == "sgo1" else None
                if info.get("value_fn") == "sgo1":
                    # sgo1: the window's R, D (harness_worker.py op_end, dopt_rl/sgo_value.py); unvalued on an error
                    # gpk1g: the trained return is G_U, D_U (pkb1's basin utilities, sgo_value.u_fields); R, D stay raw
                    pv = isinstance(sg, dict) and "G_U" in sg and "error" not in sg
                    Gp = float(sg["G_U"]) if pv else 0.0
                    Dv = float(sg["D_U"]) if pv else 0.0
                    if not pv:
                        logger.warning("sgo1: session %s_%s unvalued: %s", uid, sess, str((sg or {}).get("error"))[-300:])
                elif phase0 == "repair" and info.get("reward_fn") == "fcr1x":
                    # fcr1: the crossing's own payment (reward.reward_fcr1x; nonzero on at most the last row), no lineage
                    # filter, no discount; 0 when the window stays infeasible
                    Gp, Dv, pv = float(sum(rs2)), 0.0, True
                elif phase0 == "repair":
                    Gp = float(sum(gam ** max(0, cs[t] - cs[0]) * rs2[t] for t in range(len(rs2)) if lins[t]))
                    Dv, pv = 0.0, True
                else:
                    pv = bool(pk) and "Gp" in pk
                    Gp = float(pk["Gp"]) if pv else 0.0
                    Dv = float(pk["D"]) if pv else 0.0
                    if not pv:
                        logger.warning("pkb1: session %s_%s unvalued: %s", uid, sess, str((pk or {}).get("error"))[-300:])
                d0 = {"Gp": Gp, "D": Dv, "pv": pv}
                if sg is not None:                  # sgo1: the oracle record of the window
                    d0["sgo_val"] = {k: sg.get(k) for k in ("R", "D", "mode", "value", "crossed", "c_feas", "O_start",
                                                            "raw_gain", "sv", "residual", "F0", "F_end", "same_class",
                                                            "calls", "error", "G_U", "D_U", "u_kind", "u_scale",
                                                            "u_error")}
                if pk and pv:
                    d0["pk"] = {k: pk.get(k) for k in ("I0", "I_end", "B_end", "lineage_nodes", "resid_cut",
                                                       "resid_missing", "drop_cut", "classes_end", "fin_missing",
                                                       "ls_runs", "c_last_G", "c_drop")}
                return {"r": r_upd, "d0": d0, "R": R,
                        "rei": {"R": R, "G": total, "n_dec": float(len(outs)), "feasible_end": float(en["feasible_end"])},
                        "session": {
                            "log": log_path, "end_calls": en["end_calls"], "B": en["B"], "done": bool(en["done"]),
                            "end_fit": en["end_fit"], "phase_end": en["phase_end"],
                            "family": info["family"], "family_id": info["family_id"], "problem_id": info["problem_id"],
                            "group_id": info.get("group_id"), "s_P": info["s_P"], "decisions_end": en["decisions_end"],
                            "from_prefix": info["prefix_id"], "cls_end": en.get("cls_end"),
                            "arch": en.get("arch")}}        # fcr1: the flat session's archive records (pool.py)

            handed = True                               # fin() releases the handle
            if _defer_on(self.log_dir):
                dpath = os.path.join(self.log_dir, f"step{step:05d}", "defer", f"{uid}__s{sess}.json")
                _defer_start(dpath, fin())
                for o in outs:
                    o.extra_fields["dopt"]["defer"] = dpath
                last_out = outs[-1]
                last_out.reward_score = 0.0             # metrics only; the trained return comes from the file
                last_out.extra_fields["reward_extra_info"] = {"R": 0.0, "G": 0.0, "n_dec": float(len(outs)),
                                                              "feasible_end": 0.0}
                last_out.extra_fields["dopt_session"] = {"defer": dpath}
                return outs
            res_f = await fin()
        finally:
            if not handed:
                if opened:
                    hp.notify(h, "close", key=key)
                hp.release(h)
        for j, r in res_f["r"].items():
            outs[j].extra_fields["dopt"]["r"] = float(r)
        outs[0].extra_fields["dopt"].update(res_f["d0"])
        last_out = outs[-1]
        # V1 copies the final output's reward_score and reward_extra_info to every row of the
        # session (agent_loop_tq.py:177-180); per-call values therefore travel in extra_fields["dopt"].
        # Setting reward_score here skips veRL's reward loop (agent_loop.py _compute_score).
        last_out.reward_score = res_f["R"]
        last_out.extra_fields["reward_extra_info"] = res_f["rei"]
        last_out.extra_fields["dopt_session"] = res_f["session"]
        return outs


    # ── txr1: one trunk and its two leaves ───────────────────────────────────────────────────────────────────────
    def _meta_sampling(self, sampling_params, step):
        sampling = {k: sampling_params.get(k) for k in ("temperature", "top_p", "top_k")}
        sampling.update({"min_p": 0.0, "repetition_penalty": self.rep_pen})
        if self.pp > 0:
            sampling["presence_penalty"] = self.pp
        meta = {"kind": "llm", "actor_id": "b1_learner", "model": "b1_learner",
                "checkpoint": f"global_step_{step}", "sampling": sampling,
                "answer_cap": self.cap, "max_model_len": self.max_len,
                "think_mode": "forced_close_kshot3" if self.pp > 0 else "forced_close_kshot3_single_request",
                "close_text": CLOSE_TEXT,
                "render": "apply_chat_template", "chat_template_kwargs": dict(TEMPLATE_KWARGS)}
        return meta

    async def _segment(self, hp, sampling_params, info, meta, key, rid, step, tag, log_path, value,
                       defer=None):
        """One segment (trunk or leaf): open, decisions, (leaf: operator runs awaited), end. Returns (outs, res, en).
        txr1e: defer = (path, post) for a leaf: the operator wait and the end run in the background, post(en) goes to
        path, and en = {"defer": path} is returned at once."""
        decide = self._decide2 if self.pp > 0 else self._decide
        h = await hp.acquire()
        opened = False
        handed = False
        try:
            res = await hp.call(h, "open", key=key, info=info, meta=meta, k_calls=self.k,
                                k_dec_max=self.k_dec_max, answer_cap=self.cap)
            if res.get("mismatch"):
                logger.warning("txr1 %s: prefix %s restore mismatches %s", tag, info.get("prefix_id"), res["mismatch"])
                return [], res, None
            opened = True
            budget, phase0 = int(res["think_budget"]), str(res["phase0"])
            close_ids = list(hp.close_ids)
            outs: List[AgentLoopOutput] = []
            sp = dict(sampling_params)
            nxt = res["next"]
            while nxt.get("P") is not None:
                P, k_used = list(nxt["P"]), nxt["k_used"]
                d = await decide(rid, P, sp, budget, close_ids)
                st = await hp.call(h, "step", key=key, reply=d["reply"])
                r, u, c_before = float(st["r"]), float(st["u"]), int(st["c_before"])
                resp = d["think"] + d["close"] + d["ans"]
                mask = [1] * len(d["think"]) + [0] * len(d["close"]) + [1] * len(d["ans"])
                lps = d["tl"] + [0.0] * len(d["close"]) + d["al"]
                gmin, gmax = _global_steps(d["xfs"], max(0, step - 1))
                outs.append(AgentLoopOutput(
                    prompt_ids=P, response_ids=resp, response_mask=mask,
                    response_logprobs=lps if sampling_params.get("logprobs") else None,
                    num_turns=2, metrics=AgentLoopMetrics(),
                    extra_fields={
                        "min_global_steps": gmin, "max_global_steps": gmax,
                        "dopt": {
                            "j": 0, "c": c_before, "r": r, "u": u, "kind": st["kind"],
                            "call": st.get("call"), "parent": st.get("parent"), "action": st.get("action"),
                            "think_end": d["reply"]["think_end"], "think_tokens": d["reply"]["think_tokens"],
                            "answer_tokens": len(d["ans"]), "gen_requests": d["n_req"],
                            "hidden_stop": d.get("hidden_stop", 0),
                            "cached": (d["xfs"][0] or {}).get("num_cached_tokens"),
                            "prefix_id": info["prefix_id"], "stratum": info["stratum"],
                            "family_id": info["family_id"], "phase0": phase0, "prompt_len": len(P),
                            "k_used": k_used,
                            "node": st.get("node"), "lin": bool(st.get("lin")), "c_abs": st.get("c_abs"),
                            "cls": info.get("cls"), "k_calls": res.get("window"),
                            "rep": info.get("replay"),            # exr1: the E_c record of a replay draw
                        }}))
                nxt = st["next"]
            if value == "tree" and outs:
                need = await hp.call(h, "tree_need", key=key)

                async def fin():
                    done = False
                    try:
                        if need.get("pending"):
                            await _await_files(set(need["pending"]))
                        en_ = await hp.call(h, "end", key=key, log_path=log_path, value=value)
                        done = True
                    finally:
                        if not done:
                            hp.notify(h, "close", key=key)
                        hp.release(h)
                    return en_

                handed = True                           # fin() releases the handle
                if defer is not None:
                    path, post = defer

                    async def fin_post():
                        return post(await fin())
                    _defer_start(path, fin_post())
                    return outs, res, {"defer": path}
                return outs, res, await fin()
            en = await hp.call(h, "end", key=key, log_path=log_path, value=value if outs else None)
            opened = False
            return outs, res, en
        finally:
            if not handed:
                if opened:
                    hp.notify(h, "close", key=key)
                hp.release(h)

    async def _tree(self, sampling_params, info, uid, sess, step) -> List[AgentLoopOutput]:
        if sess % 2 == 1:
            return []                               # the tree's trunks run in the even sessions
        hp = _harness_pool(self.model_path)
        tree = dict(info["tree"])
        b = sess // 2
        meta = self._meta_sampling(sampling_params, step)
        rid = uuid4().hex
        base = os.path.join(self.log_dir, f"step{step:05d}") if self.log_dir else None
        tlog = os.path.join(base, f"{uid}__s{sess}t.jsonl") if base else None
        tinfo = dict(info, tree_role="trunk", window=max(1, min(int(tree["L1"]), int(info.get("remaining", 40)))))
        touts, tres, ten = await self._segment(hp, sampling_params, tinfo, meta, f"{uid}_{sess}_t_{uuid4().hex[:8]}",
                                               rid, step, "trunk", tlog, None)
        if not touts or ten is None:
            return []
        left = int(ten["B"]) - int(ten["end_calls"])
        sess_rec = lambda en, lp: {                 # noqa: E731  the learner store's record (pkb1's fields + arch)
            "log": lp, "end_calls": en["end_calls"], "B": en["B"], "done": bool(en["done"]),
            "end_fit": en["end_fit"], "phase_end": en["phase_end"],
            "family": info["family"], "family_id": info["family_id"], "problem_id": info["problem_id"],
            "group_id": info.get("group_id"), "s_P": info["s_P"], "decisions_end": en["decisions_end"],
            "from_prefix": info["prefix_id"], "cls_end": en.get("cls_end"), "arch": en.get("arch")}

        def stamp(outs, seg, l, tv):
            for q, o in enumerate(outs):
                o.extra_fields["dopt"]["tree"] = {"b": b, "seg": seg, "l": l, "first": q == 0}
            if outs and tv is not None:
                outs[0].extra_fields["dopt"].update(_tv_fields(tv, f"{seg} {uid}_{sess}"))

        rows: List[AgentLoopOutput] = []
        if ten["done"] or left < 1 or tlog is None:
            # no leaf: the trunk is valued itself (reopened from its log, no decision, op end value "tree")
            sinfo = dict(info, tree_role="leaf", tree_root=tres["root"], log=tlog, upto=10 ** 6, window=1)

            async def solo_tv():
                tv = None
                h = await hp.acquire()
                k = f"{uid}_{sess}_s_{uuid4().hex[:8]}"
                s_open = False
                try:
                    r0 = await hp.call(h, "open", key=k, info=sinfo, meta=meta, k_calls=self.k,
                                       k_dec_max=self.k_dec_max, answer_cap=self.cap)
                    if not r0.get("mismatch"):
                        s_open = True
                        need = await hp.call(h, "tree_need", key=k)
                        if need.get("pending"):
                            await _await_files(set(need["pending"]))
                        en = await hp.call(h, "end", key=k, log_path=None, value="tree")
                        s_open = False
                        tv = en.get("tv")
                finally:
                    if s_open:                      # txr1c: close the solo session on an exception
                        hp.notify(h, "close", key=k)
                    hp.release(h)
                return tv or {"error": "no leaf and no value"}

            if tlog is None:
                stamp(touts, "solo", None, {"error": "no leaf and no value"})
            elif _defer_on(self.log_dir):           # txr1e
                stamp(touts, "solo", None, None)
                dpath = os.path.join(base, "defer", f"{uid}__s{sess}s.json")

                async def solo_post():
                    return {"d0": _tv_fields(await solo_tv(), f"solo {uid}_{sess}")}
                _defer_start(dpath, solo_post())
                for o in touts:
                    o.extra_fields["dopt"]["defer"] = dpath
            else:
                stamp(touts, "solo", None, await solo_tv())
            rows = touts
        else:
            linfo = dict(info, tree_role="leaf", tree_root=tres["root"], log=tlog, upto=10 ** 6,
                         window=max(1, min(int(tree["L2"]), left)))

            async def leaf(l):
                lp = os.path.join(base, f"{uid}__s{sess}l{l}.jsonl")
                defer = None
                if _defer_on(self.log_dir):         # txr1e
                    defer = (os.path.join(base, "defer", f"{uid}__s{sess}l{l}.json"),
                             lambda en, lp=lp, l=l: {"d0": _tv_fields(en.get("tv") or {"error": "no tv"},
                                                                     f"leaf {uid}_{sess}_{l}"),
                                                     "session": sess_rec(en, lp)})
                try:
                    return await self._segment(hp, sampling_params, linfo, meta, f"{uid}_{sess}_l{l}_{uuid4().hex[:8]}",
                                               uuid4().hex, step, f"leaf{l}", lp, "tree", defer=defer) + (lp,)
                except _Aborted:
                    raise
                except Exception:                   # noqa: BLE001  a failed leaf returns no rows
                    logger.exception("txr1 leaf %d of %s_%s failed", l, uid, sess)
                    return [], None, None, lp
            res_l = await asyncio.gather(*[leaf(l) for l in range(int(tree.get("B1", 2)))])
            stamp(touts, "trunk", None, None)
            rows = list(touts)
            for l, (louts, _r, len_, lp) in enumerate(res_l):
                if not louts or len_ is None:
                    continue
                if len_.get("defer"):               # txr1e: values and the session record come from the file
                    stamp(louts, "leaf", l, None)
                    for o in louts:
                        o.extra_fields["dopt"]["defer"] = len_["defer"]
                    louts[-1].extra_fields["dopt_session"] = {"defer": len_["defer"]}
                else:
                    stamp(louts, "leaf", l, len_.get("tv") or {"error": "no tv"})
                    louts[-1].extra_fields["dopt_session"] = sess_rec(len_, lp)
                rows.extend(louts)
        for q, o in enumerate(rows):
            o.extra_fields["dopt"]["j"] = q
        last = rows[-1]
        last.reward_score = 0.0
        last.extra_fields["reward_extra_info"] = {"R": 0.0, "G": 0.0, "n_dec": float(len(rows)), "feasible_end": 0.0}
        return rows


_DEFER_TASKS: set = set()


GPK_N_ON = 6        # gpk1: sessions 0-5 of a bridge start are unguided, 6-7 guided (gate amendment 1)


def _gpk_slot(info: dict, sess: int) -> Optional[dict]:
    """gpk1: the guided trace of session `sess` of a bridge start, None for an unguided session. With one admitted trace
    both guided sessions carry it (their returns are averaged in the trainer and it is one training row)."""
    g = (info.get("gpk") or {}).get("guided") or []
    if not g or int(sess) < GPK_N_ON:
        return None
    t = (int(sess) - GPK_N_ON) % len(g)
    return {"trace": t, "n_traces": len(g), "z": g[t]["z"], "answer": g[t]["answer"], "gid": g[t].get("gid")}


def _defer_on(log_dir) -> bool:
    """txr1e: a session's operator waits and its harness end finish after its rows are handed back."""
    return bool(log_dir) and os.environ.get("DOPT_TXR1_DEFER", "0") == "1"


def _defer_start(path: str, coro) -> None:
    """Run coro in the background; its dict (or {"error": ...}) goes to path (temp name + rename). The trainer waits
    for the file after its reference pass (dopt_rl/trainer.py _patch_deferred)."""
    async def run():
        try:
            res = await coro
        except Exception as e:                              # noqa: BLE001
            logger.exception("txr1e: deferred finish %s failed", path)
            res = {"error": repr(e)[-1000:]}
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + f".tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(res, fh, default=_jd)
        os.replace(tmp, path)
    t = asyncio.get_running_loop().create_task(run())
    _DEFER_TASKS.add(t)
    t.add_done_callback(_DEFER_TASKS.discard)


def _tv_fields(tv: dict, what: str) -> dict:
    """The first row's trained return of a tree segment from its operator value tv (txr1's stamp)."""
    pv = "error" not in tv and tv.get("Gp") is not None
    if not pv:
        logger.warning("txr1: %s unvalued: %s", what, str(tv.get("error"))[-300:])
    return {"Gp": float(tv["Gp"]) if pv else 0.0, "D": float(tv.get("D") or 0.0) if pv else 0.0, "pv": pv,
            "tv": {k: tv.get(k) for k in ("B0", "B_end", "F0", "F_end", "wbar", "gain", "c_feas", "q_end",
                                          "wbar_feas", "calls", "feasible_end")}}


async def _await_files(paths) -> None:
    """imp1d: until every path exists (or its .fail marker), at most DOPT_LS_WAIT_S seconds."""
    left = set(paths)
    t_end = time.time() + float(os.environ.get("DOPT_LS_WAIT_S", "3600"))
    while left and time.time() < t_end:
        left = {p for p in left if not (os.path.exists(p) or os.path.exists(p + ".fail"))}
        if left:
            await asyncio.sleep(5.0)


class _Aborted(RuntimeError):
    """vLLM returned stop_reason 'aborted' (pause with abort); the session yields no rows."""
