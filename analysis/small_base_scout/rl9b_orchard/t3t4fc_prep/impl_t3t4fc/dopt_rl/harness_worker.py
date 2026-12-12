"""B1 harness worker: the harness side of one agent-loop session, run under the solver bundle's python.

Scope: method and data only.

Why a separate process (design_v2 sections 0 "Render" and 3):
  Measurement renders the prompt client-side and solves under the bundle python
  (slurm/dopt_v4_measure_cs1_stage.sh: HPY=$DOPT_PY, then dopt.cli llm; dopt/llm.py renders with
  render_ids and sends the ids to /v1/completions). That python pins transformers 5.25.1,
  tokenizers 0.23.3 and jinja2 3.1.6, and numpy / scipy / libopenblas / scikit-fem build for build to
  the dopt env (slurm/dopt_bundle_build.sh:50-55). envs/verl holds transformers 5.12.1 (veRL needs
  < 5.13) and its own numeric wheels, so the same harness code run there renders with another
  library stack and solves T3 / T4 (scipy cho_solve; spsolve + scikit-fem, in-process) with other
  numerics. This process runs the harness on measurement's stack: prefix restore, fit + render,
  step_reply (the solve), the per-call reward, the end-state fit and the lean log. The veRL agent
  loop (dopt_rl/agent_loop.py) keeps only generation.

Launch (dopt_rl.agent_loop starts DOPT_AGENT_THREADS of these per agent-loop worker):
  $DOPT_PYTHON -m dopt_rl.harness_worker --tokenizer <model snapshot>
  with PYTHONPATH=<harness>:<impl> and the thread variables of the bundle's env.sh
  (OMP / MKL / OPENBLAS_NUM_THREADS=1, PYTHONHASHSEED=0). Imports only `dopt` and `dopt_rl.reward`.

Protocol: JSON lines on stdin / stdout, one request at a time. The process is single-threaded, so
no tokenizer is shared between threads and in-process solves run without another session's GIL.
fd 1 is moved to stderr at start, so nothing a family or a solver prints can reach the protocol.
  request  {"id", "op", ...}        response {"id", "ok": true, "res"} | {"id", "ok": false, "error"}
  hello                             -> {close_ids, max_len, python, transformers, pid}
  open  {key, info, meta, k_calls, k_dec_max, answer_cap}
        restore the prefix (Episode.from_log, resolve=False, branch=True: no solver call)
                                    -> {mismatch} | {think_budget, phase0, next}
  step  {key, reply}                held state before, ep.step_reply (the solve), held state after,
                                    call_reward -> {kind, call, parent, action, r, u, c_before, next}
  end   {key, log_path}             end-state fit (learner prefix rule), ep.write -> session record
  close {key}                       drop the session
`next` = the next decision's prompt {P, k_used, prompt_len} while the session continues (not done,
fewer than k counted calls and k_dec_max decisions, a repair-origin session not yet feasible) and the
prompt fits (the ContextOverflow rule of dopt/llm.py LLMActor.reply); otherwise {P: None, why}.

cap2 (coordinator 12-08 21:35): open takes `call_weight` (agent_loop.py: true for the cells in call_weight_cells,
T2|improve). In such a session every per-call reward is multiplied by w(c) = .3 + .7 (41 - c) / 40, c = ep.calls after
the call (the absolute post-call index of the episode, not prefix-relative); free revisits and refused decisions earn 0
before and after. step returns r (weighted), r_raw (call_reward's value) and c_abs. Everything else is cap1's: k and
k_dec_max come from the agent loop per cell, and a repair-origin session still ends at its first feasible design.

cap3 (coordinator 12-09 08:20): the session keeps its cell (<family_id>|<phase> of the pool entry) and passes it to
call_reward, which selects the improve utility per cell (reward.py UTILITY: T4|improve in log units with a one-cent offset).
A T3|anchor start (pool.py anchor bank) is a fresh episode with one supplied node (the reset design and its genuine reading
at call zero, native s_P, no history); phase0 "anchor" is handled as a feasible-incumbent improve start (call_reward pays
the linear incumbent gain / s_P; only phase0 "repair" stops at the first feasible design).

cap4 (coordinator 12-09, PLAN_cap4_20261209.md): in an improve-origin session `next` also carries `vf`, the pre-reply
value-model inputs of that decision (dopt_rl/value.py raw_features on the episode's supplied nodes and decision records,
plus k_left / d_left of the session window), or None without a feasible incumbent. They go to the trainer through the
row's extra_fields (agent_loop.py) and are read only there (the j = 1 baseline); the prompt P is unchanged.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import traceback
from typing import Dict, List, Optional

from dopt.context import CLOSE_TEXT, MAX_MODEL_LEN, context_record, fit_messages, render_ids
from dopt.episode import Episode
from dopt.families import make_env
from dopt.fmt import require_format_v2
from dopt.llm import load_tokenizer
from dopt.replay import read_log

from dopt_rl.reward import call_reward, held_state
from dopt_rl.value import raw_features      # cap4: pre-reply value-model inputs (training-only)

TOK = None                      # the measurement tokenizer (dopt.llm.load_tokenizer), set in main()
CLOSE_IDS: List[int] = []
N_CLOSE = 0
SESS: Dict[str, "_Session"] = {}


@functools.lru_cache(maxsize=128)
def _prefix_records(path: str) -> tuple:
    """Compact prefix log (header, supplied, decisions without context messages), cached per process.
    Episode.from_log only reads it (dopt/episode.py Episode.from_log)."""
    return tuple(read_log(path)[0])


def call_weight(c_abs: int) -> float:
    """cap2: weight of a per-call reward earned by the episode's c_abs-th counted call (1.0 at call 1, .3175 at 40)."""
    return 0.3 + 0.7 * (41 - int(c_abs)) / 40.0


class _Session:
    def __init__(self, ep, meta: dict, info: dict, k: int, k_dec_max: int, cap: int, weighted: bool = False):
        self.weighted = bool(weighted)
        self.ep = ep
        self.meta = meta
        self.k = int(k)
        self.k_dec_max = int(k_dec_max)
        self.cap = int(cap)
        self.start = ep.calls
        self.direction = ep.direction
        self.scale = float(info["s_P"])
        self.phase0 = str(info["phase"])
        self.cell = f"{info['family_id']}|{info['phase']}"   # cap3: the improve utility is chosen per cell (reward.py)
        self.n_dec = 0
        self.feasible_end = False   # a repair-origin continuation ends at its first feasible design
        self.msgs: Optional[List[dict]] = None
        self.k_used: Optional[int] = None
        self.plen: Optional[int] = None


def _fit(ep, cap: int):
    """fit_messages with the harness render as the counter (format v2 #4: k fitted against think
    budget + answer cap + close ids); the render that fit is reused as P (dopt/llm.py run_llm_episode)."""
    last: dict = {}

    def count(m):
        ids = render_ids(TOK, m)
        last["m"], last["ids"] = m, ids
        return len(ids)

    msgs, k_used, _n = fit_messages(ep, count, MAX_MODEL_LEN, ep.think_budget, cap + N_CLOSE)
    P = last["ids"] if last.get("m") is msgs else render_ids(TOK, msgs)
    return msgs, k_used, P


def _fits(ep, P: List[int], cap: int) -> bool:
    """ContextOverflow rule of dopt/llm.py LLMActor.reply."""
    return len(P) + ep.think_budget + N_CLOSE + cap <= MAX_MODEL_LEN


def _next(S: _Session) -> dict:
    ep = S.ep
    S.msgs = None
    if ep.done:
        return {"P": None, "why": "done"}
    if ep.calls - S.start >= S.k:
        return {"P": None, "why": "calls"}
    if S.n_dec >= S.k_dec_max:
        return {"P": None, "why": "decisions"}
    if S.feasible_end:
        return {"P": None, "why": "feasible"}
    msgs, k_used, P = _fit(ep, S.cap)
    if not _fits(ep, P, S.cap):
        return {"P": None, "why": "overflow", "prompt_len": len(P)}   # measurement: ep.fail; here no row
    S.msgs, S.k_used, S.plen = msgs, k_used, len(P)
    out = {"P": P, "k_used": k_used, "prompt_len": len(P)}
    if S.phase0 == "improve":
        # cap4: pre-reply value-model inputs of this decision (dopt_rl/value.py); training-only, never in the prompt
        try:
            vf = raw_features(ep.problem, [n.to_json() for n in ep.nodes if n.source == "supplied"], ep.records,
                              S.scale, S.cell)
        except Exception:                   # noqa: BLE001  a missing input only drops this row's baseline
            vf = None
        if vf is not None:
            vf["k_left"] = float(S.k - (ep.calls - S.start))
            vf["d_left"] = float(S.k_dec_max - S.n_dec)
        out["vf"] = vf
    return out


# ── ops ────────────────────────────────────────────────────────────────────────

def op_hello(req: dict) -> dict:
    import transformers
    return {"close_ids": list(CLOSE_IDS), "max_len": MAX_MODEL_LEN, "python": sys.executable,
            "transformers": transformers.__version__, "pid": os.getpid()}


def op_open(req: dict) -> dict:
    info, meta = req["info"], req["meta"]
    recs = [dict(r) for r in _prefix_records(info["log"])]
    ep, mism = Episode.from_log(recs, make_env(info["family"]), upto=int(info["upto"]), resolve=False,
                                branch=True, actor=meta, method="b1")
    if mism:
        return {"mismatch": mism[:2]}
    if req.get("t4_handoff_text") and str(ep.problem.get("family", ""))[:2] == "T4":
        # cap5fv (coordinator 12-11 phase 2 item 7): the T4 hand-off sentence in the CALLS block (harness_cap5fv context.py);
        # a new dict, so the cached prefix header is not changed; the session log's header records it
        ep.context_cfg = dict(ep.context_cfg or {}, t4_handoff_text=True)
        ep.header["context_cfg"] = ep.context_cfg
    S = _Session(ep, meta, info, req["k_calls"], req["k_dec_max"], req["answer_cap"], req.get("call_weight", False))
    SESS[req["key"]] = S
    try:
        nxt = _next(S)
    except Exception:
        SESS.pop(req["key"], None)
        raise
    return {"think_budget": int(ep.think_budget), "phase0": S.phase0, "next": nxt}


def op_step(req: dict) -> dict:
    S = SESS[req["key"]]
    if S.msgs is None:
        raise RuntimeError("step without a fitted prompt")
    ep = S.ep
    c_before = ep.calls - S.start
    before = held_state(ep)
    ctx = context_record(S.msgs, S.k_used, S.plen)
    ctx.pop("messages", None)               # lean log: replay rebuilds the prompt and compares the hash
    rec = ep.step_reply(req["reply"], context=ctx, actor=S.meta)
    after = held_state(ep)
    o = rec["outcome"]
    r, u = call_reward(before, after, o["kind"], S.direction, S.scale, S.phase0, cell=S.cell)
    r_raw, c_abs = r, int(ep.calls)
    if S.weighted and r != 0.0:
        r = r * call_weight(c_abs)                      # cap2: absolute post-call index (ep.calls after the call)
    S.n_dec += 1
    if S.phase0 == "repair" and after.feasible:
        S.feasible_end = True
    return {"kind": o["kind"], "call": o.get("call"), "parent": o.get("parent"), "action": o.get("action_text"),
            "r": r, "r_raw": r_raw, "c_abs": c_abs, "u": u, "c_before": int(c_before), "next": _next(S)}


def op_end(req: dict) -> dict:
    S = SESS.pop(req["key"])
    ep = S.ep
    end_fit = None                          # end state as a learner prefix: only if at least 2 calls remain (cap4v 6-call
    if not ep.done and ep.B - ep.calls >= 2:   # amendment 12-10; = pool.py _admit with dopt_k_calls 2; was S.k)
        _msgs, k_used, P = _fit(ep, S.cap)
        if _fits(ep, P, S.cap):
            end_fit = {"k_used": k_used, "prompt_len": len(P)}
    lp = req.get("log_path")
    if lp:
        os.makedirs(os.path.dirname(lp), exist_ok=True)
        ep.write(lp)
    return {"end_calls": int(ep.calls), "B": int(ep.B), "done": bool(ep.done), "end_fit": end_fit,
            "phase_end": "improve" if ep.incumbent() is not None else "repair",
            "decisions_end": len(ep.records), "feasible_end": bool(held_state(ep).feasible)}


def op_close(req: dict) -> dict:
    SESS.pop(req["key"], None)
    return {}


OPS = {"hello": op_hello, "open": op_open, "step": op_step, "end": op_end, "close": op_close}


def _jd(o):
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def main():
    ap = argparse.ArgumentParser(description="B1 harness worker (JSON lines on stdin / stdout).")
    ap.add_argument("--tokenizer", required=True, help="model snapshot (the measurement --tokenizer)")
    a = ap.parse_args()
    out = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")
    os.dup2(2, 1)                           # solver / family output can never reach the protocol stream
    sys.stdout = sys.stderr
    require_format_v2()
    global TOK, CLOSE_IDS, N_CLOSE
    TOK = load_tokenizer(a.tokenizer)
    CLOSE_IDS = [int(x) for x in TOK.encode(CLOSE_TEXT, add_special_tokens=False)]
    N_CLOSE = len(CLOSE_IDS)
    for raw in sys.stdin.buffer:
        if not raw.strip():
            continue
        rid = None
        try:
            req = json.loads(raw.decode("utf-8"))
            rid = req.get("id")
            msg = {"id": rid, "ok": True, "res": OPS[req["op"]](req)}
        except Exception:                   # noqa: BLE001  reported to the session, which returns no rows
            msg = {"id": rid, "ok": False, "error": traceback.format_exc()[-4000:]}
        out.write(json.dumps(msg, ensure_ascii=True, default=_jd) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
