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
fewer than k counted calls and k + 1 decisions, a repair-origin session not yet feasible) and the
prompt fits (the ContextOverflow rule of dopt/llm.py LLMActor.reply); otherwise {P: None, why}.

t4d1 (T4 discrete choices paid by finished class value, 12-14; PLAN_t4disc_20261214.md): step returns the node the
reply created, whether it belongs to the first reply's lineage (that node and the session's designs that descend from
it) and the episode's call count; end with value = true returns the session's finished-class valuation (dopt_rl/t4val.py:
R0, the lineage-restricted return of the first reply) and the end state's draw class. The per-call reward r of
call_reward is unchanged and is used by the repair cell only.

rs1 (RL stage 1 on the new problem sets, 12-13; the ONLY change against cap1's b716c2fb): a pool entry may carry
s_P null. dopt_rl.reward.objective_scale has no value for a problem whose design #0 has no objective and whose family
has no unit (T1pub: every design #0 is infeasible, so family_units is empty; Alfio_RAFFC's design #0 has no objective).
A repair-origin session never reads the scale (call_reward: violation terms before feasibility, 0 after, and the session
ends at its first feasible design), so it opens with scale None; an improve-origin session without a scale is refused
at open (the session returns no rows and the sampler retires the prefix).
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
from dopt_rl import t4val                   # t4d1: class key, per-class finished value, lineage-restricted return

TOK = None                      # the measurement tokenizer (dopt.llm.load_tokenizer), set in main()
CLOSE_IDS: List[int] = []
N_CLOSE = 0
SESS: Dict[str, "_Session"] = {}


@functools.lru_cache(maxsize=128)
def _prefix_records(path: str) -> tuple:
    """Compact prefix log (header, supplied, decisions without context messages), cached per process.
    Episode.from_log only reads it (dopt/episode.py Episode.from_log)."""
    return tuple(read_log(path)[0])


class _Session:
    def __init__(self, ep, meta: dict, info: dict, k: int, k_dec_max: int, cap: int):
        self.ep = ep
        self.meta = meta
        self.k = int(k)
        self.k_dec_max = int(k_dec_max)
        self.cap = int(cap)
        self.start = ep.calls
        self.direction = ep.direction
        self.phase0 = str(info["phase"])
        sp = info.get("s_P")
        if sp is None and self.phase0 != "repair":             # rs1: the improve reward divides by s_P
            raise RuntimeError(f"prefix {info.get('prefix_id')}: improve-origin session without s_P")
        self.scale = float("nan") if sp is None else float(sp)  # rs1: never read in a repair-origin session
        self.n_dec = 0
        self.n0 = len(ep.nodes)     # t4d1: the start tree is ep.nodes[:n0]
        self.root: Optional[int] = None    # t4d1: node created by the session's first reply (plan A1 / A6)
        self.lineage: set = set()   # t4d1: that node and the session's designs that descend from it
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
    return {"P": P, "k_used": k_used, "prompt_len": len(P)}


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
    S = _Session(ep, meta, info, req["k_calls"], req["k_dec_max"], req["answer_cap"])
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
    r, u = call_reward(before, after, o["kind"], S.direction, S.scale, S.phase0)
    # t4d1 (plan A1 / A6): the node this reply created, if any, and whether it belongs to the first reply's lineage
    nid = o.get("node") if o["kind"] in ("solve", "divergence", "archive") else None
    if nid is not None:
        if S.n_dec == 0:
            S.root = int(nid)
            S.lineage.add(int(nid))
        elif ep.nodes[nid].parent in S.lineage:
            S.lineage.add(int(nid))
    S.n_dec += 1
    if S.phase0 == "repair" and after.feasible:
        S.feasible_end = True
    return {"kind": o["kind"], "call": o.get("call"), "parent": o.get("parent"), "action": o.get("action_text"),
            "r": r, "u": u, "c_before": int(c_before), "node": nid, "lin": bool(nid is not None and nid in S.lineage),
            "c_abs": int(ep.calls), "next": _next(S)}


def op_end(req: dict) -> dict:
    S = SESS.pop(req["key"])
    ep = S.ep
    end_fit = None                          # end state as a learner prefix: only if a further k calls fit
    if not ep.done and ep.B - ep.calls >= S.k:
        _msgs, k_used, P = _fit(ep, S.cap)
        if _fits(ep, P, S.cap):
            end_fit = {"k_used": k_used, "prompt_len": len(P)}
    lp = req.get("log_path")
    if lp:
        os.makedirs(os.path.dirname(lp), exist_ok=True)
        ep.write(lp)
    out = {"end_calls": int(ep.calls), "B": int(ep.B), "done": bool(ep.done), "end_fit": end_fit,
           "phase_end": "improve" if ep.incumbent() is not None else "repair",
           "decisions_end": len(ep.records), "feasible_end": bool(held_state(ep).feasible)}
    if req.get("value"):
        # t4d1: the finished-class valuation of a session that opened with a feasible incumbent (dopt_rl/t4val.py; the
        # finishes run here, on this worker's core), and the end state's draw class for the learner store. A failure
        # leaves the session unvalued ({"error"}): the trainer then takes its whole group out of the return term.
        if S.phase0 != "repair":
            try:
                out["t4d1"] = t4val.session_value(ep, S.n0, S.root)
            except Exception:               # noqa: BLE001
                out["t4d1"] = {"error": traceback.format_exc()[-1500:]}
        try:
            out["cls_end"] = t4val.end_class(ep)
        except Exception:                   # noqa: BLE001  no class: the end state is not offered to the learner store
            out["cls_end"] = None
    return out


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
