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

rs1 (RL stage 1 on the new problem sets, 12-13; the ONLY change against cap1's b716c2fb): a pool entry may carry
s_P null. dopt_rl.reward.objective_scale has no value for a problem whose design #0 has no objective and whose family
has no unit (T1pub: every design #0 is infeasible, so family_units is empty; Alfio_RAFFC's design #0 has no objective).
A repair-origin session never reads the scale (call_reward: violation terms before feasibility, 0 after, and the session
ends at its first feasible design), so it opens with scale None; an improve-origin session without a scale is refused
at open (the session returns no rows and the sampler retires the prefix).

imp1 (path stage 5, 12-16; the ONLY change against rs1k's 0d8cfc7d): the window length and the reward function of a
session come from the drawn start (`info`), where pool.py DoptPrefixDataset stamps the cell's config values
(configs/b1_9b.yaml data.dopt_cell_window / data.dopt_cell_reward; cell = family | phase of the start):
  info["window"]     counted calls of this continuation, capped here by the calls left in the restored state
                     (ep.B - ep.calls); the session holds at most window + 1 decisions (rs1k's k + 1 rule). Absent:
                     the request's k_calls / k_dec_max, as rs1k.
  info["reward_fn"]  name in dopt_rl.reward.REWARD_FNS, called once per decision with a dopt_rl.reward.Step (held state
                     before / after / at the window's start, calls of the window before / after, window, last).
                     Absent: "rs1k" = call_reward, as rs1k.
An improve-origin session of a family in dopt_rl.reward.LOG_IMPROVE (T1pub, T2pub) runs with s_P = 1 whatever the entry
carries (dopt_rl.reward.improve_scale, the same function the pool build, the pool assembly and the learner admission
use); a session is refused for a null scale only when its reward function reads the scale. The end state is offered as
a learner prefix when the request's k_calls (data.dopt_k_calls, the sampler's own admission minimum) are left, as rs1k.
imp1 reward lsv1 (coordinator 12-16 01:40): op_step also hands the reward function the raw-feasible incumbent node before
and after the decision (Episode.incumbent) and the episode's ABSOLUTE counted calls before and after it (ep.calls). The
local search behind lsv1 runs here, in this process, on the episode's own environment (dopt_rl/lsearch.py value: uncounted
solver calls, cached on disk under DOPT_LS_CACHE); its designs never enter the episode, a prompt or the log.

imp1d (12-16, coordinator 16:40; the ONLY change against impl_imp1c's harness_worker.py): with DOPT_LS_ASYNC=1 an lsv1
decision whose value needs a search that no cache holds does not wait for it here. op_step starts each such search in its
own process (dopt_rl.lsearch.spawn; node-wide slot cap) and returns r = 0 with "pending" (the cache paths) and "j" (the
decision's row index); the Step is kept in the session. op_rewards {key, idx} later evaluates the kept Steps with the same
reward function, which then reads the cache (a search that is still missing is run here, as before). Every other decision,
an invalid one included, is scored in op_step as before.
pkb1 (stage 6, 12-17; STAGE6_GEMINI.md 2.2, the ONLY change against impl_imp1d's harness_worker.py): every session keeps
its start tree size n0, its start incumbent, the node its first reply created (root) and that node's lineage, as
impl_t4d1; step returns node / lin / c_abs. A T1pub improve-origin session starts, at open and after every step, the
L_20 searches its basin values need that no cache holds (dopt_rl/pkval.py t1_requests; impl_imp1d's spawn and slot cap)
and returns their cache paths as "pk_pending"; the agent loop awaits them before end. op_end with value=True returns
"pk" = pkval.session_value (G+, D; T4 / T3 finishes run here) for an improve-origin session, and "cls_end" =
pkval.end_class for the learner store. The per-call reward of every decision is unchanged (the cell's reward function).
txr1 (stage 7, 12-17; STAGE7_GEMINI.md 2.3 with PATH.md "Stage 7 (txr1), settled 12-17 23:00"; the ONLY change against
impl_pkb1's harness_worker.py): a T1pub tree segment (info["tree_role"] trunk | leaf) never stops at a repair start's first
feasible design and starts no L_20 search; open also returns the state's absolute calls, start tree size and start
incumbent (the tree root of a trunk). A leaf opens from the trunk's own log (the agent loop writes it with op end) with
info["tree_root"] = the trunk's root. op tree_need {key} starts, in their own processes (dopt_rl/t1tree.py spawn, the
lsearch slot cap), the stage-7 operator runs the leaf's return needs that no cache holds and returns their cache paths;
op end with value "tree" returns "tv" = t1tree.leaf_return (G+, D, parts), "cls_end" and "arch" (t1tree.arch_record).
txr1b (12-17, update 1's generation phase): a tree segment starts the operator runs its leaves will read as soon as their
design is known, without waiting: the start incumbent d0 at the trunk's open (improve), and after every step the held
raw-feasible incumbent when it is better than d0 (improve) or exists (repair) (_prefetch_tree). The returns are
unchanged; a run started for an incumbent a leaf later passes is not read.
txr1c (12-18): _prefetch_tree runs at a segment's open only (a trunk: d0; a leaf: the trunk's end incumbent, shared by
both leaves), not after every step: update 2 under txr1b requested 209 operator runs against update 1's 135, and the
node's CPUs (solves 31 s against 22 s) were spent on incumbents no leaf ended on.
fcr1 (path stage 9, 12-20; STAGE9_GEMINI.md 3.2 item 2, 3.3 B / C; the ONLY change against impl_exr1b's harness_worker.py):
  - info["value_fn"] == "fcr1" (pool.py stamps data.dopt_cell_value; T3|improve): op_open refuses a start whose start
    incumbent's class C_0 has no converged fin_t3f finish (pkval.t3_op: {"mismatch"}, the session returns no rows and the
    sampler retires the start); op_end with value=True returns "pk" = pkval.fcr1_t3_value (leak-free class-basin G+ / D)
    and "arch" = the end state's T3 structural archive record (feas: -m_op of the end incumbent's class, post: the current
    design's class), as exr1's t1tree.arch_record for T3 with the converged class mass in place of min(raw, op);
  - T1pub repair window under reward fcr1x: every decision whose state stays raw-infeasible with at least
    FCR1_ARCH_CALLS (6) calls left records its violated-spec set (names of the held design's constraints with negative
    margin) and its violation V of the held (least-violation) design (reward.design_violation); op_end returns them as "arch" records keyed
    "vs|<problem>|<sorted names>" with value -V at that decision's prefix (upto, calls), for pool.py's violated-spec-set
    archive (lowest V per key).
gpk1d (coordinator 12-23, after gpk1c2 update 1; DOPT_GPK_SGO_DEFER=1): op end of an sgo1 window no longer waits for the
operator runs its value reads: it starts the missing ones (dopt_rl/sgo_defer.py start: T1pub O(d_0) and O(d_end) only with
a raw gain, else R = D = 0 with no run; T4 the class finishes) and returns "sgo_pending" (their cache paths) with the session
held; op sgo_value {key} returns window_value once the agent loop has seen the files. Same value, same caches.
sgo1 (path stage 13, 12-22; STAGE13_GEMINI_v2.md 3.2-3.3 with the coordinator gate; the ONLY change against impl_mfr1's
harness_worker.py): info["value_fn"] == "sgo1" (pool_sgo.py):
  - op_open also returns "x_T": the first decision's messages rendered with the teacher's tokenizer (render_ids, the render
    of beam_collect.py's 27B actor; tokenizer DOPT_SGO_TEACHER_TOK, loaded at the first sgo1 open);
  - op_end with value=True returns "sgo" = dopt_rl.sgo_value.window_value(ep, n0, inc0, sv) (R, D of the window with the
    oracle that valued the stored 27B trees; sv = the start value carried in info["sgo"]) instead of "pk".
mfr1 (path stage 11, 12-21; STAGE11_GEMINI.md 3.3 A with the coordinator gate of 12-21; the ONLY change against impl_cbr1's
harness_worker.py): info["value_fn"] == "mfr1" (T3|improve) is cbr1 without the stop on a lighter raw-feasible design of a
new class: a window whose first reply leaves C_0 runs the full H = 4 decisions (the L = 1 stop on no node / C_0 stays);
op_end adds pk["c_last_G"] (the call of the last credited class's first raw-feasible design) and pk["c_drop"] (the final
incumbent's call when D < 0), which adv.mfr1_traj maps to the trained turns j <= j_end.
cbr1 (path stage 10, 12-21; STAGE10_GEMINI.md 3.2 item 2, 3.3 A-C with the coordinator gate of 12-21; the ONLY change
against impl_fcr1d's harness_worker.py): info["value_fn"] == "cbr1" (T3|improve):
  - op_open refuses a start whose start incumbent d_0 has no valid continuous fin_t3f finish (pkval.t3_cont);
  - window: H = the cell's window (4) counted calls and at most H decisions; it ends after the first decision when that
    reply made no node or the node's class equals C_0 = C(d_0), and after the first decision whose new node is in the
    lineage, raw-feasible, of a class != C_0 and lighter (raw) than d_0;
  - op_end with value=True returns "pk" = pkval.cbr1_t3_value (equal continuous footing) and "arch" = the window's
    7-regime archive records: every decision state with >= CBR1_ARCH_CALLS (4) calls left whose current design has a
    signature pkval.t3_sig != (0, 0, 0) against design #0 is a candidate; per signature the raw-feasible state with the
    lowest m_cont ("feas|<pid>|<sig>", value -m_cont) and the raw-infeasible post-structural-move state (class differs
    from its parent's, no failure) with the lowest violation V ("post|<pid>|<sig>", value -V), each with its own prefix
    (upto, calls), for pool.py's archive.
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
from dopt.families import family_of, make_env
from dopt.fmt import require_format_v2
from dopt.llm import load_tokenizer
from dopt.replay import read_log

from dopt_rl.reward import INVALID, Step, design_violation, get_reward, held_state, improve_scale, reward_needs_scale
from dopt_rl import pkval                   # pkb1: basin values, G+ / D, end class

TOK = None                      # the measurement tokenizer (dopt.llm.load_tokenizer), set in main()
TOK_T = None                    # sgo1: the teacher's tokenizer (DOPT_SGO_TEACHER_TOK), loaded at the first sgo1 open
CLOSE_IDS: List[int] = []
N_CLOSE = 0
SESS: Dict[str, "_Session"] = {}
ASYNC = os.environ.get("DOPT_LS_ASYNC") == "1"   # imp1d: lsv1 searches outside the step
DEFER = frozenset({"lsv1"})
SPAWNED: Dict[str, object] = {}                 # imp1d: cache path -> Popen of the spawned search (this process)
SGO_DEFER = os.environ.get("DOPT_GPK_SGO_DEFER") == "1"   # gpk1d: sgo1 values leave op end (dopt_rl/sgo_defer.py)
HELD: Dict[str, object] = {}                    # gpk1d: sessions whose value waits for its runs (op sgo_value)
FCR1_ARCH_CALLS = 6                             # fcr1: calls a violated-spec-set archive state must have left (H = 6)
CBR1_ARCH_CALLS = 4                             # cbr1: calls a T3 regime-archive state must have left (H = 4)


def _design0(ep) -> dict:
    """cbr1: design #0 of a T3 problem (the record's design0, else the tree's first node)."""
    d = ep.problem.get("design0") or ep.problem.get("initial_design")
    return d if isinstance(d, dict) else ep.nodes[0].design


@functools.lru_cache(maxsize=128)
def _prefix_records(path: str) -> tuple:
    """Compact prefix log (header, supplied, decisions without context messages), cached per process.
    Episode.from_log only reads it (dopt/episode.py Episode.from_log)."""
    return tuple(read_log(path)[0])


class _Session:
    def __init__(self, ep, meta: dict, info: dict, k: int, k_dec_max: int, cap: int):
        self.ep = ep
        self.meta = meta
        self.k_end = int(k)                                    # calls an end state needs to be a learner prefix (rs1k)
        if info.get("window") is not None:                     # imp1: the cell's window, capped by the calls left
            self.k = max(1, min(int(info["window"]), int(ep.B - ep.calls)))
            self.k_dec_max = self.k + 1                        # rs1k's rule: k counted calls, k + 1 decisions
        else:
            self.k = int(k)
            self.k_dec_max = int(k_dec_max)
        self.cap = int(cap)
        self.start = ep.calls
        self.direction = ep.direction
        self.phase0 = str(info["phase"])
        fam = info.get("family_id") or family_of(info["family"])
        self.reward_name = str(info.get("reward_fn") or "rs1k")    # imp1: the cell's reward function, by name
        self.reward = get_reward(self.reward_name)
        sp = improve_scale(fam, self.phase0, info.get("s_P"))  # imp1: 1 in the T1pub / T2pub improve cells
        if sp is None and self.phase0 != "repair" and reward_needs_scale(self.reward_name):
            raise RuntimeError(f"prefix {info.get('prefix_id')}: improve-origin session without s_P")   # rs1
        self.scale = float("nan") if sp is None else float(sp)  # rs1: never read in a repair-origin session
        self.state0 = held_state(ep)                           # held state at the window's start
        self.n_dec = 0
        self.feasible_end = False   # a repair-origin continuation ends at its first feasible design
        self.msgs: Optional[List[dict]] = None
        self.k_used: Optional[int] = None
        self.plen: Optional[int] = None
        self.deferred: Dict[int, Step] = {}                    # imp1d: row index -> Step scored by op_rewards
        self.fam = str(fam)                                     # pkb1
        self.n0 = len(ep.nodes)                                 # pkb1: the start tree is ep.nodes[:n0]
        inc = ep.incumbent()
        self.inc0 = None if inc is None else int(inc.id)        # pkb1: start incumbent (I_0)
        self.root: Optional[int] = None                         # pkb1: node created by the first reply
        self.lineage: set = set()                               # pkb1: root and the session's designs below it
        self.sp = None if sp is None else float(sp)
        self.tree = info.get("tree_role")                       # txr1: trunk | leaf | None
        root = info.get("tree_root") or {}
        self.root_c0 = int(root.get("c0", ep.calls))            # txr1: the tree root (a trunk: its own start)
        self.root_n0 = int(root.get("n0", self.n0))
        self.root_inc0 = root.get("inc0", self.inc0)
        self.value_fn = info.get("value_fn")                    # fcr1: "fcr1" on T3|improve (pool.py dopt_cell_value)
        self.vs_hist: List[dict] = []                           # fcr1: T1pub repair states for the violated-spec archive
        # cbr1: T3|improve early stop and regime archive (module docstring)
        self.cbr1 = self.value_fn in ("cbr1", "mfr1") and self.fam == "T3" and self.phase0 != "repair"
        self.mfr1 = self.cbr1 and self.value_fn == "mfr1"      # mfr1: no stop on a lighter new class (full H)
        self.cbr1_stop = False
        self.sgo = dict(info.get("sgo") or {}) if self.value_fn == "sgo1" else None   # sgo1: cell, half, R_T, D_T, sv
        self.t3_hist: List[dict] = []
        if self.cbr1:
            from dopt_rl import t3val
            self.k_dec_max = self.k                             # at most H decisions (L_i <= H)
            self.c0 = None if self.inc0 is None else t3val.class_key(ep.nodes[self.inc0].design)
            self.raw0 = None if self.inc0 is None else float(ep.nodes[self.inc0].result.objective)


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
    if S.cbr1_stop:
        return {"P": None, "why": "cbr1"}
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
    if S.value_fn == "fcr1" and S.phase0 != "repair" and S.fam == "T3":
        # fcr1: skip a start whose C_0 finish did not converge (STAGE9_GEMINI.md 3.3 B)
        if S.inc0 is None or not pkval.feasible(ep.nodes[S.inc0]) or pkval.t3_op(ep.problem, ep.nodes[S.inc0]) is None:
            return {"mismatch": ["fcr1: no converged fin_t3f finish of the start incumbent's class C_0"]}
    if S.cbr1:
        # cbr1: skip a start whose d_0 has no valid continuous finish (STAGE10_GEMINI.md 3.3 B)
        if S.inc0 is None or not pkval.feasible(ep.nodes[S.inc0]) or pkval.t3_cont(ep.problem, ep.nodes[S.inc0]) is None:
            return {"mismatch": ["cbr1: no valid continuous fin_t3f finish of the start incumbent d_0"]}
    SESS[req["key"]] = S
    try:
        nxt = _next(S)
    except Exception:
        SESS.pop(req["key"], None)
        raise
    res = {"think_budget": int(ep.think_budget), "phase0": S.phase0, "next": nxt,
           "window": S.k, "reward_fn": S.reward_name,
           "root": {"c0": S.root_c0, "n0": S.root_n0, "inc0": S.root_inc0}}   # txr1
    if S.sgo is not None and nxt.get("P") is not None and os.environ.get("DOPT_SGO_TEACHER_TOK"):   # sgo1 (gpk1: no teacher, no x_T)
        global TOK_T
        if TOK_T is None:
            TOK_T = load_tokenizer(os.environ["DOPT_SGO_TEACHER_TOK"])
        res["x_T"] = [int(x) for x in render_ids(TOK_T, _teacher_msgs(S.msgs))]
    pend = _spawn_t1(S)
    if pend:
        res["pk_pending"] = pend
    _prefetch_tree(S)                       # txr1b
    return res


def _prefetch_tree(S: _Session) -> None:
    """txr1b: start (no wait) the operator runs of d0 and of the current raw-feasible incumbent of a tree segment."""
    if not S.tree:
        return
    from dopt_rl import t1tree
    try:
        ep = S.ep
        want = []
        inc = ep.incumbent()
        if S.phase0 != "repair":
            if S.root_inc0 is None:
                return
            d0 = ep.nodes[int(S.root_inc0)]
            want.append(d0)
            if inc is not None and int(inc.id) != int(S.root_inc0) and pkval.feasible(inc) and t1tree._better(
                    float(inc.result.objective), float(d0.result.objective), t1tree._maxdir(ep)):
                want.append(inc)
        elif inc is not None and pkval.feasible(inc):
            want.append(inc)
        for n in want:
            rq = t1tree.request(ep, n)
            if rq is None:
                continue
            p = SPAWNED.get(rq["out"])
            if p is None or p.poll() is not None:
                SPAWNED[rq["out"]] = t1tree.spawn(rq, os.environ.get("DOPT_LS_SPAWN_LOG"))
    except Exception:                       # noqa: BLE001  op tree_need / op end start what is still missing
        traceback.print_exc()


def _spawn_t1(S: _Session) -> List[str]:
    """pkb1: start the L_20 searches a T1pub improve-origin session's basin values need (none cached); their paths."""
    if not (ASYNC and S.fam == "T1pub" and S.phase0 != "repair") or S.tree:   # txr1: a tree segment runs no L_20
        return []
    if S.sgo is not None:                   # sgo1b: the sgo1 value (sgo_value.window_value) reads no L_20 search
        return []
    from dopt_rl import lsearch
    out: List[str] = []
    try:
        for rq in pkval.t1_requests(S.ep, S.n0, None if S.inc0 is None else S.ep.nodes[S.inc0]):
            p = SPAWNED.get(rq["out"])
            if p is None or p.poll() is not None:
                SPAWNED[rq["out"]] = lsearch.spawn(rq, os.environ.get("DOPT_LS_SPAWN_LOG"))
            out.append(rq["out"])
    except Exception:                       # noqa: BLE001  a search not started here runs in op_end (lsearch.value)
        traceback.print_exc()
    return out


def op_step(req: dict) -> dict:
    S = SESS[req["key"]]
    if S.msgs is None:
        raise RuntimeError("step without a fitted prompt")
    ep = S.ep
    c_before = ep.calls - S.start
    before = held_state(ep)
    node_b, calls_b = ep.incumbent(), int(ep.calls)    # imp1 lsv1: incumbent node and absolute calls before
    ctx = context_record(S.msgs, S.k_used, S.plen)
    ctx.pop("messages", None)               # lean log: replay rebuilds the prompt and compares the hash
    rec = ep.step_reply(req["reply"], context=ctx, actor=S.meta)
    after = held_state(ep)
    o = rec["outcome"]
    nid = o.get("node") if o["kind"] in ("solve", "divergence", "archive") else None   # pkb1 (impl_t4d1's rule)
    if nid is not None:
        if S.n_dec == 0:
            S.root = int(nid)
            S.lineage.add(int(nid))
        elif ep.nodes[nid].parent in S.lineage:
            S.lineage.add(int(nid))
    S.n_dec += 1
    if S.cbr1:
        try:
            _cbr1_step(S, nid)
        except Exception:                   # noqa: BLE001  an archive record or stop check must never stop the session
            traceback.print_exc()
    if S.phase0 == "repair" and after.feasible and not S.tree:   # txr1: a tree segment continues past feasibility
        S.feasible_end = True
    if (S.reward_name == "fcr1x" and S.fam == "T1pub" and S.phase0 == "repair" and not after.feasible
            and ep.B - ep.calls >= FCR1_ARCH_CALLS and not ep.done):
        try:                                # fcr1: this state's violated-spec set (the held design = least V, held_state)
            n_c = len(ep.problem.get("constraints") or [])
            cur = min(ep.nodes, key=lambda n: design_violation(n.result, n_c))
            cons = list(getattr(cur.result, "constraints", None) or [])
            names = sorted(str(c.name) for c in cons if float(c.margin) < 0.0)
            if names and not cur.result.failure:
                S.vs_hist.append({"upto": len(ep.records), "calls": int(ep.calls), "names": names,
                                  "V": float(design_violation(cur.result, n_c))})
        except Exception:                   # noqa: BLE001  an archive record must never stop the session
            traceback.print_exc()
    nxt = _next(S)                          # before the reward: a reward function may read whether the window ends
    node_a = ep.incumbent()
    x = Step(before=before, after=after, start=S.state0, kind=o["kind"], direction=S.direction,
             scale=S.scale, phase0=S.phase0, c_before=int(c_before), c_after=int(ep.calls - S.start),
             window=S.k, last=nxt.get("P") is None, outcome=o, ep=ep,
             node_before=node_b, node_after=node_a, calls_before=calls_b, calls_after=int(ep.calls))
    pending: List[str] = []
    if ASYNC and S.reward_name in DEFER and o["kind"] not in INVALID:
        from dopt_rl import lsearch
        try:
            for req in lsearch.requests_for(ep, node_b, node_a):
                p = SPAWNED.get(req["out"])
                if p is None or p.poll() is not None:
                    SPAWNED[req["out"]] = lsearch.spawn(req, os.environ.get("DOPT_LS_SPAWN_LOG"))
                pending.append(req["out"])
        except Exception:                   # noqa: BLE001  spawn failed: this decision is scored here, as impl_imp1c
            traceback.print_exc()
            pending = []
    j = S.n_dec - 1                         # the decision's row index in the session (agent_loop outs)
    if pending:
        S.deferred[j] = x
        r, u = 0.0, 0.0                     # lsv1 pays no validity term on a valid decision; r from op_rewards
    else:
        r, u = S.reward(x)
    res = {"kind": o["kind"], "call": o.get("call"), "parent": o.get("parent"), "action": o.get("action_text"),
           "r": float(r), "u": float(u), "c_before": int(c_before), "next": nxt,
           "node": nid, "lin": bool(nid is not None and nid in S.lineage), "c_abs": int(ep.calls)}
    if pending:
        res.update(pending=pending, j=j)
    pk = _spawn_t1(S)                       # pkb1: searches of this step's evaluated designs
    if pk:
        res["pk_pending"] = pk
    return res


def op_tree_need(req: dict) -> dict:
    """txr1: start the operator runs the leaf's return needs (none cached); their cache paths."""
    from dopt_rl import t1tree
    S = SESS[req["key"]]
    out: List[str] = []
    try:
        for rq in t1tree.needs(S.ep, S.phase0, S.root_n0, S.root_c0, S.root_inc0):
            p = SPAWNED.get(rq["out"])
            if p is None or p.poll() is not None:
                SPAWNED[rq["out"]] = t1tree.spawn(rq, os.environ.get("DOPT_LS_SPAWN_LOG"))
            out.append(rq["out"])
    except Exception:                       # noqa: BLE001  a run not started here runs in op_end (t1tree.value)
        traceback.print_exc()
    return {"pending": out}


def op_rewards(req: dict) -> dict:
    """imp1d: the kept Steps of the given row indices scored now (the searches are in the cache by then)."""
    S = SESS[req["key"]]
    r, u = [], []
    for j in req["idx"]:
        a, b = S.reward(S.deferred[int(j)])
        r.append(float(a))
        u.append(float(b))
    return {"r": r, "u": u}


def _teacher_msgs(msgs: List[dict]) -> List[dict]:
    """sgo1L Part A (STAGE13_LENGTH_GEMINI.md 3.1, gate 2): the messages of the 27B's render x_T = the student's messages
    with dopt_rl.sgo_len.TEACHER_SUFFIX appended to the system message as its own last paragraph. The student's messages
    (S.msgs, its prompt x_S) are not changed: a copy is returned."""
    from dopt_rl.sgo_len import TEACHER_SUFFIX
    out = [dict(m) for m in msgs]
    if not out or out[0].get("role") != "system" or not isinstance(out[0].get("content"), str):
        raise RuntimeError("sgo1L: the first message is not a system message with text content")
    out[0]["content"] = out[0]["content"].rstrip() + "\n\n" + TEACHER_SUFFIX
    return out


def _sgo_t1_prerun(ep, S: _Session) -> None:
    """sgo1b (coordinator 12-22 20:35): the T1pub basin value's operator runs, O(d_s) and O(d_end) exactly as
    beam_collect.oracle reads them, run in their own processes (t1tree.one: txr1d's parallel rounds over the free node
    slots, same accepted path, best design and calls as the sequential pass) instead of sequentially in this process;
    window_value then reads them from the op1p cache. A run that fails (.fail) or is not done in DOPT_LS_WAIT_S is run
    here by window_value as before. Same operator, same cache, same R."""
    if S.fam != "T1pub" or S.inc0 is None:
        return
    import time as _t
    from dopt_rl import t1tree
    from dopt_rl.sgo_value import BC        # beam_collect, read only: its _better_raw is the oracle's own test
    ds = ep.nodes[S.inc0]
    nodes = [ds]
    inc = ep.incumbent()
    if inc is not None and inc.id != ds.id and BC._better_raw(ep, float(inc.result.objective),
                                                              float(ds.result.objective)):
        nodes.append(inc)
    paths = []
    for nd in nodes:
        rq = t1tree.request(ep, nd)         # None: the cache holds O(nd)
        if rq is None:
            continue
        p = SPAWNED.get(rq["out"])
        if p is None or p.poll() is not None:
            SPAWNED[rq["out"]] = t1tree.spawn(rq, os.environ.get("DOPT_LS_SPAWN_LOG"))
        paths.append(rq["out"])
    t_end = _t.time() + float(os.environ.get("DOPT_LS_WAIT_S", "3600"))
    left = set(paths)
    while left and _t.time() < t_end:
        left = {p for p in left if not (os.path.exists(p) or os.path.exists(p + ".fail"))}
        if left:
            _t.sleep(2.0)


def op_end(req: dict) -> dict:
    S = SESS.pop(req["key"])
    ep = S.ep
    end_fit = None                          # end state as a learner prefix: only if a further k calls fit
    if not ep.done and ep.B - ep.calls >= S.k_end:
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
    if req.get("value") == "tree":
        # txr1: the leaf's return (t1tree.leaf_return), its end class and archive record. A failure leaves it unvalued.
        from dopt_rl import t1tree
        try:
            out["tv"] = t1tree.leaf_return(ep, S.phase0, S.root_n0, S.root_c0, S.root_inc0)
        except Exception:                   # noqa: BLE001
            out["tv"] = {"error": traceback.format_exc()[-1500:]}
        try:
            out["cls_end"] = pkval.end_class(ep, S.fam)
        except Exception:                   # noqa: BLE001
            out["cls_end"] = None
        try:
            out["arch"] = None if "error" in out["tv"] else t1tree.arch_record(ep, out["cls_end"], out["tv"])
        except Exception:                   # noqa: BLE001
            out["arch"] = None
    elif req.get("value") and S.sgo is not None:
        # sgo1: R, D of the window (dopt_rl/sgo_value.py); a failure leaves the session unvalued
        try:
            from dopt_rl.sgo_value import window_value
            if SGO_DEFER:                   # gpk1d: start the missing runs, hand back at once (dopt_rl/sgo_defer.py)
                from dopt_rl import sgo_defer
                pend = sgo_defer.start(ep, S, SPAWNED)
                if pend is None:
                    out["sgo"] = sgo_defer.no_gain_value(ep, S)
                elif pend:
                    HELD[req["key"]] = S
                    out["sgo_pending"] = pend
                else:
                    out["sgo"] = window_value(ep, S.n0, S.inc0, S.sgo.get("sv"))
            else:
                _sgo_t1_prerun(ep, S)
                out["sgo"] = window_value(ep, S.n0, S.inc0, S.sgo.get("sv"))
        except Exception:                   # noqa: BLE001
            out["sgo"] = {"error": traceback.format_exc()[-1500:]}
        out["cls_end"] = None
        out["arch"] = None
    elif req.get("value"):
        # pkb1: G+ / D of an improve-origin session (pkval.session_value) and the end state's draw class. A failure leaves
        # the session unvalued ({"error"}): the trainer then holds its row out of the return term (phys_valid False).
        if S.phase0 != "repair":
            try:
                if S.cbr1:                                            # cbr1: equal continuous footing
                    out["pk"] = pkval.cbr1_t3_value(ep, S.n0, S.root, S.inc0, S.sp)
                    if S.mfr1 and "error" not in out["pk"]:            # mfr1: calls of the last credit and the drop
                        gs = [p_["call"] for p_ in out["pk"].get("parts") or [] if float(p_.get("g") or 0.0) > 0.0]
                        out["pk"]["c_last_G"] = max(gs) if gs else None
                        inc_e = ep.incumbent()
                        out["pk"]["c_drop"] = (int(inc_e.call) if float(out["pk"].get("D") or 0.0) < 0.0
                                               and inc_e is not None else None)
                elif S.value_fn == "fcr1" and S.fam == "T3":          # fcr1: leak-free class-basin return
                    out["pk"] = pkval.fcr1_t3_value(ep, S.n0, S.root, S.inc0, S.sp)
                else:
                    out["pk"] = pkval.session_value(ep, S.fam, S.n0, S.root, S.inc0, S.sp)
            except Exception:               # noqa: BLE001
                out["pk"] = {"error": traceback.format_exc()[-1500:]}
        try:
            out["cls_end"] = pkval.end_class(ep, S.fam)
        except Exception:                   # noqa: BLE001  no class: the end state is not offered to the learner store
            out["cls_end"] = None
        try:
            out["arch"] = _cbr1_arch(S) if S.cbr1 else _fcr1_arch(S, out.get("cls_end"))
        except Exception:                   # noqa: BLE001
            traceback.print_exc()
            out["arch"] = None
    return out


def _fcr1_arch(S: "_Session", cls_end) -> Optional[list]:
    """fcr1: archive records of a flat window (module docstring): T3|improve structural cells, T1pub|repair
    violated-spec-set cells."""
    ep = S.ep
    pid = ep.problem["problem_id"]
    if S.value_fn == "fcr1" and S.fam == "T3" and S.phase0 != "repair":
        from dopt_rl import t3val
        if cls_end == "feas":
            inc = ep.incumbent()
            m = None if inc is None else pkval.t3_op(ep.problem, inc)
            return [] if m is None else [{"cls": "feas", "key": f"feas|{pid}|{t3val.class_key(inc.design)}", "val": -m}]
        if cls_end == "post":
            return [{"cls": "post", "key": f"post|{pid}|{t3val.class_key(ep.nodes[ep.current].design)}", "val": None}]
        return []
    if S.vs_hist:
        best: Dict[str, dict] = {}
        for h in S.vs_hist:                 # one record per key in this window: its lowest V (the earliest on ties)
            k = f"vs|{pid}|{'+'.join(h['names'])}"
            if k not in best or h["V"] < best[k]["V"]:
                best[k] = h
        return [{"cls": "vs", "key": k, "val": -h["V"], "upto": h["upto"], "calls": h["calls"], "phase": "repair"}
                for k, h in sorted(best.items())]
    return None


def _cbr1_step(S: "_Session", nid) -> None:
    """cbr1: the early stop and the regime-archive candidates of one decision (module docstring)."""
    from dopt_rl import t3val
    ep = S.ep
    if S.n_dec == 1 and (nid is None or S.c0 is None or t3val.class_key(ep.nodes[nid].design) == S.c0):
        S.cbr1_stop = True                  # j = 0 made no node, or stayed in C_0: L_i = 1
    elif nid is not None and nid in S.lineage and not S.mfr1:   # mfr1: gate-open windows run the full H
        n = ep.nodes[nid]
        if (pkval.feasible(n) and t3val.class_key(n.design) != S.c0 and S.raw0 is not None
                and float(n.result.objective) < S.raw0):
            S.cbr1_stop = True              # a lighter raw-feasible design of a new class
    if ep.done or ep.B - ep.calls < CBR1_ARCH_CALLS or ep.incumbent() is None:
        return
    cur = ep.nodes[ep.current]
    sig = pkval.t3_sig(cur.design, _design0(ep))
    if sig == (0, 0, 0):
        return
    rec = {"upto": len(ep.records), "calls": int(ep.calls), "sig": "".join(str(x) for x in sig), "node": int(cur.id)}
    if pkval.feasible(cur):
        S.t3_hist.append(dict(rec, cls="feas"))
    elif not cur.result.failure and cur.parent is not None and \
            t3val.class_key(cur.design) != t3val.class_key(ep.nodes[cur.parent].design):
        n_c = len(ep.problem.get("constraints") or [])
        S.t3_hist.append(dict(rec, cls="post", V=float(design_violation(cur.result, n_c))))


def _cbr1_arch(S: "_Session") -> list:
    """cbr1: per signature the lowest-m_cont feas state and the lowest-V post state of the window (module docstring)."""
    ep = S.ep
    pid = ep.problem["problem_id"]
    best: Dict[str, dict] = {}
    for h in S.t3_hist:
        if h["cls"] == "feas":
            m = pkval.t3_cont(ep.problem, ep.nodes[h["node"]])
            if m is None:
                continue
            val = -float(m)
        else:
            val = -float(h["V"])
        k = f"{h['cls']}|{pid}|{h['sig']}"
        if k not in best or val > best[k]["val"]:
            best[k] = {"cls": h["cls"], "key": k, "val": val, "upto": h["upto"], "calls": h["calls"], "phase": "improve"}
    return [best[k] for k in sorted(best)]


def op_close(req: dict) -> dict:
    SESS.pop(req["key"], None)
    HELD.pop(req["key"], None)
    return {}


def op_sgo_value(req: dict) -> dict:
    """gpk1d: window_value of a session held by op end after its runs' cache files arrived (a failure: {"error"})."""
    S = HELD.pop(req["key"])
    try:
        from dopt_rl.sgo_value import window_value
        return window_value(S.ep, S.n0, S.inc0, S.sgo.get("sv"))
    except Exception:                       # noqa: BLE001
        return {"error": traceback.format_exc()[-1500:]}


OPS = {"hello": op_hello, "open": op_open, "step": op_step, "rewards": op_rewards, "end": op_end, "close": op_close,
       "tree_need": op_tree_need, "sgo_value": op_sgo_value}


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
        for k in [k for k, p in SPAWNED.items() if p.poll() is not None]:   # imp1d: reap finished searches
            SPAWNED.pop(k, None)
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
