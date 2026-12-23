"""exr1 (path stage 8, 12-19; STAGE8_GEMINI.md 2.3 B-C with the coordinator's amendments of 12-19 05:45): the tree returns
below serve T3 and T2pub search trees as well, with the family's own basin operator; T1pub is unchanged.
  operator   T1pub  the one-pass operator below (own process, DOPT_T1P_CACHE)
             T2pub  fin_t2cd (dopt_rl/t2val.py; own process, DOPT_T2CD_CACHE)
             T3     fin_t3f radii-only (dopt_rl/t3val.py, the harness worker's finisher child), keyed by the design's class
                    (installed set, materials, joint offsets: t3val.class_key), cached under DOPT_PKB1_T3_FIN_CACHE: the
                    first raw-feasible design of a class that reaches the cache is finished, every later design of the
                    class reads that finish. F(d) = min(raw(d), finished mass of d's class).
  utility    T1pub +F / s (s from lsearch.s_table, as txr1); T3 and T2pub -F / s_P, s_P = the problem's design-0
             objective from the stage's frozen table DOPT_EXR1_STABLE (fallback: the start incumbent's raw objective).
  repair     T1pub as txr1. T3 / T2pub (minimised): wbar_feas = sum_{c = c_feas..c_end} w(c) (delta_c - delta_{c-1}) /
             delta_{c_end}, delta_c = q(raw(inc_c)) - Q_FEAS (the f part of the q join, >= 0), delta_{c_feas - 1} = 0;
             w(c_feas) when delta_{c_end} = 0 (STAGE8_GEMINI.md 2.3 C 2).
  archive    arch_record returns a list of records. T3: ('feas', class of the end incumbent, -F) or ('post', class of the
             current design). T2pub: 'feas|<pid>|best' (-F of the end incumbent), 'feas|<pid>|early' (end state whose
             incumbent's F beats fin_t2cd of design 0; value -end call: the earliest is kept) and 'post|<pid>|latest' (a
             raw-infeasible end after a change of more than one CST weight; the latest replaces the entry). T1pub as txr1
             (its value +F_end, the same order as txr1's raw F_end).

gpk1h (coordinator 12-23, value wait after the passes): which solves a parallel round runs, and how many. Width: each run
gets the node slots in proportion to its remaining solves (_share) instead of every free slot it finds first (txr1d: a
few runs took 14 extra slots, the others ran one solve at a time). Choice: the candidates most likely to be reached
(collect, best first) instead of the full tree of depth D (2^D - 1 solves for D steps). The walk down the real path, the
accepted edits, the best design, calls, OPERATOR_VERSION and the cache are txr1d's.

txr1d (coordinator 12-18 04:30, generation phase): an operator run in its own process (one()) solves the menu's next
candidates in parallel when free slots exist. The pass is unchanged: a round solves at once every design the sequential
pass can meet in its next D solves whichever way each comparison goes (2^D - 1 at most; W = 1 + the free slots the run
can take among the top DOPT_T1P_SPEC_SLOTS of the DOPT_LS_SLOTS node slots, at most DOPT_T1P_SPEC_W; D the largest with
2^D - 1 <= W), then walks the sequential pass's own path: its solves are counted (calls, solve_s, 'seen'), the others are
discarded. Same accepted path, best design and calls as the sequential pass (the solver is deterministic; a design
solved twice gives the same result, read from the run's memo; solve_s, the solver's own timing of the counted solves,
varies with load as before and no return reads it);
OPERATOR_VERSION and the cache are unchanged. W = 1 (no free slot) is the sequential pass itself. The record adds
'solves_run' (solves made, discarded ones included) and 'spec_w_max'.

txr1c (coordinator 12-18 00:00): the archive cell key carries the class ("feas|<pid>|<M>", "post|<pid>|<M>"); one
writes its .fail marker after creating the cache directory.

txr1b (12-17): needs() and leaf_return() read O(d0) only for a leaf that gained (same returns); arch_record of a
'feas' end without gain uses F(O(end incumbent)) only when it was read (else no archive record).

txr1 (path stage 7, 12-17): the T1pub value operator of stage 7 and the leaf returns of a T1pub search tree.

Scope: method and data only.

Specification: analysis/training_path_20261215/STAGE7_GEMINI.md sections 2.3 B-C, with the amendments of PATH.md block
"Stage 7 (txr1), settled 12-17 23:00" (2: the operator; 3: the repair join in dopt/score.py's form of q). Runs in
dopt_rl/harness_worker.py (op "tree_need" lists the operator runs a leaf's return needs; op "end" with value "tree"
computes the return), and as `python -m dopt_rl.t1tree --one REQ.json` (one operator run in its own process, in one of
the node-wide DOPT_LS_SLOTS slots of dopt_rl/lsearch.py).

Operator O(d) (amendment 2): ONE deterministic pass over the continuous parameters of the circuit, with the environment's
existing menu PubAnalogEnv.legal_edits(d) without SET_M (integer multipliers M stay as d has them). Parameters are taken in
the order the menu lists them for d (devices sorted, W then L; then bias currents, compensation capacitors, resistors);
for each parameter the menu's entries (x0.8, then x1.25, inside the box) are solved in that order until the first one
that improves on the current design (dopt.episode.rank_key: feasible first by objective), which is accepted, and the pass
moves to the next parameter: at most 2 solver calls per parameter, one pass, no second pass. A design already solved in
the pass is not solved again. The same order rule for d0 and for every leaf. F(d) = the best feasible objective of the
pass (never below d's own). The pass's designs never enter an episode, a prompt or a log. Cache: <DOPT_T1P_CACHE>/<pid>/
<sha1(problem version | design key | OPERATOR_VERSION)[:24]>.json (own cache, separate from lsearch's L_20 cache), written
once (temp name + rename) under a lock, lsearch.value's pattern.

Utility U(F) = F / s (T1pub maximises FOM), s = the stage's frozen s table (lsearch.s_table, pool_imp1c's median
first-feasible FOM), fallback FOM(d0) of the tree's start incumbent (STAGE7_GEMINI.md 2.3 B).

Leaf return, improve start (2.3 C 1): d0 = the start incumbent (at absolute call c0), inc_c = the raw-feasible incumbent
held after counted call c (start tree plus the path's designs with call <= c), d_end = inc at the leaf's last call c_end.
  d_end = d0 (no strict raw gain within the 6 calls): G+ = 0, D = 0, no operator run on the leaf.
  else  B_0 = U(O(d0)), B_end = U(O(d_end)), alpha_c = (raw(inc_c) - raw(d0)) / (raw(d_end) - raw(d0)),
        wbar = sum_{c = c0+1..c_end} w(c) (alpha_c - alpha_{c-1}), w(c) = 0.3 + 0.7 (41 - c) / 40 (dopt/score.py's S_40);
        G+ = wbar max(0, B_end - B_0), D = -wbar max(0, B_0 - B_end).
Leaf return, repair start (2.3 C 2, amendment 3): no stop at first feasibility. V_c = the least violation
(dopt_rl.reward.design_violation) over the designs held after call c; c_feas = the first call holding a feasible design.
  G+ = sum_{c = c0+1 .. min(c_end, c_feas - 1)} w(c) 0.5 max(0, V_{c-1} - V_c)
       + 1[c_feas <= c_end] [ w(c_feas) (0.5 V_{c_feas - 1} + Q_FEAS) + wbar_feas (q(F(O(d_end))) - Q_FEAS) ],  D = 0,
  q = dopt.score.q_of, score.py's own q for a feasible design: Q_FEAS + (1 - Q_FEAS) clip(f, 0, 1), f the position of the
  objective from the problem's `ordinary` level to its `better` level. witnesses_private is never read: the two levels are
  the stage's frozen record table DOPT_T1P_QTABLE (scripts/q_table_txr1.py: ordinary = median first-feasible FOM of the
  circuit's stored training episodes in pool_pkb1, better = the best feasible FOM in those episodes); a circuit without
  an entry pays Q_FEAS (no f term). wbar_feas = sum_{c = c_feas..c_end} w(c) (alpha_c - alpha_{c-1}), alpha_c =
  raw(inc_c) / raw(d_end) for c >= c_feas, alpha_{c_feas - 1} = 0 (w(c_feas) when raw(d_end) <= 0).
The leaf's archive record (2.2 item 2): the end state's draw class (pkval.end_class) and cell (problem, M tuple of the end
incumbent for 'feas', of the current design for 'post') and, for 'feas', F(O(end incumbent)) in raw FOM units.
"""
from __future__ import annotations

import hashlib
import heapq
import json
import os
import sys
import time
from typing import Dict, List, Optional

from dopt_rl import lsearch
from dopt_rl.pkval import call_weight, feasible, m_class

OPERATOR_VERSION = ("op1p 2026-12-17: one pass over the continuous parameters of PubAnalogEnv.legal_edits(d) without "
                    "SET_M in the menu's order, the menu's entries per parameter in order, first improvement (rank_key) "
                    "accepted then the next parameter, at most 2 solves per parameter, no design solved twice")
FIXED_VERBS = ("SET_M",)
Q_FEAS = 0.5
P_ACC = 0.259   # gpk1h: accepted share of the counted solves over the stored runs of gpk1g/op1p_cache (12-23); orders the
#                 speculative solves of a round only, never an accept decision
STATS = {"run": 0, "cached": 0, "calls": 0}
_MEMO: Dict[str, dict] = {}
_QT: Optional[dict] = None


# ── the operator ──────────────────────────────────────────────────────────────────────────────────────────────────

def _pkey(e) -> tuple:
    return (e.verb, str(e.args[0]))


_PAR: Dict[str, object] = {}          # txr1d: set by one(): {"env": env, "w": max round width, "pool": made on first use}


def _child_solve(nd):
    """In a forked worker of one()'s pool: the env loaded before the fork solves nd."""
    return _PAR["env"].solve(nd).to_json()


def _extra_slots(k: int) -> list:
    """Up to k free node slots among the top DOPT_T1P_SPEC_SLOTS of lsearch's DOPT_LS_SLOTS (non-blocking)."""
    import fcntl
    if k <= 0:
        return []
    n = max(1, int(os.environ.get("DOPT_LS_SLOTS", "48")))
    d = os.environ.get("DOPT_LS_SLOT_DIR") or f"/tmp/dopt_ls_slots_{os.getuid()}"
    lo = max(0, n - int(os.environ.get("DOPT_T1P_SPEC_SLOTS", "40")))
    got = []
    for i in range(n - 1, lo - 1, -1):
        if len(got) >= k:
            break
        fh = open(os.path.join(d, f"slot{i:03d}"), "a")
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            got.append(fh)
        except OSError:
            fh.close()
    return got


def _share(rem: int, w_max: int) -> int:
    """gpk1h: the round width of this run = its share of the DOPT_LS_SLOTS node slots by remaining solves,
    floor(slots * rem / sum of rem over the operator runs now on the node), in 1 .. w_max. Every run publishes its rem in
    <slot dir>/op1p_<pid>_<start> and holds an exclusive lock on that file while it lives; a file whose lock is free
    belongs to a run that ended and is removed. 1 (the sequential pass) outside one() or on any file error."""
    import fcntl
    import glob
    if w_max <= 1:
        return 1
    d = os.environ.get("DOPT_LS_SLOT_DIR") or f"/tmp/dopt_ls_slots_{os.getuid()}"
    rem = max(1, int(rem))
    try:
        own = _PAR.get("rem_fh")                          # (fd, path)
        if own is None:
            p = os.path.join(d, f"op1p_{os.getpid()}_{time.time_ns()}")
            own = (os.open(p, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644), p)
            fcntl.flock(own[0], fcntl.LOCK_EX)
            _PAR["rem_fh"] = own
        os.pwrite(own[0], b"%06d" % rem, 0)
        tot = rem
        for p in glob.glob(os.path.join(d, "op1p_*")):
            if p == own[1]:
                continue
            try:
                with open(p, "r") as o:
                    try:
                        fcntl.flock(o, fcntl.LOCK_SH | fcntl.LOCK_NB)
                        if os.path.getsize(p) or time.time() - os.path.getmtime(p) > 60.0:
                            os.unlink(p)              # its run ended
                    except BlockingIOError:
                        tot += int(o.read() or 0)
            except (OSError, ValueError):
                continue
        n = max(1, int(os.environ.get("DOPT_LS_SLOTS", "48")))
        return max(1, min(int(w_max), n * rem // tot))
    except OSError:
        return 1


def _share_end() -> None:
    own = _PAR.pop("rem_fh", None)
    if own is not None:
        try:
            os.unlink(own[1])
        except OSError:
            pass
        os.close(own[0])


def _make_pool() -> None:
    """The run's worker pool, forked once while the run holds only its own slot (forked workers inherit open slot
    files, so no extra slot may be open at the fork); the workers inherit the loaded env."""
    import multiprocessing as mp
    _PAR["pool"] = mp.get_context("fork").Pool(int(_PAR["w"]))


def _solve_window(env, nds: list) -> list:
    """Results of the designs nds: in parallel on the forked pool when one() made it, else here one by one."""
    from dopt.env import Result
    if _PAR.get("pool") is None or len(nds) <= 1:
        return [env.solve(nd) for nd in nds]
    return [Result.from_json(r) for r in _PAR["pool"].map(_child_solve, nds, chunksize=1)]


def one_pass(env, design, start, direction: str) -> dict:
    """O(d) from `design` (start = its dopt.env.Result). env is loaded with the problem. No file I/O beyond the slot
    files of the parallel rounds (txr1d: same pass as the sequential one, see the module note).

    The sequential pass as a state machine: state = (current design, parameter index j, entry index q within the menu's
    entries of parameter j on the current design, designs solved so far). nxt(state) = the next candidate the pass
    solves (skipping entries that do not apply or whose design was solved). A round solves, in parallel, the next
    candidate and the ones the pass most likely meets after it (accepted: next parameter on the new design; not
    accepted: next entry; gpk1h: best first), then walks the real path down while its next solve is known: the walk is
    the sequential pass, its solves are counted, the rest are discarded."""
    from dopt.episode import rank_key
    rk = lambda res: rank_key(res, direction)  # noqa: E731
    order: List[tuple] = []
    for e in env.legal_edits(design, None):
        if e.verb in FIXED_VERBS:
            continue
        k = _pkey(e)
        if k not in order:
            order.append(k)
    menus: Dict[tuple, list] = {}

    def entries(d, dk, j):
        m = menus.get((dk, j))
        if m is None:
            m = [x for x in env.legal_edits(d, None) if x.verb not in FIXED_VERBS and _pkey(x) == order[j]]
            menus[(dk, j)] = m
        return m

    applied: Dict[tuple, tuple] = {}

    def nxt(st):
        """(j, q, edit, new design, its key) of the next candidate solved from state st, or None (pass over)."""
        d, dk, j, q, seen = st
        while j < len(order):
            m = entries(d, dk, j)
            while q < len(m):
                a = applied.get((dk, j, q))
                if a is None:
                    nd, _why = env.apply(d, m[q])
                    a = (nd, None if nd is None else env.key(nd))
                    applied[(dk, j, q)] = a
                nd, kk = a
                if nd is not None and kk not in seen:
                    return j, q, m[q], nd, kk
                q += 1
            j, q = j + 1, 0
        return None

    def child(st, c, acc: bool):
        d, dk, j, q, seen = st
        cj, cq, _e, nd, kk = c
        s2 = seen | {kk}
        return (nd, kk, cj + 1, 0, s2) if acc else (d, dk, cj, cq + 1, s2)

    def collect(st, W: int, memo: dict) -> list:
        """gpk1h: the W unsolved candidates the sequential pass is most likely to reach from st, first the next one itself
        (reach probability = product of P_ACC for an accepted, 1 - P_ACC for a rejected comparison on the way)."""
        out, seen_k, heap, tick = [], set(), [(-1.0, 0, st)], 0
        for _ in range(64 * W):                       # a pop without a new design costs no solve; bounded
            if not heap or len(out) >= W:
                break
            pr, _t, s = heapq.heappop(heap)
            c = nxt(s)
            if c is None:
                continue
            if c[4] not in memo and c[4] not in seen_k:
                seen_k.add(c[4])
                out.append(c)
            heapq.heappush(heap, (pr * P_ACC, tick + 1, child(s, c, True)))
            heapq.heappush(heap, (pr * (1.0 - P_ACC), tick + 2, child(s, c, False)))
            tick += 2
        return out

    cur_r = start
    st = (design, env.key(design), 0, 0, frozenset([env.key(design)]))
    calls, solve_s, path = 0, 0.0, []
    memo: Dict[str, object] = {}
    runs, wmax = 0, 1
    W_MAX = max(1, int(_PAR.get("w") or 1))       # 1 outside one() (in-process value(): the sequential pass)
    t0 = time.time()
    while True:
        c = nxt(st)
        if c is None:
            break
        if c[4] not in memo:
            k = _share(2 * (len(order) - c[0]) - (1 if c[1] > 0 else 0), W_MAX) - 1    # gpk1h: at most 2 solves a parameter
            extra = _extra_slots(k)
            if extra and _PAR.get("pool") is None:
                for fh in extra:
                    fh.close()
                _make_pool()
                extra = _extra_slots(k)
            try:
                want = collect(st, 1 + len(extra), memo)
                for x, r in zip(want, _solve_window(env, [x[3] for x in want])):
                    memo[x[4]] = r
                runs += len(want)
                wmax = max(wmax, len(want))
            finally:
                for fh in extra:
                    fh.close()
        # walk the real path while its next solve is known
        while c is not None and c[4] in memo:
            res = memo[c[4]]
            calls += 1
            solve_s += float(res.solver_seconds or 0.0)
            acc = res.failure is None and rk(res) < rk(cur_r)
            if acc:
                cur_r = res
                path.append(c[2].text())
            st = child(st, c, acc)
            c = nxt(st)
    cur_d = st[0]
    ok = bool(cur_r.feasible and cur_r.objective is not None)
    return {"start_obj": start.objective, "start_feasible": bool(start.feasible and start.objective is not None),
            "best_obj": float(cur_r.objective) if ok else None, "best_design": cur_d, "calls": calls,
            "params": len(order), "path": path, "solve_s": round(solve_s, 2), "wall_s": round(time.time() - t0, 2),
            "solves_run": runs, "spec_w_max": wmax}


def cache_path(cache: str, env, problem: dict, design_key: str) -> str:
    ident = "|".join([lsearch.problem_version(env, problem), str(design_key), OPERATOR_VERSION])
    return os.path.join(cache, str(problem["problem_id"]), hashlib.sha1(ident.encode()).hexdigest()[:24] + ".json")


def _cache() -> str:
    c = os.environ.get("DOPT_T1P_CACHE")
    if not c:
        raise RuntimeError("DOPT_T1P_CACHE unset (the stage's operator cache)")
    return c


def lookup(env, problem: dict, design_key: str) -> Optional[str]:
    """The cache path of O(design) when no file holds it yet, else None."""
    path = cache_path(_cache(), env, problem, design_key)
    return None if (path in _MEMO or os.path.exists(path)) else path


def value(env, problem: dict, design, start, design_key: Optional[str] = None) -> dict:
    """O(design) with the cache (lsearch.value's lock pattern); runs it here when no file holds it."""
    key = design_key or env.key(design)
    path = cache_path(_cache(), env, problem, key)
    if path in _MEMO:
        return dict(_MEMO[path], cached=True)
    o = lsearch._read(path)
    if o is not None:
        STATS["cached"] += 1
        _MEMO[path] = o
        return dict(o, cached=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lock = path + ".lock"
    t0 = time.time()
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            break
        except FileExistsError:
            o = lsearch._read(path)
            if o is not None:
                _MEMO[path] = o
                return dict(o, cached=True)
            if lsearch._holder_gone(lock) or time.time() - t0 > lsearch.HANG_S:
                try:
                    os.unlink(lock)
                except OSError:
                    pass
            time.sleep(0.5)
    try:
        o = lsearch._read(path)
        if o is not None:
            _MEMO[path] = o
            return dict(o, cached=True)
        res = start() if callable(start) else start
        o = one_pass(env, design, res, problem["objective"]["direction"])
        o.update({"problem_id": problem["problem_id"], "design_key": key, "operator": OPERATOR_VERSION,
                  "time": time.time()})
        tmp = path + f".tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(o, f)
        os.replace(tmp, path)
        STATS["run"] += 1
        STATS["calls"] += int(o["calls"])
        _MEMO[path] = o
        return dict(o, cached=False)
    finally:
        try:
            os.unlink(lock)
        except OSError:
            pass


def _fam(ep) -> str:
    from dopt.families import family_of
    return str(family_of(ep.problem["family"]))


class _ClsNode:
    """exr1 T3: a node seen through its class key (t3val.finished caches by node.key)."""
    def __init__(self, node):
        from dopt_rl import t3val
        self.key = "cls:" + t3val.class_key(node.design)
        self.design, self.result, self.id = node.design, node.result, node.id


def F_of(ep, node) -> Optional[float]:
    """F(d) for a raw-feasible node: T1pub max(raw, best of O(d)); T2pub min(raw, fin_t2cd); T3 min(raw, class finish)."""
    fam = _fam(ep)
    raw = float(node.result.objective)
    if fam == "T2pub":
        from dopt_rl import t2val
        return t2val.F_of(ep, node)
    if fam == "T3":
        from dopt_rl import t3val
        o = t3val.finished(ep.problem, _ClsNode(node))
        b = o.get("objective")
        return raw if b is None else min(raw, float(b))
    o = value(ep.env, ep.problem, node.design, node.result, design_key=node.key)
    b = o.get("best_obj")
    return raw if b is None else max(raw, float(b))


def request(ep, node) -> Optional[dict]:
    fam = _fam(ep)
    if fam == "T3":
        return None                                  # exr1: T3 finishes run in the harness worker's finisher child
    if fam == "T2pub":
        from dopt_rl import t2val
        return t2val.request(ep, node)
    path = lookup(ep.env, ep.problem, node.key)
    if path is None:
        return None
    return {"out": path, "problem": ep.problem, "family": ep.problem["family"], "design": node.design,
            "design_key": node.key, "start": node.result.to_json()}


def spawn(req: dict, log_path: Optional[str] = None):
    """One operator run in its own process (python -m dopt_rl.t1tree --one REQ). Returns the Popen.
    exr1: a T2pub request goes to dopt_rl.t2val."""
    import subprocess
    from dopt.families import family_of
    if str(family_of(req["family"])) == "T2pub":
        from dopt_rl import t2val
        return t2val.spawn(req, log_path)
    d = os.environ.get("DOPT_T1P_SPAWN_DIR") or os.path.join(os.path.dirname(os.path.abspath(_cache())), "t1p_spawn")
    os.makedirs(d, exist_ok=True)
    f = os.path.join(d, os.path.basename(req["out"]))
    tmp = f + f".tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fo:
        json.dump(req, fo)
    os.replace(tmp, f)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
    log = open(log_path or os.devnull, "ab")
    try:
        return subprocess.Popen([sys.executable, "-m", "dopt_rl.t1tree", "--one", f], cwd=root, env=dict(os.environ),
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    finally:
        log.close()


def one(req_path: str) -> int:
    req = json.load(open(req_path, encoding="utf-8"))
    out = req["out"]
    if os.path.exists(out):
        return 0
    slot = lsearch._take_slot()
    try:
        if os.path.exists(out):
            return 0
        from dopt.env import Result
        from dopt.families import make_env
        env = make_env(req["family"])
        env.load(req["problem"])
        _PAR["env"] = env
        _PAR["w"] = max(1, int(os.environ.get("DOPT_T1P_SPEC_W", "15")))
        try:
            value(env, req["problem"], req["design"], Result.from_json(req["start"]), design_key=str(req["design_key"]))
        finally:
            if _PAR.get("pool") is not None:
                _PAR["pool"].terminate()
                _PAR["pool"] = None
        return 0
    except Exception:                                       # noqa: BLE001
        import traceback
        os.makedirs(os.path.dirname(out), exist_ok=True)       # txr1c
        with open(out + ".fail", "w", encoding="utf-8") as f:
            f.write(traceback.format_exc()[-4000:])
        return 1
    finally:
        _share_end()
        slot.close()


# ── the tree's leaf returns ───────────────────────────────────────────────────────────────────────────────────────

def _better(a: float, b: float, mx: bool) -> bool:
    return a > b if mx else a < b


def _maxdir(ep) -> bool:
    d = str(((ep.problem.get("objective") or {}).get("direction")) or ep.direction or "max").lower()
    return d.startswith("max")


def incumbents(ep, n0: int, c0: int, c_end: int) -> Dict[int, Optional[int]]:
    """{c: node id of the raw-feasible incumbent held after counted call c} for c = c0..c_end (start tree = nodes[:n0])."""
    mx = _maxdir(ep)
    best = None
    for n in ep.nodes[:n0]:
        if feasible(n) and (best is None or _better(float(n.result.objective), float(best.result.objective), mx)):
            best = n
    path = sorted((n for n in ep.nodes[n0:]), key=lambda n: (int(n.call), int(n.id)))
    out: Dict[int, Optional[int]] = {}
    k = 0
    for c in range(c0, c_end + 1):
        while k < len(path) and int(path[k].call) <= c:
            n = path[k]
            if feasible(n) and (best is None or _better(float(n.result.objective), float(best.result.objective), mx)):
                best = n
            k += 1
        out[c] = None if best is None else int(best.id)
    return out


def violations(ep, n0: int, c0: int, c_end: int) -> Dict[int, float]:
    """{c: least violation over the designs held after call c}."""
    from dopt_rl.reward import design_violation
    n_c = len(ep.problem.get("constraints") or [])
    v = min([design_violation(n.result, n_c) for n in ep.nodes[:n0]] or [float("inf")])
    path = sorted((n for n in ep.nodes[n0:]), key=lambda n: (int(n.call), int(n.id)))
    out, k = {}, 0
    for c in range(c0, c_end + 1):
        while k < len(path) and int(path[k].call) <= c:
            v = min(v, design_violation(path[k].result, n_c))
            k += 1
        out[c] = v
    return out


_ST: Optional[dict] = None


def _stable() -> dict:
    """exr1: {problem_id: design-0 objective} of T3 / T2pub (DOPT_EXR1_STABLE, the stage's frozen table)."""
    global _ST
    if _ST is None:
        p = os.environ.get("DOPT_EXR1_STABLE")
        _ST = {}
        if p:
            with open(p, encoding="utf-8") as f:
                _ST = {str(k): float(v) for k, v in json.load(f).get("s_P", {}).items()}
    return _ST


def _scale(ep, d0) -> float:
    if _fam(ep) in ("T3", "T2pub"):
        s = _stable().get(ep.problem["problem_id"])
        if s is None or not s > 0.0:
            s = abs(float(d0.result.objective)) if d0 is not None and d0.result.objective is not None else 0.0
        if not s > 0.0:
            raise RuntimeError(f"{ep.problem['problem_id']}: no positive s_P")
        return float(s)
    s = lsearch.s_table().get(ep.problem["problem_id"])
    if s is None or not s > 0.0:
        s = float(d0.result.objective) if d0 is not None and d0.result.objective is not None else 0.0
    if not s > 0.0:
        raise RuntimeError(f"T1pub {ep.problem['problem_id']}: no positive s")
    return float(s)


def q_table() -> dict:
    global _QT
    if _QT is None:
        p = os.environ.get("DOPT_T1P_QTABLE")
        if not p:
            raise RuntimeError("DOPT_T1P_QTABLE unset (the stage's frozen ordinary / better record levels)")
        with open(p, encoding="utf-8") as f:
            _QT = json.load(f)
    return _QT


def q_join(problem: dict, F: float) -> float:
    """dopt.score.q_of for a feasible design of objective F, with the record levels of q_table() in place of the private
    witnesses; Q_FEAS for a circuit without levels."""
    from dopt.score import q_of
    t = q_table()
    pid = problem["problem_id"]
    o, b = (t.get("ordinary") or {}).get(pid), (t.get("better") or {}).get(pid)
    if o is None or b is None:
        return Q_FEAS
    pseudo = {"problem_id": pid, "objective": dict(problem["objective"]),
              "witnesses_private": {"ordinary": float(o), "better": float(b)}}
    return float(q_of(float(F), True, pseudo))


def needs(ep, phase0: str, n0: int, c0: int, inc0: Optional[int]) -> List[dict]:
    """The operator runs the leaf's return and archive record need that no cache holds (requests for spawn)."""
    c_end = int(ep.calls)
    inc = incumbents(ep, n0, c0, c_end)
    mx = _maxdir(ep)
    want = []
    if phase0 != "repair":
        if inc0 is None:
            return []
        e = inc[c_end]
        if e is not None and e != inc0 and _better(float(ep.nodes[e].result.objective),
                                                   float(ep.nodes[inc0].result.objective), mx):
            want.append(ep.nodes[inc0])     # txr1b: d0 only when the leaf gained (a leaf without gain returns 0)
            want.append(ep.nodes[e])
    elif inc[c_end] is not None:
        want.append(ep.nodes[inc[c_end]])
    if want and _fam(ep) == "T2pub":                 # exr1: design 0's fin_t2cd for the 'early' archive slot
        n0d = _design0(ep)
        if n0d is not None:
            want.append(n0d)
    out, seen = [], set()
    for n in want:
        if n.key in seen:
            continue
        seen.add(n.key)
        rq = request(ep, n)
        if rq is not None:
            out.append(rq)
    return out


def leaf_return(ep, phase0: str, n0: int, c0: int, inc0: Optional[int]) -> dict:
    """G+, D and their parts for the path held in `ep` (tree root = nodes[:n0] at absolute call c0)."""
    c_end = int(ep.calls)
    mx = _maxdir(ep)
    sg = 1.0 if mx else -1.0
    inc = incumbents(ep, n0, c0, c_end)
    out: dict = {"c0": int(c0), "c_end": c_end, "calls": c_end - int(c0)}
    if phase0 != "repair":
        if inc0 is None or not feasible(ep.nodes[inc0]):
            return {"error": "no raw-feasible start incumbent"}
        d0 = ep.nodes[inc0]
        r0 = float(d0.result.objective)
        e = inc[c_end]
        s = _scale(ep, d0)
        if e is None or e == inc0 or not _better(float(ep.nodes[e].result.objective), r0, mx):
            # txr1b: no strict raw gain: G+ = D = 0 without reading O(d0)
            out.update(Gp=0.0, D=0.0, wbar=None, B0=None, B_end=None, F0=None, F_end=None, s=s, gain=False)
            return out
        F0 = F_of(ep, d0)
        B0 = sg * F0 / s
        out.update(B0=B0, F0=F0, s=s)
        de = ep.nodes[e]
        re_ = float(de.result.objective)
        Fe = F_of(ep, de)
        Be = sg * Fe / s
        wbar, prev = 0.0, 0.0
        for c in range(c0 + 1, c_end + 1):
            a = (float(ep.nodes[inc[c]].result.objective) - r0) / (re_ - r0) if inc[c] is not None else 0.0
            a = min(1.0, max(0.0, a))
            wbar += call_weight(c) * (a - prev)
            prev = a
        out.update(Gp=wbar * max(0.0, Be - B0), D=-wbar * max(0.0, B0 - Be), wbar=wbar, B_end=Be, F_end=Fe,
                   gain=True)
        return out
    # repair start
    V = violations(ep, n0, c0, c_end)
    c_feas = next((c for c in range(c0 + 1, c_end + 1) if inc[c] is not None), None)
    G = 0.0
    last = c_end if c_feas is None else c_feas - 1
    for c in range(c0 + 1, last + 1):
        G += call_weight(c) * 0.5 * max(0.0, V[c - 1] - V[c])
    out.update(c_feas=c_feas, V0=V[c0])
    if c_feas is None:
        out.update(Gp=G, D=0.0, feasible_end=False)
        return out
    de = ep.nodes[inc[c_end]]
    re_ = float(de.result.objective)
    Fe = F_of(ep, de)
    q = q_join(ep.problem, Fe)
    if _fam(ep) in ("T3", "T2pub"):                  # exr1: arrival weight on the f part of the q join
        dl = {c: max(0.0, q_join(ep.problem, float(ep.nodes[inc[c]].result.objective)) - Q_FEAS)
              for c in range(c_feas, c_end + 1)}
        if dl[c_end] > 0.0:
            wf, prev = 0.0, 0.0
            for c in range(c_feas, c_end + 1):
                wf += call_weight(c) * (dl[c] - prev) / dl[c_end]
                prev = dl[c]
        else:
            wf = call_weight(c_feas)
    elif sg * re_ > 0.0:
        wf, prev = 0.0, 0.0
        for c in range(c_feas, c_end + 1):
            a = min(1.0, max(0.0, float(ep.nodes[inc[c]].result.objective) / re_))
            wf += call_weight(c) * (a - prev)
            prev = a
    else:
        wf = call_weight(c_feas)
    G += call_weight(c_feas) * (0.5 * V[c_feas - 1] + Q_FEAS) + wf * (q - Q_FEAS)
    out.update(Gp=G, D=0.0, feasible_end=True, F_end=Fe, q_end=q, wbar_feas=wf)
    return out


def _design0(ep):
    """exr1: the episode's design 0 (node 0) when raw-feasible, else None."""
    n = ep.nodes[0] if ep.nodes else None
    return n if n is not None and feasible(n) else None


def arch_record(ep, cls_end: Optional[str], tv: dict) -> Optional[list]:
    """Archive records of the leaf's end state (module docstring, exr1 paragraph); a list, possibly empty."""
    fam = _fam(ep)
    pid = ep.problem["problem_id"]
    if fam == "T1pub":
        a = _arch_t1(ep, cls_end, tv)
        return [] if a is None else [a]
    if fam == "T3":
        from dopt_rl import t3val
        if cls_end == "feas":
            inc = ep.incumbent()
            if inc is None or tv.get("F_end") is None:
                return []
            return [{"cls": "feas", "key": f"feas|{pid}|{t3val.class_key(inc.design)}", "val": -float(tv["F_end"])}]
        if cls_end == "post":
            return [{"cls": "post", "key": f"post|{pid}|{t3val.class_key(ep.nodes[ep.current].design)}", "val": None}]
        return []
    if fam == "T2pub":
        out = []
        if cls_end == "feas" and tv.get("F_end") is not None:
            out.append({"cls": "feas", "key": f"feas|{pid}|best", "val": -float(tv["F_end"])})
            d0 = _design0(ep)
            if d0 is not None:
                from dopt_rl import t2val
                p = t2val.cache_path(t2val._cache(), ep.env, ep.problem, d0.key)
                o = lsearch._read(p)
                if o is not None and o.get("local_opt"):     # exr1b: a bound-reaching design 0 is not valued
                    f0 = float(d0.result.objective) if o.get("best_obj") is None else min(
                        float(d0.result.objective), float(o["best_obj"]))
                    if float(tv["F_end"]) < f0:
                        out.append({"cls": "feas", "key": f"feas|{pid}|early", "val": -float(ep.calls)})
        elif cls_end == "post":
            out.append({"cls": "post", "key": f"post|{pid}|latest", "val": None, "replace": True})
        return out
    return []


def _arch_t1(ep, cls_end: Optional[str], tv: dict) -> Optional[dict]:
    """Archive cell of the leaf's end state: ('feas', M of the end incumbent, F) or ('post', M of the current design)."""
    pid = ep.problem["problem_id"]
    if cls_end == "feas":
        inc = ep.incumbent()
        if inc is None or tv.get("F_end") is None:
            return None
        return {"cls": "feas", "key": f"feas|{pid}|{m_class(inc.design)}", "val": float(tv["F_end"])}
    if cls_end == "post":
        return {"cls": "post", "key": f"post|{pid}|{m_class(ep.nodes[ep.current].design)}", "val": None}
    return None


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--one":
        sys.exit(one(sys.argv[2]))
    sys.exit("usage: python -m dopt_rl.t1tree --one REQ.json")
