"""Prover continuation runner (roundtable 20261209-162936-8b24, adopted P7 "Prover continuation"; owner approved 12-09
17:2x, live during RL). Bundle python (harness + solvers), CPU only, PYTHONPATH = harness : impl_cap4 : vm_prep.

For one held state (a logged episode restored after `upto` decisions: held designs, incumbent, latest design, calls used
c_0) the runner draws K = 8 greedy continuations for n = min(20, B - c_0) solver calls, on the episode as
Episode.from_log restores it (logged results, no solver call for the prefix). Start node (coordinator 12-09, P7 / PAV:
the continuation runs from the state after the step, and the step's product is the new node): the node the sibling's
last node-producing decision of its session created or revisited (= ep.current); the leader when that node is a
divergence (result.failure) or the session produced no node (all replies refused / malformed / unfinished). Greedy as
dopt/comparators.py run_greedy otherwise: first improvement relative to cur by the episode's rank key over random legal
edits of cur's design, parent = cur. When it stops at a local optimum of the start node's basin with calls left, it
continues once from the leader with the remaining calls; the calls of each part are recorded (u_b basin, u_l leader).
Common random numbers: continuation k of every sibling of one start uses the generator seeded by (start key, k). Per
continuation the runner stores the S_B-weighted level gain w(c) r_c of each of its calls c = c_0 + 1 .. c_0 + n (value
target's reward code, state.Tracker: dopt_rl.reward.call_reward, T4 improve in ln-cost, so a continuation pays only when
it lifts the held state), twice: `f` every reward, `t` up to and including the first feasible design when the state is
in repair (the repair head's target; equal to `f` in improve). V_mu(state) = mean over the K continuations of the sum
over its calls. No witness is read; the actor never sees any of it.

Evaluated states (one work item = one log):
  rl   "end": the sibling's state after its session (decisions at .. T); the live credit term uses this state.
       "post1": in addition, when the session reached the end of the episode (realized learner returns exist), the
       state after its first charged decision, with the realized learner return over the same calls the prover covers.
  hzn  "s1": the sibling's state after its call-1 decisions, with the realized cs3 return of each of its 3
       continuations (B/s<sss>_i<i>_m0..m2) and their call spans.
Session reward per state: sum of w(c) r_c over the sibling's decisions from the shared start to the state (f and t).

  python -m dopt_vm.prover --work <work.jsonl> --out <dir> --shard i --nshards N [--workers 64]
     work lines {"key", "path", "kind": rl | hzn, "group", "family"}; output <dir>/prover_<i>.jsonl, one line per log
     with a list of evaluated states; restart-safe (logged keys are skipped).
  python -m dopt_vm.prover --build-work <work.jsonl>   (lists the rl and hzn logs of dopt_vm.extract.jobs())
  The trainer hook (dopt_vm/prover_hook.py) runs this module as a CPU subprocess on one update's session logs.
"""

from __future__ import annotations

import argparse
import copy
import glob
import hashlib
import json
import os
import time
import zlib
from multiprocessing import Pool

import numpy as np

from dopt.episode import Episode, rank_key
from dopt.families import make_env
from dopt_rl.reward import objective_scale
from dopt_vm.state import Tracker, w_call

K = 8
MAX_CALLS = 20
PROVER_ACTOR = {"kind": "prover_greedy", "params": {"comparator": "dopt.comparators.run_greedy from the current node",
                                                    "K": K, "max_calls": MAX_CALLS, "crn": "seed (start key, k)",
                                                    "restart": "once from the leader at a local optimum"},
                "provenance": "P7 prover continuation (roundtable 20261209-162936-8b24), training-time only"}
R9 = os.environ.get("DOPT_R9", "/project/community/wxu2/dopt_b1_9b")   # DOPT_R9: a copy elsewhere (trace, 12-10)
FU = None
ENVS = {}
POST1 = True          # also evaluate the post-call-1 state of sessions that reached the end (alpha_mu R data); off in the hook


def _init(fu, post1=True):
    global FU, POST1
    FU, POST1 = fu, post1
    os.environ.setdefault("OMP_NUM_THREADS", "1")


def _env(fam, problem):
    if fam not in ENVS:
        ENVS[fam] = make_env(fam)
    e = ENVS[fam]
    e.load(problem)
    return e


def crn_seed(start_key: str, k: int) -> int:
    return int(hashlib.sha1(f"{start_key}|{k}".encode()).hexdigest()[:8], 16)


def _tracker(env, p, sP, fam, B, recs):
    tr = Tracker(env, p, sP, f"{fam}|improve", B)
    sup = [r["node"] for r in recs if r.get("type") == "supplied" and r.get("node")]
    if not sup:
        sup = [{"design": p["design0"], "result": p["reading0"]["result"]}] + \
              [{"design": e["design"], "result": e["reading"]["result"]} for e in (p.get("prior_evals") or [])]
    for n in sup:
        tr.supplied(n)
    tr.start_done()
    return tr


def _clone(tr):
    env, vec, vrec = tr.env, tr._vec, tr._vrec
    tr.env, tr._vec, tr._vrec = None, {}, {}
    out = copy.deepcopy(tr)
    tr.env, tr._vec, tr._vrec = env, vec, vrec
    out.env = env
    return out


def _r6(x):
    return [round(float(v), 7) for v in x]


def _per_call(tr, decs, c0: int, n: int, repair: bool):
    """Per-call weighted gains (f, t) of `decs` applied to tracker `tr` (mutated), call offsets 1..n."""
    f = np.zeros(n)
    t = np.zeros(n)
    hit = False
    for d in decs:
        r, ca, _ch, _k, fa = tr.decision(d)
        if n == 0:
            continue
        off = min(max(ca - c0, 1), n) - 1
        g = w_call(ca) * r
        f[off] += g
        if not hit:
            t[off] += g
            if repair and fa:
                hit = True
    return f, t


def _start_node(decs, lo: int, hi: int):
    """Node id of the last decision in [lo, hi) that created or revisited a node (outcome node set), else None."""
    for t in range(hi - 1, lo - 1, -1):
        nid = (decs[t].get("outcome") or {}).get("node")
        if nid is not None:
            return int(nid)
    return None


def greedy_from(ep: Episode, rng, start_id):
    """run_greedy from node `start_id` (leader when None or a divergence); one restart from the leader at a local
    optimum of the start basin while calls are left. Returns (start kind, calls in the basin part, calls after it)."""
    rk = lambda nd: rank_key(nd.result, ep.direction)  # noqa: E731
    if start_id is not None and ep.nodes[start_id].result.failure is None:
        cur, kind = ep.nodes[start_id], "current"
    else:
        cur, kind = ep.leader(), ("leader_divergence" if start_id is not None else "leader_no_node")
    c_start = ep.calls
    restarted, c_switch = kind != "current", None
    while not ep.done:
        ed = ep.env.legal_edits(cur.design, rng)
        improved = False
        for i in rng.permutation(len(ed)):
            if ep.done:
                break
            o = ep.step_action(cur.id, ed[int(i)], actor=PROVER_ACTOR)["outcome"]
            nd = ep.nodes[o["node"]] if o.get("node") is not None else None
            if nd is not None and nd.result.failure is None and rk(nd) < rk(cur):
                cur, improved = nd, True
                break
        if not improved and not ep.done:
            if not restarted:
                restarted, c_switch, cur = True, ep.calls, ep.leader()
                continue
            ep.stop("prover greedy: no improving edit (local optimum)", actor=PROVER_ACTOR)
    if c_switch is None:
        return kind, ep.calls - c_start, 0
    return kind, c_switch - c_start, ep.calls - c_switch


def prover_value(recs, env, tr_state, upto: int, start_key: str, ks=None, start_id=None):
    """Greedy continuations k in ks (default 0..K-1) from the state after `upto` decisions of `recs`, started at node
    start_id (greedy_from); tr_state = Tracker at that state. The trainer hook splits one state into per-seed work units
    (ks = [k]) and merges them by k."""
    ks = list(range(K)) if ks is None else [int(k) for k in ks]
    c0, B = tr_state.calls, tr_state.B
    n = max(0, min(MAX_CALLS, B - c0))
    repair = not tr_state.feasible
    F, T, used, ub, ul, kind = [], [], [], [], [], None
    for k in (ks if n > 0 else []):
        ep, _mism = Episode.from_log(recs, env, upto=upto, branch=True, actor=PROVER_ACTOR)
        if ep.calls != c0:
            raise RuntimeError(f"restored calls {ep.calls} != tracker calls {c0} at upto {upto}")
        ep.B = c0 + n
        ep.max_decisions = len(ep.records) + 3 * n
        kind, b_, l_ = greedy_from(ep, np.random.default_rng(crn_seed(start_key, k)), start_id)
        f, t = _per_call(_clone(tr_state), ep.records[upto:], c0, n, repair)
        F.append(_r6(f)); T.append(_r6(t)); used.append(ep.calls - c0); ub.append(b_); ul.append(l_)
    return {"n": n, "c0": c0, "repair": repair, "k": ks if n > 0 else [], "f": F, "t": T, "used": used,
            "u_b": ub, "u_l": ul, "start": kind, "start_node": start_id,
            "V_f": float(np.sum(F) / len(F)) if F else 0.0, "V_t": float(np.sum(T) / len(T)) if T else 0.0}


def _replay(env, p, sP, fam, B, recs):
    """Tracker replay of a whole log: per decision (r, c_abs, charged, kind, feasible after, calls after)."""
    tr = _tracker(env, p, sP, fam, B, recs)
    out = []
    for d in (r for r in recs if r.get("type") == "decision"):
        r, ca, ch, kd, fa = tr.decision(d)
        out.append((r, ca, ch, kd, fa, tr.calls))
    return out


def _sum_w(rows, lo, hi, repair, cmax=None):
    """(f, t) weighted gain of decisions [lo, hi) of a replay, calls <= cmax, t truncated at first feasibility."""
    f = t = 0.0
    hit = False
    for x in rows[lo:hi]:
        r, ca, _ch, _kd, fa, _c = x
        if cmax is not None and ca > cmax:
            break
        g = w_call(ca) * r
        f += g
        if not hit:
            t += g
            if repair and fa:
                hit = True
    return f, t


def _state_at(env, p, sP, fam, B, recs, upto):
    tr = _tracker(env, p, sP, fam, B, recs)
    for d in [r for r in recs if r.get("type") == "decision"][:upto]:
        tr.decision(d)
    return tr


def one(item):
    t0 = time.time()
    try:
        path, kind = item["path"], item["kind"]
        recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        h = recs[0]
        p = h["problem"]
        fam = str(h["family"])[:2]
        B = int(h.get("budget_B") or p.get("budget_B") or 40)
        sP = objective_scale(p, FU.get(fam))
        env = _env(fam, p)
        foot = next((r for r in recs if r.get("type") == "footer"), None)
        maxd = int(h.get("max_decisions") or 3 * B)
        rows = _replay(env, p, sP, fam, B, recs)
        T = len(rows)
        br = h.get("branch") or {}
        at = int(br.get("at_decision", 0))
        if kind == "hzn":
            meta = json.load(open(path[:-len(".jsonl")] + ".meta"))
            a0 = int(json.load(open(meta["src"][:-len(".jsonl")] + ".meta"))["start_decisions"])
            ab = json.loads(open(meta["src"], encoding="utf-8").readline()).get("branch") or {}
            fkey = f"{ab.get('from_episode')}|{a0}"
        else:
            a0 = at
            fkey = f"{br.get('from_episode')}|{br.get('at_decision')}"
        c_start = rows[a0 - 1][5] if a0 > 0 else _state_at(env, p, sP, fam, B, recs, 0).calls
        st0 = _state_at(env, p, sP, fam, B, recs, a0)
        start_phase = "improve" if st0.feasible else "repair"
        terminal = (rows[-1][5] >= B if rows else False) or T >= maxd or (T > 0 and rows[-1][3] == "stop") \
            or bool(foot and foot.get("stopped"))
        pts = []
        if kind == "hzn":
            pts.append(("s1", at))
        else:
            pts.append(("end", T))
            fc = next((t for t in range(a0, T) if rows[t][2] > 0), None)
            if POST1 and terminal and fc is not None and fc + 1 < T:
                pts.append(("post1", fc + 1))
        decs = [r for r in recs if r.get("type") == "decision"]
        ev = []
        for where, upto in pts:
            tr_e = _state_at(env, p, sP, fam, B, recs, upto)
            sf, st_ = _sum_w(rows, a0, upto, start_phase == "repair")
            pv = prover_value(recs, env, tr_e, upto, item["group"], item.get("seeds"), _start_node(decs, a0, upto))
            e = {"where": where, "upto": upto, "c_eval": tr_e.calls, "eval_phase": "improve" if tr_e.feasible else "repair",
                 "session_f": sf, "session_t": st_, "prover": pv}
            if where == "post1":
                rf, rt = _sum_w(rows, upto, T, not tr_e.feasible, cmax=tr_e.calls + pv["n"])
                af, at_ = _sum_w(rows, upto, T, not tr_e.feasible)
                e["real"] = [{"f": rf, "t": rt, "span": pv["n"], "f_all": af, "t_all": at_}]
            ev.append(e)
        if kind == "hzn":
            real = []
            for m in range(3):
                pm = path[:-len("_m0.jsonl")] + f"_m{m}.jsonl"
                if not os.path.exists(pm):
                    continue
                rm = [json.loads(l) for l in open(pm, encoding="utf-8") if l.strip()]
                xm = _replay(env, p, sP, fam, B, rm)
                atm = int((rm[0].get("branch") or {}).get("at_decision", 0))
                c1 = xm[atm - 1][5] if atm > 0 else 0
                rf, rt = _sum_w(xm, atm, len(xm), not ev[0]["eval_phase"] == "improve")
                real.append({"m": m, "f": rf, "t": rt, "span": (xm[-1][5] if xm else c1) - c1})
            ev[0]["real"] = real
        return {"key": item["key"], "family": fam, "kind": kind, "group": item["group"], "fkey": fkey,
                "eid": h.get("episode_id") or os.path.basename(path), "a0": a0, "at": at, "T": T, "B": B,
                "terminal": bool(terminal), "c_start": c_start, "start_phase": start_phase, "evals": ev,
                "secs": round(time.time() - t0, 2)}
    except Exception as e:  # noqa: BLE001
        return {"key": item.get("key"), "err": f"{item.get('path')}: {e!r}"[:400], "secs": round(time.time() - t0, 2)}


def build_work(out):
    from dopt_vm.extract import jobs
    js, _ = jobs()
    lines = []
    for src, path, stage, step in js:
        b = os.path.basename(path)
        if src == "rl":
            g = f"{stage}|{step}|{b.rsplit('__s', 1)[0]}"
            lines.append({"key": f"{stage}|{step}|{b}", "path": path, "kind": "rl", "group": g})
        elif src == "hzn":
            s, i, m = b[:-len(".jsonl")].split("_")
            if m != "m0":
                continue
            lines.append({"key": f"{stage}|{s}_{i}", "path": path, "kind": "hzn", "group": f"{stage}|{s}"})
    # family from the log header (rl file names are uuids)
    for x in lines:
        with open(x["path"], encoding="utf-8") as f:
            x["family"] = str(json.loads(f.readline())["family"])[:2]
    with open(out, "w") as f:
        for x in lines:
            f.write(json.dumps(x) + "\n")
    print(f"[prover] work {len(lines)} logs -> {out}", flush=True)


def order(items):
    """hzn first; then rl by family T3, T4, T2, T1 (cheap solvers first); groups kept together, in hashed order."""
    fr = {"T3": 0, "T4": 1, "T2": 2, "T1": 3}
    return sorted(items, key=lambda x: (0 if x["kind"] == "hzn" else 1, fr.get(x["family"], 9),
                                        zlib.crc32(x["group"].encode()), x["key"]))


def load_fu():
    fu = json.load(open(R9 + "/pool_r3h_9b/family_units.json"))
    return {k[:2]: float(v) for k, v in fu.items()}


def _complete(path) -> bool:
    """A session log is complete once its last line is the footer (Episode.write writes header .. footer)."""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 262144))
            last = f.read().rstrip(b"\n").rsplit(b"\n", 1)[-1]
        return json.loads(last).get("type") == "footer"
    except Exception:  # noqa: BLE001
        return False


def serve(a):
    """Trainer-hook mode (dopt_vm/prover_hook.py). Session logs under --watch (step*/*.jsonl, modified at or after
    --since) are taken as they complete during generation, one work unit per (log, seed k), group = the uid before
    "__s"; when <ctl>/expected.jsonl appears ({"path", "group"} per session of the update) every listed log not yet taken
    is added, every unit is awaited and <ctl>/DONE is written. Output <out>/prover_hook.jsonl, one line per unit."""
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.ctl, exist_ok=True)
    outp = os.path.join(a.out, "prover_hook.jsonl")
    exp_p = os.path.join(a.ctl, "expected.jsonl")
    seen, pend = set(), []
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(load_fu(), False)) as pool, open(outp, "a") as f:
        def put(o):
            f.write(json.dumps(o) + "\n")
            f.flush()

        expected = None
        while True:
            if os.path.exists(exp_p):
                expected = [json.loads(l) for l in open(exp_p) if l.strip()]
                cands = [(x["path"], str(x["group"])) for x in expected]
            else:
                cands = [(q, os.path.basename(q).rsplit("__s", 1)[0])
                         for q in glob.glob(os.path.join(a.watch, "step*", "*.jsonl"))
                         if q not in seen and os.path.getmtime(q) >= a.since and _complete(q)]
            for q, g in cands:
                if q in seen:
                    continue
                seen.add(q)
                b = os.path.basename(q)
                for k in range(K):
                    pend.append(pool.apply_async(one, ({"key": f"{b}#k{k}", "path": q, "kind": "rl", "group": g,
                                                         "seeds": [k]},), callback=put))
            if expected is not None:
                break
            time.sleep(2.0)
        t1 = time.time()
        for r in pend:
            r.wait()
    with open(os.path.join(a.ctl, "DONE.tmp"), "w") as g:
        json.dump({"logs": len(seen), "units": len(pend), "secs": round(time.time() - t0, 1),
                   "tail_secs": round(time.time() - t1, 1)}, g)
    os.replace(os.path.join(a.ctl, "DONE.tmp"), os.path.join(a.ctl, "DONE"))



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work")
    ap.add_argument("--out")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--families", default="T1,T2,T3,T4")
    ap.add_argument("--kinds", default="hzn,rl")
    ap.add_argument("--limit", type=int, default=0, help="first N items of this shard")
    ap.add_argument("--reverse", action="store_true", help="run the shard's items in reverse order (second chain)")
    ap.add_argument("--tag", default="", help="output file prover_<shard><tag>.jsonl (e.g. r for a reverse chain)")
    ap.add_argument("--build-work", default="")
    ap.add_argument("--end-only", action="store_true", help="rl: end states only")
    ap.add_argument("--watch", default="", help="trainer-hook mode: rollout log root (serve)")
    ap.add_argument("--since", type=float, default=0.0)
    ap.add_argument("--ctl", default="")
    a = ap.parse_args()
    if a.watch:
        serve(a)
        return
    if a.build_work:
        build_work(a.build_work)
        return
    fams, kinds = set(a.families.split(",")), set(a.kinds.split(","))
    items = [json.loads(l) for l in open(a.work)]
    items = [x for x in items if ("all" in fams or x["family"] in fams) and x["kind"] in kinds
             and zlib.crc32(x["group"].encode()) % a.nshards == a.shard]
    items = order(items)
    if a.reverse:
        items = items[::-1]   # a second chain on the same shard from the far end; the two meet in the middle
    if a.limit:
        items = items[:a.limit]
    os.makedirs(a.out, exist_ok=True)
    outp = os.path.join(a.out, f"prover_{a.shard}{a.tag}.jsonl")
    done = set()
    for p in sorted(glob.glob(os.path.join(a.out, "prover_*.jsonl"))):   # every chain's output (prover_fit dedups by key)
        for l in open(p):
            try:
                o = json.loads(l)
                if "err" not in o:
                    done.add(o["key"])
            except json.JSONDecodeError:
                pass
    todo = [x for x in items if x["key"] not in done]
    print(f"[prover] shard {a.shard}/{a.nshards}{' reverse' if a.reverse else ''}: {len(items)} logs, "
          f"{len(done & {x['key'] for x in items})} done, {len(todo)} to run", flush=True)
    t0 = time.time()
    n = nskip = 0
    global _CLAIM_DIR
    _CLAIM_DIR = os.path.join(a.out, "claims")      # inherited by the forked workers
    os.makedirs(_CLAIM_DIR, exist_ok=True)
    with Pool(a.workers, initializer=_init, initargs=(load_fu(), not a.end_only)) as pool, open(outp, "a") as f:
        for o in pool.imap_unordered(_one_claimed, todo, chunksize=1):
            if "skip" in o:
                nskip += 1
                continue
            f.write(json.dumps(o) + "\n")
            f.flush()
            n += 1
            if n % 200 == 0:
                print(f"[prover] {n}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    print(f"[prover] shard {a.shard} done {n}, skipped {nskip} (claimed elsewhere) in {time.time() - t0:.0f}s", flush=True)


# Per-unit claims for the batch runner (12-10): any number of jobs may run the same units; a worker claims a unit when it
# starts it (O_EXCL file run/claims/<sha1(key)>), marks it <claim>.ok on a result, and skips a unit another job holds. A
# claim older than CLAIM_STALE_S without .ok (its job was preempted or timed out) is taken over. T1 unit wall max 1,562 s.
_CLAIM_DIR = None
CLAIM_STALE_S = 2400.0


def _claim(key: str) -> bool:
    p = os.path.join(_CLAIM_DIR, hashlib.sha1(key.encode()).hexdigest())
    if os.path.exists(p + ".ok"):
        return False
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{os.uname().nodename} {os.getpid()} {time.time():.0f}\n".encode())
        os.close(fd)
        return True
    except FileExistsError:
        try:
            if time.time() - os.path.getmtime(p) > CLAIM_STALE_S:
                os.utime(p)                       # stale: take it over
                return True
        except OSError:
            pass
        return False


def _one_claimed(item):
    if _CLAIM_DIR is None:
        return one(item)
    if not _claim(item["key"]):
        return {"skip": item["key"]}
    o = one(item)
    if "err" not in o:
        try:
            open(os.path.join(_CLAIM_DIR, hashlib.sha1(item["key"].encode()).hexdigest()) + ".ok", "w").close()
        except OSError:
            pass
    return o


if __name__ == "__main__":
    main()
