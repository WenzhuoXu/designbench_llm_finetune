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
from collections import defaultdict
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
R9 = "/project/community/wxu2/dopt_b1_9b"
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


def prover_value(recs, env, tr_state, upto: int, start_key: str, ks=None, start_id=None, max_calls=None):
    """Greedy continuations k in ks (default 0..K-1) from the state after `upto` decisions of `recs`, started at node
    start_id (greedy_from); tr_state = Tracker at that state. The trainer hook splits one state into per-seed work units
    (ks = [k]) and merges them by k."""
    ks = list(range(K)) if ks is None else [int(k) for k in ks]
    c0, B = tr_state.calls, tr_state.B
    n = max(0, min(int(max_calls or MAX_CALLS), B - c0))     # cap4v: calls per family (T1 20 with 4 seeds)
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
            pv = prover_value(recs, env, tr_e, upto, item["group"], item.get("seeds"), _start_node(decs, a0, upto),
                              item.get("max_calls"))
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

# ── cap4v: one update's prover units served from a shared directory (trainer node + companion CPU jobs) ──────────────────
#   <run>/prover/step<NNNNN>/ctl/START.json   {"log_dir", "since", "seeds": {family: [K, calls]}, "step"} (ProverHook.start)
#                          ctl/expected.jsonl the update's sessions {"path", "group"} (ProverHook.finish, generation over)
#                          ctl/CLOSED         written by the hook at the end of its wait: every server stops at once
#                          alive/<host>_<pid> heartbeat of each server (touched every second by its main loop)
#                          claims/<key>       "<host>_<pid> <time>": the unit is RUNNING on that server ("<log>#k<k>")
#                          out/<host>_<pid>.jsonl  one line per finished unit (each server writes its own file)
#   cap5fv adds  ctl/START.json "finisher_cells", "n_sib" (t3t4fc: "finisher_modules", "class_keys" in place of cap5fv's budget
#                "finisher_cfg")
#                ctl/expected.jsonl lines {"path", "group", "greedy": bool, "fin": bool}
#                plans/<log base>.json   hand-off plan of a finisher-cell session (t3t4fc: dopt_vm/handoff_fc.py plan_group + "units")
#                work/<sha>.json         finisher payload (t3t4fc: dopt_vm/finisher_unit.py); unit key fin#<family>#<sha>, result
#                                        line {"key", "mode": "finisher", "complete", "value", "resolution", "design", ...}
#   A server claims a unit only when one of its worker processes is free, so a claim always names a unit in progress. A unit
#   runs once; the trainer node's tail server (--takeover) re-runs a claimed unit without a result only when the claiming
#   server's heartbeat is older than HB_STALE_S (that server was preempted or killed).
HB_STALE_S = 60.0


def _host_tag():
    import socket
    return f"{socket.gethostname().split('.')[0]}_{os.getpid()}"


def _family(path):
    with open(path, encoding="utf-8") as f:
        return str(json.loads(f.readline())["family"])[:2]


def _fam_phase0(path):
    """(family, phase0) from the session log header; phase0 None for a log written without it (before the 6-call amendment)."""
    with open(path, encoding="utf-8") as f:
        h = json.loads(f.readline())
    return str(h["family"])[:2], (h.get("actor") or {}).get("phase0")


def _claim(cdir, key, tag) -> bool:
    try:
        fd = os.open(os.path.join(cdir, key), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    os.write(fd, f"{tag} {time.time():.1f}\n".encode())
    os.close(fd)
    return True


def _claim_owner(cdir, key):
    try:
        with open(os.path.join(cdir, key)) as f:
            return f.read().split()[0]
    except (OSError, IndexError):
        return None


def _results(odir) -> set:
    keys = set()
    for fp in glob.glob(os.path.join(odir, "*.jsonl")):
        with open(fp, encoding="utf-8") as f:
            for line in f:
                try:
                    o = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "err" not in o and o.get("key"):
                    keys.add(o["key"])
    return keys


def _load_recs(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def _atomic_json(path, obj):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def fin_plan_group(members, pdir, wdir, modules=None, class_keys=None):
    """t3t4fc (from cap5fv's): hand-off plans of one group's finisher-cell sessions (members {log base: path}, all of one
    start) and their finisher units, start designs first. The plan is dopt_vm/handoff_fc.py plan_group (H-FeasClass,
    dopt_vm/handoff_feasclass.py; class key per family: class_keys {family: "module:function"}, default
    handoff_feasclass.CLASS_KEYS), the units dopt_vm/finisher_unit.py (finisher per family: modules {family:
    "module:function"}, default finisher_unit.FINISHERS; no budget exists). A plan already on disk (another server) is read,
    not made again; plan_group raising gives every session of the group {"error"} (unvalued). Payloads are written before
    the plan file that names them."""
    from dopt_vm.finisher_unit import make_payload, unit_key, write_payload
    plans = {}
    for b in members:
        pp = os.path.join(pdir, b + ".json")
        if os.path.exists(pp):
            try:
                plans[b] = json.load(open(pp, encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
    if len(plans) < len(members):
        todo = {b: p for b, p in members.items() if b not in plans}
        try:
            # the whole group is planned at once (one representative per class per group, amendment 3): members already
            # planned on disk are re-read as records too
            recs = {b: _load_recs(p) for b, p in members.items()}
            h = recs[next(iter(recs))][0]
            fam, prob = str(h["family"])[:2], h["problem"]
            from dopt_vm import handoff_fc
            made = handoff_fc.plan_group(recs, fam, handoff_fc.class_key_for(fam, class_keys))
            for b in todo:
                pl = made.get(b) if isinstance(made, dict) else None
                if not isinstance(pl, dict) or not isinstance(pl.get("designs"), list):
                    pl = {"error": "plan_group returned no plan with a design list for this session"}
                if "error" not in pl:
                    units = {}
                    for d in pl["designs"]:
                        py = make_payload(fam, prob["problem_id"], d["key"], d["design"], members[b], modules)
                        write_payload(wdir, py)
                        units[d["key"]] = unit_key(fam, py["sha"])
                    pl["units"] = units
                pl.update({"family": fam, "problem_id": prob["problem_id"], "log": members[b]})
                plans[b] = pl
        except Exception as e:  # noqa: BLE001  a failed plan leaves the group unvalued, never a stopped server
            for b in todo:
                plans[b] = {"error": f"{e!r}"[:400], "log": members[b]}
        for b in todo:
            pp = os.path.join(pdir, b + ".json")
            if not os.path.exists(pp):
                _atomic_json(pp, plans[b])
    out, have = [], set()
    for role in ("start", "step"):
        for b in sorted(plans):
            pl = plans[b]
            if "error" in pl:
                continue
            for d in pl["designs"]:
                if (d.get("role") == "start") != (role == "start"):
                    continue
                k = pl["units"][d["key"]]
                if k not in have:
                    have.add(k)
                    out.append({"key": k, "mode": "finisher", "work_path": os.path.join(wdir, k.split("#", 2)[2] + ".json")})
    return out


def serve_dir(sdir, workers, takeover=False):
    """Serve one update directory until ctl/CLOSED (or, without --takeover, until every expected unit has been claimed and
    this server's own units are done). At most `workers` units in flight; a unit is claimed when it is submitted.
    cap5fv: sessions of START.json "finisher_cells" get finisher units (fin#<family>#<sha>, dopt_vm/finisher.py) from the
    hand-off plans of their group (fin_plan_group), planned once all n_sib siblings of the group are complete (or when
    expected.jsonl names them), all units of one group queued together, its start designs first; greedy units as cap4v.
    t3t4fc (amendment 14): every finisher unit runs in a process of its own (fork), not in the pool, and the server watches
    it: a process that ends without sending its result line gets a line {"complete": False, "stop": "worker ended without a
    result (exit code N)"} written by this server, so no unit of a live server stays without an end state. A unit of a
    server that died is re-run by the tail server (--takeover, heartbeat older than HB_STALE_S) as before."""
    import multiprocessing as mp
    from dopt_vm.finisher_unit import incomplete, run_unit
    ctl, cdir, odir, adir = (os.path.join(sdir, x) for x in ("ctl", "claims", "out", "alive"))
    wdir, pdir = os.path.join(sdir, "work"), os.path.join(sdir, "plans")
    for d in (cdir, odir, adir, wdir, pdir):
        os.makedirs(d, exist_ok=True)
    cfg = json.load(open(os.path.join(ctl, "START.json")))
    seeds = {str(k): (int(v[0]), int(v[1])) for k, v in cfg["seeds"].items()}
    sel = set(cfg["cells"]) if "cells" in cfg else None   # 6-call amendment: cells with alpha_mu > 0 (absent: every cell)
    fcells = set(cfg.get("finisher_cells") or [])        # cap5fv
    fmods = dict(cfg.get("finisher_modules") or {})       # t3t4fc: {family: "module:function"} (default finisher_unit.FINISHERS)
    fkeys = dict(cfg.get("class_keys") or {})             # t3t4fc: {family: "module:function"} (default CLASS_KEYS)
    nsib = int(cfg.get("n_sib", 4))
    fctx = mp.get_context("fork")
    fprocs = {}                                           # key -> (Process, parent end of its pipe)

    def _fin_child(u, conn):
        try:
            conn.send(run_unit(u))
        finally:
            conn.close()

    def _fin_start(u):
        rd, wr = fctx.Pipe(duplex=False)
        p = fctx.Process(target=_fin_child, args=(u, wr), daemon=True)
        p.start()
        wr.close()
        fprocs[u["key"]] = (p, rd)

    def _fin_poll():
        for key in list(fprocs):
            p, rd = fprocs[key]
            res = None
            try:
                if rd.poll():
                    res = rd.recv()
            except (EOFError, OSError):
                res = None
            if res is None and p.is_alive():
                continue
            if res is None:
                p.join(timeout=1.0)
                res = incomplete(key, f"worker ended without a result (exit code {p.exitcode})")
            else:
                p.join(timeout=5.0)
            rd.close()
            fprocs.pop(key)
            put(res)
    fgroups, fplanned = defaultdict(dict), set()
    log_dir, since = cfg["log_dir"], float(cfg.get("since", 0.0))
    tag = _host_tag()
    hb = os.path.join(adir, tag)
    pool = Pool(workers, initializer=_init, initargs=(load_fu(), False))
    f = open(os.path.join(odir, tag + ".jsonl"), "a")

    def put(o):
        f.write(json.dumps(o) + "\n")
        f.flush()

    seen, queue, inflight = set(), [], {}
    expected, t_scan, t_take, closed = None, 0.0, 0.0, False
    try:
        while True:
            open(hb, "a").close()
            os.utime(hb, None)
            if os.path.exists(os.path.join(ctl, "CLOSED")):
                closed = True
                break
            if expected is None and os.path.exists(os.path.join(ctl, "expected.jsonl")):
                expected = [json.loads(l) for l in open(os.path.join(ctl, "expected.jsonl")) if l.strip()]
                t_scan = 0.0                               # scan the named sessions at once
            if time.time() - t_scan > 2.0:                 # new finished session logs -> units
                t_scan = time.time()
                if expected is not None:
                    flags = {x["path"]: (bool(x.get("greedy", True)), bool(x.get("fin", False))) for x in expected}
                    cands = list(flags)
                else:
                    flags = None
                    cands = [q for q in glob.glob(os.path.join(log_dir, "*.jsonl"))
                             if q not in seen and os.path.getmtime(q) >= since and _complete(q)]
                for q in cands:
                    if q in seen:
                        continue
                    try:
                        fam, ph0 = _fam_phase0(q)
                    except Exception:  # noqa: BLE001  not readable yet: next scan
                        continue
                    if flags is not None:
                        gr, fi = flags[q]
                    else:
                        if (sel is not None or fcells) and ph0 is None:
                            continue                    # no phase0 in the header: deferred until expected.jsonl names it
                        gr = sel is None or f"{fam}|{ph0}" in sel     # a cell without alpha_mu > 0: no greedy units
                        fi = f"{fam}|{ph0}" in fcells
                    seen.add(q)
                    b = os.path.basename(q)
                    if fi:
                        fgroups[b.rsplit("__s", 1)[0]][b[:-len(".jsonl")]] = q
                    if not gr:
                        continue
                    K, n = seeds.get(fam, (K_DEFAULT, MAX_CALLS))
                    for k in range(K):
                        queue.append({"key": f"{b}#k{k}", "path": q, "kind": "rl", "group": b.rsplit("__s", 1)[0],
                                      "seeds": [k], "max_calls": n})
                for g in sorted(fgroups):                  # cap5fv: a group's units together, once the group is complete
                    if g in fplanned or (len(fgroups[g]) < nsib and expected is None):
                        continue
                    fplanned.add(g)
                    queue.extend(fin_plan_group(dict(fgroups[g]), pdir, wdir, fmods, fkeys))
            for key in [k for k, r in inflight.items() if r.ready()]:
                inflight.pop(key)
            _fin_poll()                                    # t3t4fc: finisher processes that ended (result or not)
            # takeover (trainer node's tail server): claims of servers whose heartbeat stopped go back to the queue
            if takeover and expected is not None and time.time() - t_take > 10.0:
                t_take = time.time()
                done = _results(odir)
                beats = {os.path.basename(p): os.path.getmtime(p) for p in glob.glob(os.path.join(adir, "*"))}
                for c in os.listdir(cdir):
                    if c in done or c in inflight or c in fprocs:
                        continue
                    own = _claim_owner(cdir, c)
                    if own and own != tag and time.time() - beats.get(own, 0.0) > HB_STALE_S:
                        try:
                            os.remove(os.path.join(cdir, c))       # released: claimed again below like any queued unit
                        except FileNotFoundError:
                            pass
                        if c.startswith("fin#"):                   # cap5fv: a finisher unit re-runs from its payload
                            _, _fam, sha_ = c.split("#", 2)
                            wp = os.path.join(wdir, sha_ + ".json")
                            if os.path.exists(wp):
                                queue.append({"key": c, "mode": "finisher", "work_path": wp})
                            else:                                  # t3t4fc: never a unit without an end state
                                put(incomplete(c, "payload missing at takeover"))
                            continue
                        p_, _, k_ = c.rpartition("#k")
                        q = next((x["path"] for x in expected if os.path.basename(x["path"]) == p_), None)
                        if q is not None:
                            K, n = seeds.get(_family(q), (K_DEFAULT, MAX_CALLS))
                            queue.append({"key": c, "path": q, "kind": "rl", "group": p_.rsplit("__s", 1)[0],
                                          "seeds": [int(k_)], "max_calls": n})
            while len(inflight) + len(fprocs) < workers and queue:
                u = queue.pop(0)
                if _claim(cdir, u["key"], tag):
                    if u.get("mode") == "finisher":
                        _fin_start(u)                      # t3t4fc: a process per finisher unit, watched by _fin_poll
                    else:
                        inflight[u["key"]] = pool.apply_async(one, (u,), callback=put)
            if expected is not None and not takeover and not queue and not inflight and not fprocs:
                break
            time.sleep(0.5)
    finally:
        for key, (p_, rd_) in list(fprocs.items()):       # CLOSED: units still running are dropped (as cap5fv)
            if p_.is_alive():
                p_.terminate()
            p_.join(timeout=5.0)
            rd_.close()
        if closed:
            pool.terminate()
        else:
            pool.close()
            pool.join()
        f.close()
        try:
            os.remove(hb)
        except OSError:
            pass
    return closed


K_DEFAULT = K


def companion(root, workers, idle_h=3.0):
    """Companion CPU job: serves the newest open update directory under <run>/prover (START.json present, CLOSED absent),
    then waits for the next; ends when <run>/DONE exists or no update directory opened for idle_h hours. Restart-safe
    (a killed companion's heartbeat stops; the trainer node's tail server re-runs its claimed units)."""
    run = os.path.dirname(root.rstrip("/"))
    last = time.time()
    served = set()
    while not os.path.exists(os.path.join(run, "DONE")):
        open_ = [d for d in glob.glob(os.path.join(root, "step*"))
                 if d not in served and os.path.exists(os.path.join(d, "ctl", "START.json"))
                 and not os.path.exists(os.path.join(d, "ctl", "CLOSED"))]
        if open_:
            sd = max(open_)
            print(f"[companion] serving {sd}", flush=True)
            serve_dir(sd, workers, takeover=False)        # a fresh pool per directory; units in flight at CLOSED are dropped
            served.add(sd)
            last = time.time()
            continue
        if time.time() - last > idle_h * 3600:
            print("[companion] idle; exiting", flush=True)
            return
        time.sleep(10.0)
    print("[companion] run DONE; exiting", flush=True)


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
    ap.add_argument("--build-work", default="")
    ap.add_argument("--end-only", action="store_true", help="rl: end states only")
    ap.add_argument("--serve-dir", default="", help="cap4v: one update directory <run>/prover/step<NNNNN>")
    ap.add_argument("--takeover", action="store_true", help="cap4v: re-run stale claims (the trainer node's tail server)")
    ap.add_argument("--companion", default="", help="cap4v: <run>/prover; serve every update directory as it opens")
    a = ap.parse_args()
    if a.serve_dir:
        serve_dir(a.serve_dir, a.workers, takeover=a.takeover)
        return
    if a.companion:
        companion(a.companion, a.workers)
        return
    if a.build_work:
        build_work(a.build_work)
        return
    fams, kinds = set(a.families.split(",")), set(a.kinds.split(","))
    items = [json.loads(l) for l in open(a.work)]
    items = [x for x in items if ("all" in fams or x["family"] in fams) and x["kind"] in kinds
             and zlib.crc32(x["group"].encode()) % a.nshards == a.shard]
    items = order(items)
    if a.limit:
        items = items[:a.limit]
    os.makedirs(a.out, exist_ok=True)
    outp = os.path.join(a.out, f"prover_{a.shard}.jsonl")
    done = set()
    if os.path.exists(outp):
        for l in open(outp):
            try:
                o = json.loads(l)
                if "err" not in o:
                    done.add(o["key"])
            except json.JSONDecodeError:
                pass
    todo = [x for x in items if x["key"] not in done]
    print(f"[prover] shard {a.shard}/{a.nshards}: {len(items)} logs, {len(done)} done, {len(todo)} to run", flush=True)
    t0 = time.time()
    n = 0
    with Pool(a.workers, initializer=_init, initargs=(load_fu(), not a.end_only)) as pool, open(outp, "a") as f:
        for o in pool.imap_unordered(one, todo, chunksize=1):
            f.write(json.dumps(o) + "\n")
            f.flush()
            n += 1
            if n % 200 == 0:
                print(f"[prover] {n}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    print(f"[prover] shard {a.shard} done {n} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
