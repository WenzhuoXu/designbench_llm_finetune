"""imp1 reward readout (coordinator 12-16 22:45), read only.

Per learner decision of updates 1..N (rollouts_gpg/stepNNNNN/<uid>__s<k>.jsonl, the session logs op_end writes) the reward
is recomputed with the stage's own functions (dopt_rl.reward.get_reward(cell reward), Step built as harness_worker.op_step
builds it) on the episode restored from the log before and after the decision (Episode.from_log, resolve=False: no solver
call). lsv1 reads the local-search cache only: a row whose V needs a search that no cache holds is counted as missing and
no search is run (lsearch.requests_for is checked first). Cell = family | phase of the drawn start (pool_imp1c entry of
branch.from_episode / branch.at_decision). Update 4: session files written before the resume (19:10:26) belong to the
stopped run's lost rollout and are left out.
  python readout.py RUN POOL OUT.json [N_UPDATES]
"""
import collections, glob, json, os, sys, time
import numpy as np
from dopt.episode import Episode
from dopt.families import make_env
from dopt.replay import read_log
from dopt_rl import lsearch
from dopt_rl.reward import Step, get_reward, held_state

RUN, POOL, OUT = sys.argv[1:4]
NU = int(sys.argv[4]) if len(sys.argv) > 4 else 6
CELL_REWARD = {("T1pub", "improve"): "lsv1", ("T1pub", "repair"): "rs1k"}
RESUME_T = time.mktime(time.strptime("2026-12-16 19:10:26", "%Y-%m-%d %H:%M:%S"))
RUN_CACHE = os.environ["DOPT_LS_CACHE"]
SEEDS = [d for d in os.environ.get("DOPT_LS_SEED", "").split(os.pathsep) if d]

# pool entries by (episode id of the entry's log, upto)
POOLE = {}
hdr_cache = {}
for line in open(os.path.join(POOL, "pool.jsonl")):
    e = json.loads(line)
    if e["family_id"] != "T1pub":
        continue
    lp = os.path.join(POOL, e["log"])
    if lp not in hdr_cache:
        with open(lp) as f:
            hdr_cache[lp] = json.loads(f.readline())["episode_id"]
    POOLE[(hdr_cache[lp], int(e["upto"]))] = e

# update windows for the search classification: (previous progress record time, this one]
prog = {}
for line in open(os.path.join(RUN, "progress.jsonl")):
    r = json.loads(line)
    prog[int(r["step"])] = float(r["time"])
START_T = time.mktime(time.strptime("2026-12-16 14:19:30", "%Y-%m-%d %H:%M:%S"))


def where(path):
    """('seed:<dir>' | 'run' | None, record time)"""
    if os.path.exists(path):                 # the run cache first: a search the harness ran itself
        try:
            return "run", float(json.load(open(path)).get("time") or 0)
        except Exception:
            return "run", None
    for s in SEEDS:
        p = os.path.join(s, os.path.relpath(path, RUN_CACHE))
        if os.path.exists(p):
            return "seed:" + os.path.basename(os.path.dirname(os.path.dirname(p.rstrip("/")))), None
    return None, None


def params(design):
    if isinstance(design, dict) and "params" in design:
        return design["params"]
    return design if isinstance(design, dict) else {}


def edit_stats(recs_nodes, node_id):
    n = recs_nodes.get(node_id)
    if n is None or n.get("parent") is None or n["parent"] not in recs_nodes:
        return None
    a, b = params(recs_nodes[n["parent"]]["design"]), params(n["design"])
    ch = [k for k in b if k in a and a[k] != b[k]]
    rel = [abs(b[k] - a[k]) / abs(a[k]) for k in ch if isinstance(a[k], (int, float)) and a[k] != 0]
    return {"n": len(ch), "M": any("_M_" in k for k in ch), "rel": max(rel) if rel else None}


PH_MISMATCH = [0]
SRC = collections.Counter()
rows = []
sess = []
searches = collections.defaultdict(dict)   # update -> path -> (where, time)
missing = collections.Counter()
for u in range(1, NU + 1):
    d = os.path.join(RUN, "rollouts_gpg", f"step{u:05d}")
    for f in sorted(glob.glob(d + "/*.jsonl")):
        if u == 4 and os.path.getmtime(f) < RESUME_T:
            continue
        recs = [dict(r) for r in read_log(f)[0]]
        hdr = recs[0]
        br = hdr.get("branch") or {}
        e = POOLE.get((br.get("from_episode"), int(br.get("at_decision", -1))))
        fam = hdr.get("family")
        if fam != "T1pub":
            continue
        e = e or {"family": fam, "family_id": fam, "phase": None}
        dec_idx = [i for i, r in enumerate(recs) if r.get("type") == "decision"]
        at = int(br.get("at_decision", -1))       # this session's decisions: those after the restored prefix
        learner = [k for k in range(len(dec_idx)) if k >= at]
        if any((recs[dec_idx[k]].get("actor") or {}).get("actor_id") != "b1_learner" for k in learner):
            continue
        if not learner:
            continue
        nodes = {}
        for r in recs:
            if r.get("type") in ("supplied", "decision") and isinstance(r.get("node"), dict):
                nodes[r["node"]["id"]] = r["node"]
        u0 = learner[0]
        env = make_env(e["family"])
        meta = hdr.get("actor")
        ep0, _ = Episode.from_log(recs, env, upto=u0, resolve=False, branch=True, actor=meta, method="b1")
        ph = "improve" if ep0.incumbent() is not None else "repair"   # harness op_end phase_end rule
        if e["phase"] is not None and e["phase"] != ph:
            PH_MISMATCH[0] += 1
        cell = ("T1pub", e["phase"] or ph)
        SRC[(cell, "pool" if e["phase"] else "learner")] += 1
        rf = get_reward(CELL_REWARD[cell])
        state0, start_calls = held_state(ep0), int(ep0.calls)
        window = max(1, min(2, int(ep0.B - ep0.calls)))
        rs = []
        uid, sk = os.path.basename(f)[:-6].split("__s")
        for j, k in enumerate(learner):
            epb, _ = Episode.from_log(recs, make_env(e["family"]), upto=k, resolve=False, branch=True, actor=meta, method="b1")
            epa, _ = Episode.from_log(recs, make_env(e["family"]), upto=k + 1, resolve=False, branch=True, actor=meta, method="b1")
            o = recs[dec_idx[k]].get("outcome") or {}
            nb, na = epb.incumbent(), epa.incumbent()
            row = {"u": u, "cell": "|".join(cell), "uid": uid, "s": int(sk), "j": j, "kind": o.get("kind"),
                   "action": (o.get("action_text") or "")[:80]}
            if cell[1] == "improve":
                req = lsearch.requests_for(epa, nb, na)
                d0 = lsearch.first_feasible(epa)
                crn = f"{epa.problem['problem_id']}|{d0.key}" if d0 is not None else None
                need = [n for n in (nb, na) if n is not None and d0 is not None and n.key != d0.key]
                for n in ([d0] + need if need else []):    # V reads L(d0) only for a node other than d0
                    if True:
                        p = lsearch.cache_path(RUN_CACHE, epa.env, epa.problem, n.key, crn)
                        if p not in searches[u]:
                            searches[u][p] = where(p)
                if req:
                    missing[u] += 1
                    row["r"] = None
                    rows.append(row)
                    rs.append(None)
                    continue
                row["Vb"] = lsearch.V(epa, nb) if nb is not None else 0.0
                row["Va"] = lsearch.V(epa, na) if na is not None else 0.0
            x = Step(before=held_state(epb), after=held_state(epa), start=state0, kind=o.get("kind"),
                     direction=epa.direction, scale=float("nan"), phase0=cell[1],
                     c_before=int(epb.calls - start_calls), c_after=int(epa.calls - start_calls), window=window,
                     last=(j == len(learner) - 1), outcome=o, ep=epa, node_before=nb, node_after=na,
                     calls_before=int(epb.calls), calls_after=int(epa.calls))
            r, uu = rf(x)
            row["r"], row["uval"] = float(r), float(uu)
            es = edit_stats(nodes, o.get("node")) if o.get("kind") == "solve" else None
            row["edit"] = es
            rows.append(row)
            rs.append(float(r))
        sess.append({"u": u, "cell": "|".join(cell), "uid": uid, "s": int(sk), "R": None if None in rs else sum(rs),
                     "n": len(rs)})


def q(xs):
    return [float(v) for v in np.percentile(xs, [25, 50, 75])] if xs else None


out = {"tables": {}, "missing_rows": dict(missing), "phase_mismatch": PH_MISMATCH[0],
       "sessions_by_source": {f"{c[0]}|{c[1]}|{k}": v for (c, k), v in SRC.items()}}
for cell in ("T1pub|improve", "T1pub|repair"):
    t = []
    for u in range(1, NU + 1):
        R = [r for r in rows if r["u"] == u and r["cell"] == cell]
        ok = [r for r in R if r.get("r") is not None]
        rv = [r["r"] for r in ok]
        pos = [r for r in ok if r["r"] > 0]

        def shares(S):
            n = len(S)
            ed = [r.get("edit") for r in S]
            if not n:
                return {"n": 0}
            rel = [x["rel"] for x in ed if x and x["rel"] is not None]
            return {"n": n, "M": sum(1 for x in ed if x and x["M"]) / n, "multi": sum(1 for x in ed if x and x["n"] >= 2) / n,
                    "no_edit": sum(1 for x in ed if not x or x["n"] == 0) / n,
                    "med_rel_largest": float(np.median(rel)) if rel else None}
        G = collections.defaultdict(list)
        for s in sess:
            if s["u"] == u and s["cell"] == cell:
                G[s["uid"]].append(s["R"])
        full = [v for v in G.values() if len(v) == 4 and None not in v]
        ident = sum(1 for v in full if max(v) - min(v) < 1e-12)
        row = {"u": u, "rows": len(R), "rows_scored": len(ok),
               "nonzero": (sum(1 for x in rv if x != 0) / len(rv)) if rv else None,
               "mean": float(np.mean(rv)) if rv else None, "q": q(rv),
               "invalid": sum(1 for r in ok if r.get("uval", 0) < 0) / len(ok) if ok else None,
               "pos": shares(pos), "all": shares(ok),
               "groups4": len(full), "groups_identical": ident, "groups_all": len(G)}
        if cell == "T1pub|improve":
            vv = [r for r in ok if "Va" in r]
            row["V_up"] = sum(1 for r in vv if r["Va"] > r["Vb"]) / len(vv) if vv else None
            S = searches[u]
            lo = prog.get(u - 1, START_T)
            hi = prog.get(u, 1e18)
            c = collections.Counter()
            for p, (w, tm) in S.items():
                if w is None:
                    c["missing"] += 1
                elif w.startswith("seed:"):
                    c[w] += 1
                elif tm is not None and tm <= lo:
                    c["run_cache_before"] += 1
                elif tm is not None and tm <= hi:
                    c["run_this_update"] += 1
                else:
                    c["run_after_rollout"] += 1
            row["searches"] = {"distinct": len(S), **dict(c)}
        t.append(row)
    out["tables"][cell] = t
json.dump(out, open(OUT + ".tmp", "w"), indent=1)
os.replace(OUT + ".tmp", OUT)
json.dump(rows, open(OUT.replace(".json", "_rows.json"), "w"))
print("done", len(rows), "rows", dict(missing))
