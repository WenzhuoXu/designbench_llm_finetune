"""Class-entry index over the stored 9B train-problem logs, T3 and T4 (coordinator build order 12-12, item 4;
attack_t3t4_discrete_stage_r2_20261212.md amendments 1 and 7). CPU job, bundle python, PYTHONPATH = harness : impl_t3t4fc.
The hand-off replay is dopt_vm/handoff_feasclass.py `replay`, the function of training and of the held-out scorer; it needs
no solver call. The only solver calls of this job are the replay verification of the pool episodes (dopt.replay.verify, the
rule pool.py used when it built the pool), which gives each episode's verified span.

A window that ends with the model's stop decision before its sixth call is usable (the logged policy stopped: no entry).
Windows. For every improve state with at least six calls remaining (state = after `start` decisions; improve = the tree
holds a feasible design, the harness incumbent, as pool.py and agent_loop.py classify it), the window is the logged
continuation from that state up to and including the decision that uses the sixth charged call.
  pool  pool_r3h_9b/episodes/*__cs3_qwen35_9b_merged__s*.jsonl (logged policy cs3): every state t >= 1 (the pool's
        prefixes start at upto 1); `pool_entry` marks the states that are pool.jsonl prefixes; `verified` = the whole window
        lies inside the replay-verified span (decisions before the first mismatch t_cut).
  hzn   hzn1 / hzn2 run/A and run/B/*.jsonl (continuations from pool starts; logged policy = the header's actor checkpoint,
        merged_run3): every state t >= at.
  rl    <R9>/<stage>/rollouts_gpg/step*/*.jsonl (logged policy = the stage's learner at that step): the session itself
        (state = header branch.at_decision; the window is the session's own decisions; complete only when the session made
        six charged calls, i.e. 6-call sessions).
Per window and class key (T3: handoff_feasclass.key_t3; T4: both readings of the draft's B.1, key_t4_discrete (sheets +
rotations) and key_t4_discrete_layout (+ exact layout), neither adopted): the class activations inside the window
(handoff_feasclass replay with the session start at the window start), each with
  new     first entry into a class with no earlier raw-feasible design in the tree (supplied or model-produced) (else a return),
  route   edit (feasible discrete edit) | repair (infeasible discrete edit in the window, then a feasible repair) |
          switch (parent switch: the class came from choosing a parent in a class already held or set before the window),
  from_none  the window started with no raw-feasible design held (h0 None), so this activation is the first hand-off.
Disjoint tiling (the S_fit slice rule of amendment 7, written out): per pool / hzn log, the first window starts at the first
improve state with >= 6 calls remaining (pool: a pool prefix, inside the verified span); each next window starts at the state
right after the previous window's last decision, when that state is again improve with >= 6 calls remaining; windows so
chosen carry disjoint = True. Every rl session is its own window (disjoint = True).

  python -m dopt_vm.class_entry_index --r9 <R9> --out <dir> [--workers 32] [--stages cap1,...] [--families T3,T4]
  -> <dir>/windows.jsonl (one line per window), <dir>/summary.json, <dir>/summary.md
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from collections import defaultdict
from multiprocessing import Pool
from typing import Dict, List, Optional

from dopt_vm import handoff_feasclass as hfc

K = 6
KEYS = {"T3": {"T3": hfc.key_t3},
        "T4": {"T4_sheets_rot": hfc.key_t4_discrete, "T4_sheets_rot_layout": hfc.key_t4_discrete_layout}}
RL_STAGES = ("run1", "run2", "run2k", "cap1", "cap2", "cap3", "cap4v", "cap5fv", "cap5fv2")
ROUTES = ("edit", "repair", "switch")


def _feas(res: Optional[dict]) -> bool:
    res = res or {}
    return bool(res.get("feasible")) and res.get("objective") is not None and res.get("failure") is None


def _load(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _states(recs: List[dict]):
    """Per state t = 0..D: (calls used, improve?)."""
    decs = [r for r in recs if r.get("type") == "decision"]
    feas = any(_feas(r["node"].get("result")) for r in recs if r.get("type") == "supplied")
    B = int(recs[0].get("budget_B") or (recs[0].get("problem") or {}).get("budget_B") or 40)
    out, calls = [(0, feas)], 0
    for r in decs:
        o = r.get("outcome") or {}
        if o.get("charged"):
            calls = min(calls + 1, B)
        nd = r.get("node")
        if nd is not None and o.get("kind") in ("solve", "archive", "divergence") and _feas(nd.get("result")):
            feas = True
        out.append((calls, feas))
    return out, decs, B


def _window_end(decs: List[dict], start: int) -> tuple:
    """(index of the last decision of the window, charged calls in it, the window ends with the model's stop decision)."""
    n, t_end, stop = 0, start - 1, False
    for t in range(start, len(decs)):
        o = decs[t].get("outcome") or {}
        if o.get("charged"):
            n += 1
        t_end = t
        if o.get("kind") == "stop":
            stop = True
            break
        if n >= K:
            break
    return t_end, n, stop


def _entries(recs: List[dict], fam: str, start: int, t_end: int) -> Dict[str, dict]:
    out = {}
    for kn, kf in KEYS[fam].items():
        rp = hfc.replay(recs, kf, start=start)
        acts = [a for a in rp["activations"] if a["t"] <= t_end]
        ce = rp["c"][t_end - start + 1] if t_end >= start else rp["c0"]
        out[kn] = {"c0_missing": rp["h0"] is None,
                   "acts": [{"q": a["t"] - start, "call": a["call"] - rp["calls_start"], "route": a["route"],
                             "new": a["new"], "from_none": a["prev_cls"] is None,
                             "paid_q": a["paid_t"] - start} for a in acts],
                   "end_changed": ce != rp["c0"] and ce is not None}
    return out


def _verified_span(recs: List[dict]) -> int:
    """pool.py's rule: decisions 0..t_cut-1 replay exactly (dopt.replay.verify, every call re-solved)."""
    from dopt.families import make_env
    from dopt.replay import verify
    rep = verify(recs, make_env, None)
    n_dec = sum(1 for r in recs if r.get("type") == "decision")
    ts = [e["t"] for e in rep["errors"] if e["t"] is not None]
    return min(ts) if ts else n_dec


def one(item: dict) -> dict:
    t0 = time.time()
    path, src = item["path"], item["src"]
    try:
        with open(path, encoding="utf-8") as f:
            h = json.loads(f.readline())
        fam = str(h.get("family"))[:2]
        if fam not in item["families"]:
            return {"path": path, "skip": "family"}
        ph0 = (h.get("actor") or {}).get("phase0")
        if src == "rl" and ph0 is not None and ph0 != "improve":
            return {"path": path, "skip": "repair session"}
        if h.get("split") not in (None, "train"):
            return {"path": path, "skip": "not a train problem"}
        pol = item["policy"]
        if src == "hzn":                                   # hzn runs: the policy named in the header
            a_ = h.get("actor") or {}
            pol = "hzn:" + os.path.basename(str(a_.get("checkpoint") or a_.get("actor_id") or "?").split(" ")[0])
        recs = _load(path)
        st, decs, B = _states(recs)
        at = int((h.get("branch") or {}).get("at_decision") or 0)
        pid = (h.get("problem") or {}).get("problem_id")
        base = {"src": src, "policy": pol, "step": item.get("step"), "family": fam, "problem_id": pid,
                "log": path, "episode": h.get("episode_id")}
        wins = []
        if src == "rl":
            calls0, imp = st[at]
            if not imp or B - calls0 < K:
                return {"path": path, "skip": "not an improve state with >= 6 calls", "fam": fam}
            t_end, n, stp = _window_end(decs, at)
            wins.append(dict(base, start=at, calls0=calls0, remaining0=B - calls0, n_charged=n, complete=n >= K, stopped=stp,
                             verified=None, pool_entry=None, disjoint=True, keys=_entries(recs, fam, at, t_end)))
        else:
            if src == "pool":
                t_cut = _verified_span(recs)
                uptos = set(item.get("uptos") or [])
                lo = 1
            else:
                t_cut, uptos, lo = None, None, at
            nxt = None
            for t in range(lo, len(decs)):
                calls0, imp = st[t]
                if not imp or B - calls0 < K:
                    continue
                t_end, n, stp = _window_end(decs, t)
                ver = None if t_cut is None else bool(t_end < t_cut)
                pe = None if uptos is None else (t in uptos)
                dis = False
                if nxt is None or t >= nxt:
                    if (src == "hzn" or (pe and ver)) and (n >= K or stp):
                        dis, nxt = True, t_end + 1
                wins.append(dict(base, start=t, calls0=calls0, remaining0=B - calls0, n_charged=n, complete=n >= K, stopped=stp,
                                 verified=ver, pool_entry=pe, disjoint=dis, keys=_entries(recs, fam, t, t_end)))
        return {"path": path, "fam": fam, "windows": wins, "secs": round(time.time() - t0, 2)}
    except Exception as e:  # noqa: BLE001
        return {"path": path, "err": f"{type(e).__name__}: {str(e)[:300]}"}


def items(r9: str, stages, families) -> List[dict]:
    out = []
    pool_dir = os.path.join(r9, "pool_r3h_9b")
    up = defaultdict(list)
    with open(os.path.join(pool_dir, "pool.jsonl"), encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            if e.get("source") == "base":
                up[os.path.join(pool_dir, e["log"])].append(int(e["upto"]))
    for p in sorted(glob.glob(os.path.join(pool_dir, "episodes", "*__cs3_qwen35_9b_merged__s*.jsonl"))):
        out.append({"path": p, "src": "pool", "policy": "cs3", "uptos": sorted(up.get(p, [])), "families": families})
    for hz in ("hzn1", "hzn2"):
        for p in sorted(glob.glob(os.path.join(r9, hz, "run", "[AB]", "*.jsonl"))):
            out.append({"path": p, "src": "hzn", "policy": "cs3", "families": families})
    for stg in stages:
        for sd in sorted(glob.glob(os.path.join(r9, stg, "rollouts_gpg", "step*"))):
            s = int(os.path.basename(sd)[4:])
            for p in sorted(glob.glob(os.path.join(sd, "*.jsonl"))):
                out.append({"path": p, "src": "rl", "policy": stg, "step": s, "families": families})
    return out


def summarize(wins: List[dict]) -> dict:
    """Per (family, key, src, policy): windows, complete / verified, share with an entry, routes, rates."""
    agg = defaultdict(lambda: defaultdict(float))
    probs = defaultdict(lambda: defaultdict(set))       # distinct problems per group: usable, with a new class, per route
    for w in wins:
        for kn, e in w["keys"].items():
            g = agg[(w["family"], kn, w["src"], w["policy"])]
            g["windows"] += 1
            usable = (w["complete"] or w["stopped"]) and (w["verified"] is not False)
            if not usable:
                g["windows_incomplete_or_unverified"] += 1
                continue
            g["windows_usable"] += 1
            P = probs[(w["family"], kn, w["src"], w["policy"])]
            P["usable"].add(w["problem_id"])
            g["pool_entry"] += int(bool(w.get("pool_entry")))
            g["stopped_before_6"] += int(w["stopped"] and not w["complete"])
            g["c0_missing"] += int(e["c0_missing"])
            acts = e["acts"]
            new = [a for a in acts if a["new"] and not a["from_none"]]
            g["with_activation"] += int(any(not a["from_none"] for a in acts))
            g["with_new_class"] += int(bool(new))
            g["with_first_handoff"] += int(any(a["from_none"] for a in acts))
            g["end_class_changed"] += int(e["end_changed"])
            if new:
                g["first_new_route_" + new[0]["route"]] += 1
                P["with_new_class"].add(w["problem_id"])
                P["route_" + new[0]["route"]].add(w["problem_id"])
            for a in acts:
                tag = "first_handoff" if a["from_none"] else ("new" if a["new"] else "return")
                g[f"act_{tag}_{a['route']}"] += 1
            if w["disjoint"]:
                g["disjoint_windows"] += 1
                g["disjoint_calls"] += w["n_charged"]
                g["disjoint_new"] += len(new)
                g["disjoint_activations"] += sum(1 for a in acts if not a["from_none"])
                g["disjoint_end_changed"] += int(e["end_changed"])
                g["disjoint_with_new"] += int(bool(new))
    out = []
    for (fam, kn, src, pol), g in sorted(agg.items()):
        d = {"family": fam, "key": kn, "src": src, "policy": pol, **{k: int(v) for k, v in g.items()}}
        d.update({"problems_" + k: len(v) for k, v in probs[(fam, kn, src, pol)].items()})
        u = max(1, d.get("windows_usable", 0))
        d["share_with_new_class"] = d.get("with_new_class", 0) / u
        d["share_with_activation"] = d.get("with_activation", 0) / u
        c = d.get("disjoint_calls", 0)
        d["rate_new_per_call_disjoint"] = d.get("disjoint_new", 0) / c if c else None
        d["rate_activation_per_call_disjoint"] = d.get("disjoint_activations", 0) / c if c else None
        out.append(d)
    return {"rows": out}


def _md(summ: dict, meta: dict) -> str:
    L = ["# Class-entry index, T3 / T4 train logs (%s)" % meta["created"], "",
         "Windows: improve state with >= 6 calls left, next 6 charged calls of the logged continuation. usable = six charged "
         "calls inside the log (pool: inside the verified span). new = first entry into a feasible class (from an existing "
         "hand-off); first_handoff = the window started with no raw-feasible design held. Routes of the first new "
         "entry: edit / repair (infeasible discrete edit, then feasible repair) / switch (parent switch). Rates per charged "
         "call over the disjoint tiling.", "",
         "| family | key | src | policy | usable windows | pool prefixes | with new class | share | first route edit / repair / "
         "switch | problems: usable / with new class / edit / repair / switch | with any activation | start without hand-off | "
         "disjoint windows | new per call | activations per call |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in summ["rows"]:
        r = lambda x: "-" if x is None else "%.4f" % x  # noqa: E731
        L.append("| %s | %s | %s | %s | %d | %d | %d | %.3f | %d / %d / %d | %d / %d / %d / %d / %d | %d | %d | %d | %s | %s |" % (
            d["family"], d["key"], d["src"], d["policy"], d.get("windows_usable", 0), d.get("pool_entry", 0),
            d.get("with_new_class", 0), d["share_with_new_class"], d.get("first_new_route_edit", 0),
            d.get("first_new_route_repair", 0), d.get("first_new_route_switch", 0), d.get("problems_usable", 0),
            d.get("problems_with_new_class", 0), d.get("problems_route_edit", 0), d.get("problems_route_repair", 0),
            d.get("problems_route_switch", 0), d.get("with_activation", 0),
            d.get("c0_missing", 0), d.get("disjoint_windows", 0), r(d["rate_new_per_call_disjoint"]),
            r(d["rate_activation_per_call_disjoint"])))
    L += ["", "Files: %s; errors %d; skipped %s." % (meta["n_files"], meta["n_err"], json.dumps(meta["skips"]))]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r9", default="/project/community/wxu2/dopt_b1_9b")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--stages", default=",".join(RL_STAGES))
    ap.add_argument("--families", default="T3,T4")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fams = a.families.split(",")
    its = items(a.r9, [s for s in a.stages.split(",") if s], fams)
    if a.limit:
        its = its[::max(1, len(its) // a.limit)]
    print(f"[cei] {len(its)} files", flush=True)
    t0 = time.time()
    wins, errs, skips = [], [], defaultdict(int)
    with Pool(a.workers) as pool, open(os.path.join(a.out, "windows.jsonl"), "w") as fw:
        for n, r in enumerate(pool.imap_unordered(one, its, chunksize=4), 1):
            if "err" in r:
                errs.append(r)
            elif "skip" in r:
                skips[r["skip"]] += 1
            else:
                for w in r["windows"]:
                    fw.write(json.dumps(w) + "\n")
                    wins.append(w)
            if n % 2000 == 0:
                print(f"[cei] {n}/{len(its)} {time.time() - t0:.0f}s windows {len(wins)} err {len(errs)}", flush=True)
    meta = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_files": len(its), "n_err": len(errs), "skips": dict(skips),
            "errors_head": errs[:20], "fc_version": hfc.__version__, "K": K, "wall_s": round(time.time() - t0, 1)}
    summ = summarize(wins)
    summ["meta"] = meta
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    open(os.path.join(a.out, "summary.md"), "w").write(_md(summ, meta))
    print(f"[cei] done {len(wins)} windows, {len(errs)} errors, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
