"""sgo1 pools (STAGE13_GEMINI_v2.md 3.2 with the coordinator gate, amendments 4-5): pool_sgo_t4 and pool_sgo_t1 from the stored
27B trees (cbd1 Stream 1, Stream 2 and the sgo1 collection s13, every root directory given), T4 and T1pub, train split.

Scope: method and data only. Readings: SGO1_BUILD.md items 1-3.
A state is admitted when it is the start state (state_before) of a stored window whose best clean branch (first decision a
solve: not refused, malformed or unfinished), valued by beam_collect's oracle on the cell's window H_f, has R_T > 0 and
D_T = 0 (sgo_value.window_value); R_T = the largest R among the clean branches with D = 0. H_f = 4 on T4|improve,
T4|repair and T1pub|improve, 6 on T1pub|repair. Repair windows: R = the stored crossing value (stored window = H_f).
T4|improve: R from the stored oracle (sv - v above the finish residual, beam_collect._gain), D from the restored branch
tree. The stored T1pub windows ran 6 calls: a T1pub|improve state is valued again on the first 4 calls of each branch
(the restored branch log cut after its 4th counted call).
Entries carry the pool fields the harness reads (log, upto, calls, remaining, phase, family, s_P) and R_T, D_T, sv (T4 start
value), the source tree, and `half` (fixed / retirable: within each cell and problem the states sorted by the md5 of their
prefix id alternate fixed, retirable, so both halves hold every problem with two or more states).
usage (bundle python; PYTHONPATH = <harness_rs1>:<impl_sgo1>:<cbd1_s1 code>; solver env as the harness workers):
  python build_sgo_pools.py --roots DIR [DIR ...] --out POOLDIR [--workers 32] [--path-map OLD=NEW ...]
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from collections import Counter, defaultdict

H_F = {"T4|improve": 4, "T4|repair": 4, "T1pub|improve": 4, "T1pub|repair": 6}
CLEAN = "solve"
B = 40


def _restore(path: str, upto=None):
    from dopt.episode import Episode
    from dopt.families import make_env
    from dopt.replay import read_log
    recs = read_log(path)[0]
    env = make_env(recs[0]["problem"]["family"])
    kw = {} if upto is None else {"upto": int(upto)}
    ep, mism = Episode.from_log(recs, env, resolve=False, **kw)
    if mism:
        raise RuntimeError(f"restore mismatch {path}: {mism[:2]}")
    return recs, ep


def _cut_upto(recs, c0: int, H: int):
    """Decision records of a branch log up to and including the one that made counted call c0 + H (None: fewer calls)."""
    n_dec = 0
    for r in recs:
        if "outcome" not in r:
            continue
        n_dec += 1
        c = (r.get("outcome") or {}).get("call")
        if c is not None and int(c) >= c0 + H:
            return n_dec
    return None


def _remap(obj, pm):
    """Path prefixes of trees collected on another machine (--path-map OLD=NEW), in every string of a stage record."""
    if not pm:
        return obj
    if isinstance(obj, str):
        for a, b in pm:
            if obj.startswith(a):
                return b + obj[len(a):]
        return obj
    if isinstance(obj, list):
        return [_remap(x, pm) for x in obj]
    if isinstance(obj, dict):
        return {k: _remap(v, pm) for k, v in obj.items()}
    return obj


def one_stage(task: dict) -> list:
    """Admitted state (0 or 1 entry) of one stored window; errors are returned as records."""
    from dopt_rl.sgo_value import window_value
    st, root, src = _remap(task["stage"], task.get("pm")), task["root"], task["src"]
    out = {"root": root, "stage": st.get("stage"), "src": src}
    try:
        if not st.get("any_gain") or st.get("winner") is None or st.get("mode") not in ("basin", "crossing"):
            return [dict(out, skip="no gain")]
        state = st["state_before"]
        recs, ep = _restore(state)
        h = recs[0]
        if h.get("split") != "train":
            return [dict(out, skip=f"split {h.get('split')}")]
        from dopt.families import family_of
        fam = str(family_of(h["problem"]["family"]))
        if fam not in ("T4", "T1pub"):
            return [dict(out, skip=f"family {fam}")]
        phase = "repair" if st["mode"] == "crossing" else "improve"
        cell = f"{fam}|{phase}"
        H = H_F[cell]
        if int(st.get("H") or 0) < H:
            return [dict(out, skip=f"stored window {st.get('H')} < {H}")]
        c0 = int(ep.calls)
        if B - c0 < H:
            return [dict(out, skip="fewer calls left than H_f")]
        sv = None
        if cell == "T4|improve":
            sv = (st.get("start_value") or {}).get("value")
            if sv is None:
                return [dict(out, skip="no start value")]
        cand = []
        for b in st.get("branches") or []:
            if not b.get("ok") or b.get("oracle") is None:
                continue
            decs = b.get("decisions") or []
            if not decs or decs[0].get("kind") != CLEAN:
                continue
            o = b["oracle"]
            if phase == "repair":                   # stored window = H_f: the stored crossing value, D = 0
                cand.append({"branch": b["branch"], "R0": float(o.get("value") or 0.0), "b": b})
            elif fam == "T4":                       # stored window = H_f: R from the stored oracle (beam_collect._gain)
                v, r = o.get("value"), o.get("residual")
                g = (float(sv) - float(v)) if v is not None else 0.0
                cand.append({"branch": b["branch"], "R0": g if g > (float(r) if r is not None else 0.0) else 0.0, "b": b})
            else:                                   # T1pub|improve: valued again on the first H_f calls below
                cand.append({"branch": b["branch"], "R0": None, "b": b})
        if not cand:
            return [dict(out, skip="no clean branch")]
        if cell == "T1pub|improve":
            from dopt.replay import read_log
            for c in cand:
                b = c["b"]
                up = _cut_upto(read_log(b["log"])[0], c0, H)
                _r, bep = _restore(b["log"]) if up is None else _restore(b["log"], upto=up)
                c["val"] = window_value(bep, int(b["n0"]), b.get("inc0"), sv)
                c["R0"] = float(c["val"]["R"])
        # R_T: the best clean branch with D = 0 (D is computed in R order, from the restored branch tree)
        best = None
        for c in sorted(cand, key=lambda x: (-x["R0"], int(x["branch"]))):
            if not c["R0"] > 0.0:
                break
            if phase == "repair":
                c["val"] = {"R": c["R0"], "D": 0.0, "mode": "crossing", "value": c["b"]["oracle"].get("value")}
            elif "val" not in c:
                _r, bep = _restore(c["b"]["log"])
                c["val"] = window_value(bep, int(c["b"]["n0"]), c["b"].get("inc0"), sv)
            if float(c["val"]["D"]) == 0.0 and float(c["val"]["R"]) > 0.0:
                best = {"branch": c["branch"], "R": float(c["val"]["R"]), "D": 0.0, "val": c["val"]}
                break
        if best is None:
            return [dict(out, skip="no clean branch with R > 0 and D = 0")]
        pid = hashlib.sha256(f"{state}|{len(ep.records)}|sgo1".encode()).hexdigest()[:16]
        e = {"prefix_id": pid, "source": "teacher", "family": h["problem"]["family"], "family_id": fam,
             "problem_id": ep.problem["problem_id"], "group_id": ep.problem.get("group_id"),
             "log": state, "upto": len(ep.records), "calls": c0, "remaining": B - c0, "phase": phase,
             "stratum": f"{cell}|sgo", "cell": cell, "H": H, "R_T": best["R"], "D_T": best["D"], "sv": sv,
             "s_P": None, "tree_src": src, "root_id": root, "tree_stage": st.get("stage"), "t_branch": best["branch"],
             "t_value": best["val"].get("value"), "k_used": None, "cls": None}
        return [dict(out, entry=e)]
    except Exception:                               # noqa: BLE001
        return [dict(out, error=traceback.format_exc()[-1500:])]


def _init(paths):
    for p in paths:
        if p not in sys.path:
            sys.path.insert(0, p)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--path-map", nargs="*", default=[], help="OLD=NEW path prefixes (trees from another machine)")
    a = ap.parse_args(argv)
    pm = [tuple(x.split("=", 1)) for x in a.path_map]
    os.makedirs(a.out, exist_ok=True)
    tasks = []
    for rd in a.roots:
        src = "/".join(os.path.abspath(rd).rstrip("/").split("/")[-3:-1])
        for sj in sorted(glob.glob(os.path.join(rd, "*", "stage_*.json"))):
            try:
                st = json.load(open(sj))
            except Exception:                       # noqa: BLE001  a stage being written
                continue
            tasks.append({"stage": st, "root": os.path.basename(os.path.dirname(sj)), "src": src, "pm": pm})
    t0 = time.time()
    print(f"[sgo pools] {len(tasks)} stored windows under {len(a.roots)} root dirs", flush=True)
    ctx = mp.get_context("spawn")
    res = []
    with ctx.Pool(a.workers, initializer=_init, initargs=(list(sys.path),)) as pool:
        for i, r in enumerate(pool.imap_unordered(one_stage, tasks, chunksize=1)):
            res.extend(r)
            if (i + 1) % 50 == 0:
                print(f"[sgo pools] {i + 1}/{len(tasks)} windows, {time.time() - t0:.0f} s", flush=True)
    ents = {}
    for r in res:
        if "entry" in r:
            ents.setdefault(r["entry"]["prefix_id"], r["entry"])     # a state stored twice enters once
    by = defaultdict(list)
    for e in ents.values():
        by[(e["cell"], e["problem_id"])].append(e)
    for k, v in by.items():
        v.sort(key=lambda e: hashlib.md5(e["prefix_id"].encode()).hexdigest())
        for i, e in enumerate(v):
            e["half"] = "fixed" if i % 2 == 0 else "retirable"
    out = sorted(ents.values(), key=lambda e: (e["cell"], e["problem_id"], e["prefix_id"]))
    with open(os.path.join(a.out, "pool.jsonl.tmp"), "w", encoding="utf-8") as f:
        for e in out:
            f.write(json.dumps(e) + "\n")
    os.replace(os.path.join(a.out, "pool.jsonl.tmp"), os.path.join(a.out, "pool.jsonl"))
    skips = Counter(r.get("skip", "").split(" ")[0] if "skip" in r else ("error" if "error" in r else "admitted")
                    for r in res)
    cells = Counter(e["cell"] for e in out)
    halves = Counter(f"{e['cell']}|{e['half']}" for e in out)
    probs = {c: Counter(e["problem_id"] for e in out if e["cell"] == c) for c in cells}
    srcs = Counter(f"{e['cell']}|{e['tree_src']}" for e in out)
    rep = {"windows": len(tasks), "outcomes": dict(skips), "states": len(out), "cells": dict(cells),
           "halves": dict(halves), "sources": dict(srcs),
           "problems_per_cell": {c: len(v) for c, v in probs.items()},
           "states_per_problem": {c: dict(sorted(v.items())) for c, v in probs.items()},
           "R_T_mean": {c: sum(e["R_T"] for e in out if e["cell"] == c) / max(1, cells[c]) for c in cells},
           "skip_reasons": dict(Counter(r["skip"] for r in res if "skip" in r)),
           "errors": [r["error"][-400:] for r in res if "error" in r][:20], "wall_s": round(time.time() - t0, 1)}
    with open(os.path.join(a.out, "pool_report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps({k: rep[k] for k in ("windows", "outcomes", "states", "cells", "halves", "problems_per_cell",
                                          "sources", "wall_s")}), flush=True)


if __name__ == "__main__":
    main()
