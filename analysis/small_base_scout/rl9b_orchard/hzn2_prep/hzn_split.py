"""hzn split (coordinator 12-08 14:45): does a first-action lead last longer when the start state is late or stalled
than when progress is still fast? CPU only, on the finished hzn1 and hzn2 run directories (no generation).

Improve starts only (groups as in hzn_readout.py / hzn2_readout.py), unit qS, k = 2, 4, 8, 10; se clustered by start.
Start features, from the start prefix of a continuation log (the first t0 = start calls are the start's own prefix):
  call index  t0, bins 0-9, 10-19, 20-30
  quality     q[t0] (dopt.score.trajectory, T4 q_scale log as in the readout); terciles within family by rank of the
              uncapped witness fraction f (q = .5 + .5 clip(f, 0, 1); about half the improve starts have q = 1, f
              orders them), pooled over families
  headroom    1 - q[t0], the q distance to the better witness; q runs from .5 (at or below the ordinary witness)
              to 1 (at or past the better witness), so the bins are q = 1, between the witnesses, q = .5
  stall       t0 minus the last call c <= t0 at which the incumbent objective changed (0 when none, so t0 = 0 gives
              0); bins 0-1, 2-4, >= 5
hzn1 cell columns (4 cs3 siblings x 3 continuations):
  D_k, icc, zero share, slope: as hzn_readout.py
  rate     mean over (i, m) of (v_k - v_1) / (k - 1): the mean qS gain per continuation call over calls 2..k
  keep_8   within-start hit lead kept at k = 8: over starts with at least one sibling that hit at call 1 (r_1 > 0)
           and one that did not, d_k = mean v_k of hit siblings - mean v_k of the others; keep = mean d_8 / mean d_1
           (bootstrap se over starts, 1,000 draws, seed 0)
  progress curve: all groups (both phases), mean v_k per k = 1..10 by start call bin
hzn2 cell columns (sibling 0 = the teacher's reply, 1-3 = cs3): L_k = teacher continuation mean - own mean.

  PYTHONPATH=<harness>:<dir of hzn_readout.py> python hzn_split.py --mode hzn1|hzn2 --run RUN --starts S \
      --problems F ... --out PREFIX
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from collections import defaultdict

from dopt.replay import read_log
from dopt.score import Q_FEAS, _wit, trajectory

from hzn_readout import N_CONT, N_SIB, cum, d_of, icc_of, icc_se, mean_se, slope, unit_vals, window

KS = (2, 4, 8, 10)
KS2 = (1, 2, 4, 8, 10)


def start_features(recs, prob, t0):
    h = recs[0]
    p = dict(h["problem"])
    p["witnesses_private"] = prob["witnesses_private"]
    p["objective"] = dict(prob["objective"])
    if h["problem_id"].startswith("T4"):
        p["objective"]["q_scale"] = "log"
    tr = trajectory([dict(h, problem=p)] + [r for r in recs[1:] if r.get("type") != "footer"])
    q, obj = tr["q"], tr["objective"]
    last = 0
    for c in range(1, t0 + 1):
        if obj[c] != obj[c - 1]:
            last = c
    return {"t0": t0, "q": q[t0], "f": f_uncapped(obj[t0], p), "head": 1.0 - q[t0], "stall": t0 - last}


def f_uncapped(o_val, p):
    """q's witness fraction before the [0, 1] cap: 0 at the ordinary witness, 1 at the better one, beyond on either
    side (orders the many starts that q ties at 1 or at .5)."""
    if o_val is None or not math.isfinite(o_val):
        return -1e9
    w = p["witnesses_private"]
    o, b = _wit(w["ordinary"]), _wit(w["better"])
    if o == b:
        return 0.0
    mn = p["objective"]["direction"] == "min"
    if p["objective"].get("q_scale", "linear") == "log" and min(o, b, o_val) > 0:
        lo, lb, lx = math.log(o), math.log(b), math.log(o_val)
        return (lo - lx) / (lo - lb) if mn else (lx - lo) / (lb - lo)
    return (o - o_val) / (o - b) if mn else (o_val - o) / (b - o)


def call_bin(t0):
    return "0-9" if t0 <= 9 else "10-19" if t0 <= 19 else "20-30"


def stall_bin(x):
    return "0-1" if x <= 1 else "2-4" if x <= 4 else ">=5"


def load(a):
    prob = {}
    for fn in a.problems:
        for line in open(fn, encoding="utf-8"):
            if line.strip():
                p = json.loads(line)
                prob[p["problem_id"]] = p
    starts = {int(e["s"]): e for e in (json.loads(l) for l in open(a.starts, encoding="utf-8") if l.strip())}
    series, r1, feat = {}, {}, {}
    for s, e in sorted(starts.items()):
        for i in range(N_SIB):
            mp = os.path.join(a.run, "A", f"s{s:03d}_i{i}.meta")
            am = json.load(open(mp)) if os.path.exists(mp) else {}
            if not am.get("end") or am.get("calls_made", 0) < 1:
                continue
            t0 = int(am["start_calls"])
            for m in range(N_CONT):
                bp = os.path.join(a.run, "B", f"s{s:03d}_i{i}_m{m}.meta")
                bm = json.load(open(bp)) if os.path.exists(bp) else {}
                if not bm.get("end"):
                    continue
                recs = read_log(os.path.join(a.run, "B", f"s{s:03d}_i{i}_m{m}.jsonl"))[0]
                win, _ = window(recs, prob[e["problem_id"]], t0, float(e["s_P"]))
                series[(s, i, m)] = cum(unit_vals(win, "qS"))
                r1[(s, i)] = win[0][0]
                if s not in feat and i >= 1:
                    feat[s] = start_features(recs, prob[e["problem_id"]], t0)
    groups = [s for s in sorted(starts) if s in feat
              and all((s, i, m) in series for i in range(N_SIB) for m in range(N_CONT))]
    return starts, series, r1, feat, groups


def assign(starts, feat, imp):
    cells = defaultdict(list)
    for s in imp:
        cells[("call", call_bin(feat[s]["t0"]))].append(s)
        cells[("stall", stall_bin(feat[s]["stall"]))].append(s)
    by_fam = defaultdict(list)
    for s in imp:
        by_fam[starts[s]["family_id"]].append(s)
    for fam, ss in by_fam.items():
        ss = sorted(ss, key=lambda s: (feat[s]["f"], s))
        for r, s in enumerate(ss):
            cells[("q_tercile", ("low", "mid", "high")[3 * r // len(ss)])].append(s)
    for s in imp:
        q = feat[s]["q"]
        cells[("headroom", "0 (q = 1, at or past the better witness)" if q >= 1 - 1e-12 else
               "floor (q = .5, at or below the ordinary witness)" if q <= Q_FEAS + 1e-12 else
               "between witnesses")].append(s)
    return cells, None


def boot_ratio(d1, d8, reps=1000):
    rng = random.Random(0)
    vals = []
    n = len(d1)
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        a = sum(d1[j] for j in idx)
        if abs(a) > 1e-12:
            vals.append(sum(d8[j] for j in idx) / a)
    if len(vals) < 2:
        return None
    m = sum(vals) / len(vals)
    return math.sqrt(sum((x - m) ** 2 for x in vals) / (len(vals) - 1))


def hzn1_cell(ss, series, r1):
    rows = []
    for k in KS:
        gv = [[[series[(s, i, m)][k - 1] for m in range(N_CONT)] for i in range(N_SIB)] for s in ss]
        g1 = [[[series[(s, i, m)][0] for m in range(N_CONT)] for i in range(N_SIB)] for s in ss]
        rest = [[[v - v1 for v, v1 in zip(row, row1)] for row, row1 in zip(g, h)] for g, h in zip(gv, g1)]
        dm, dse = mean_se([d_of(g) for g in gv])
        zm, zse = mean_se([sum(1 for row in g for v in row if abs(v) <= 1e-12) / (N_SIB * N_CONT) for g in gv])
        rm, rse = mean_se([sum(v for row in r for v in row) / (N_SIB * N_CONT) / (k - 1) for r in rest])
        vm, vse = mean_se([sum(v for row in g for v in row) / (N_SIB * N_CONT) for g in gv])
        gx = [[h[i][0] for i in range(N_SIB) for _ in range(N_CONT)] for h in g1]
        gy = [[v for row in r for v in row] for r in rest]
        b, bse = slope(gx, gy) if len(ss) >= 2 else (None, None)
        rows.append({"k": k, "n": len(ss), "D": dm, "D_se": dse, "icc": icc_of(gv) if len(ss) >= 2 else None,
                     "icc_se": icc_se(gv) if len(ss) >= 2 else None, "zero": zm, "zero_se": zse,
                     "slope": b, "slope_se": bse, "rate": rm, "rate_se": rse, "v": vm, "v_se": vse})
    d1, d8 = [], []
    for s in ss:
        hit = [i for i in range(N_SIB) if r1[(s, i)] > 0]
        nh = [i for i in range(N_SIB) if r1[(s, i)] <= 0]
        if not hit or not nh:
            continue
        mv = lambda I, k: sum(series[(s, i, m)][k - 1] for i in I for m in range(N_CONT)) / (len(I) * N_CONT)
        d1.append(mv(hit, 1) - mv(nh, 1))
        d8.append(mv(hit, 8) - mv(nh, 8))
    keep = None if not d1 or abs(sum(d1)) <= 1e-12 else sum(d8) / sum(d1)
    return {"rows": rows, "keep8": {"n_mixed": len(d1), "d1": mean_se(d1)[0], "d1_se": mean_se(d1)[1],
                                    "d8": mean_se(d8)[0], "d8_se": mean_se(d8)[1], "keep": keep,
                                    "keep_se": boot_ratio(d1, d8) if len(d1) >= 2 else None}}


def hzn2_cell(ss, series):
    rows = []
    for k in KS2:
        L, T, O = [], [], []
        for s in ss:
            t = sum(series[(s, 0, m)][k - 1] for m in range(N_CONT)) / N_CONT
            o = sum(series[(s, i, m)][k - 1] for i in range(1, N_SIB) for m in range(N_CONT)) / ((N_SIB - 1) * N_CONT)
            L.append(t - o), T.append(t), O.append(o)
        lm, lse = mean_se(L)
        rows.append({"k": k, "n": len(ss), "L": lm, "L_se": lse, "teacher": mean_se(T)[0], "own": mean_se(O)[0]})
    return {"rows": rows}


def f(x, n=3):
    return "–" if x is None else f"{x:+.{n}f}"


ORDER = [("call", ["0-9", "10-19", "20-30"]), ("q_tercile", ["low", "mid", "high"]), ("stall", ["0-1", "2-4", ">=5"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("hzn1", "hzn2"), required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--starts", required=True)
    ap.add_argument("--problems", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    starts, series, r1, feat, groups = load(a)
    imp = [s for s in groups if starts[s]["phase"] == "improve"]
    cells, med = assign(starts, feat, imp)
    res = {"mode": a.mode, "groups": len(groups), "improve_groups": len(imp),
           "features": {str(s): dict(feat[s], phase=starts[s]["phase"], family=starts[s]["family_id"]) for s in groups},
           "cells": {}}
    hbins = sorted((c for c in cells if c[0] == "headroom"), key=lambda c: (c[1][0] != "0", c[1].startswith("floor")))
    order = [(sp, b) for sp, bs in ORDER for b in bs] + hbins
    for key in order:
        ss = cells.get(key, [])
        if not ss:
            continue
        name = f"{key[0]}:{key[1]}"
        cell = hzn1_cell(ss, series, r1) if a.mode == "hzn1" else hzn2_cell(ss, series)
        cell["feat_mean"] = {x: sum(feat[s][x] for s in ss) / len(ss) for x in ("t0", "q", "f", "head", "stall")}
        res["cells"][name] = cell
    if a.mode == "hzn1":
        prog = {}
        for b in ("0-9", "10-19", "20-30"):
            ss = [s for s in groups if call_bin(feat[s]["t0"]) == b]
            prog[b] = {"n": len(ss), "n_improve": sum(starts[s]["phase"] == "improve" for s in ss), "v": [
                mean_se([sum(series[(s, i, m)][k - 1] for i in range(N_SIB) for m in range(N_CONT)) / (N_SIB * N_CONT)
                         for s in ss]) for k in range(1, 11)]}
        res["progress"] = prog
    with open(a.out + ".json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    L = [f"# {a.mode} split by start call index, quality tercile, headroom and stall (improve starts, qS)", "",
         f"groups {len(groups)}, improve {len(imp)}", ""]
    for name, cell in res["cells"].items():
        fm = cell["feat_mean"]
        L += [f"## {name} (n {cell['rows'][0]['n']}; mean t0 {fm['t0']:.1f}, q {fm['q']:.3f}, f {fm['f']:+.2f}, stall {fm['stall']:.1f})", ""]
        if a.mode == "hzn1":
            L += ["| k | D_k (se) | icc (se) | zero | slope (se) | rate (se) | mean v_k |", "|---|---|---|---|---|---|---|"]
            for r in cell["rows"]:
                L.append(f"| {r['k']} | {f(r['D'], 4)} ({f(r['D_se'], 4)}) | {f(r['icc'], 2)} ({f(r['icc_se'], 2)}) | "
                         f"{r['zero']:.2f} | {f(r['slope'], 2)} ({f(r['slope_se'], 2)}) | {f(r['rate'], 4)} "
                         f"({f(r['rate_se'], 4)}) | {f(r['v'], 4)} |")
            kp = cell["keep8"]
            L += ["", f"hit lead kept at k = 8: {kp['n_mixed']} starts with mixed call-1 hits; d_1 {f(kp['d1'], 4)} "
                      f"({f(kp['d1_se'], 4)}), d_8 {f(kp['d8'], 4)} ({f(kp['d8_se'], 4)}), keep {f(kp['keep'], 2)} "
                      f"({f(kp['keep_se'], 2)})", ""]
        else:
            L += ["| k | L (se) | teacher | own |", "|---|---|---|---|"]
            for r in cell["rows"]:
                L.append(f"| {r['k']} | {f(r['L'], 4)} ({f(r['L_se'], 4)}) | {f(r['teacher'], 4)} | {f(r['own'], 4)} |")
            L.append("")
    if a.mode == "hzn1":
        L += ["## progress curve, all groups: mean v_k (se) by start call index", "",
              "| bin | n (improve) | " + " | ".join(f"k{k}" for k in range(1, 11)) + " |", "|---" * 12 + "|"]
        for b, p in res["progress"].items():
            L.append(f"| {b} | {p['n']} ({p['n_improve']}) | " + " | ".join(
                f"{f(m, 3)} ({f(se, 3)})" for m, se in p["v"]) + " |")
    with open(a.out + ".md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print(json.dumps({"groups": len(groups), "improve": len(imp), "cells": {k: v["rows"][0]["n"]
                                                                           for k, v in res["cells"].items()}}))


if __name__ == "__main__":
    main()
