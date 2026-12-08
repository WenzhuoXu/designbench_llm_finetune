"""hzn1 readout (coordinator 12-08 ~12:00): per first action i (sibling, 4 per start) and continuation m (3 per sibling),
for k = 1..10, the value of the first k counted calls after the start state.

Per call c (absolute counted-call index of the episode, the window is c = t0+1 .. t0+k, t0 = the start's calls):
  dq_c   q[c] - q[c-1] at the scale of record: dopt.score.trajectory on the B log (prefix + the sibling's call 1 + the
         continuation), witnesses and objective from the problems files; T4 with objective.q_scale 'log' on every
         problem (the rev-2 rule of the held-out record; v4 train.jsonl and train_r3add.jsonl carry no q_scale)
  r_c    reward.py (r3h) call_reward from the held state before and after the call (kwin.py's harness quantities):
         infeasible -> infeasible C_P (V_before - V_after); entering feasibility C_P V_before + C_F; feasible
         C_O max(0, gain) / s_P, s_P = the start entry's frozen value; C_P = C_F = .5, C_O = 1
  w_c    0.3 + 0.7 (B - c + 1) / B (a q gain's weight in S_B, B = 40)
  units  qS = w_c dq_c (S_B units), r = r_c (the r3h return at gamma 1), rS = w_c r_c
  v_k(i, m) = sum of the unit over the window; a call past the budget, or never made because the continuation ended,
  adds 0 (counts of such ends are reported). Call t0+1 is the sibling's phase-A call, shared by its 3 continuations.
Readout per k, for all starts and by family, start phase and family x phase; a group = one start state with all
4 x 3 continuations finished and a counted phase-A call for every sibling (others are counted and left out):
  icc    one-way random-effects share of the within-group variance of v_k that belongs to the first action, pooled over
         groups: MSB = sum_g 3 sum_i (mean_i - mean_g)^2 / (3 G), MSW = sum_g sum_i,m (v - mean_i)^2 / (8 G),
         s_a^2 = (MSB - MSW) / 3, icc = s_a^2 / (s_a^2 + MSW) (k >= 2); also for calls 2..k alone (v_k - v_1)
  D_k    [mean over m = 1, 2 of the sibling ranked best by m = 0] - [group mean over m = 1, 2]; ties at the top of
         m = 0 share the pick (mean over the tied siblings); also 40 D_k
  zero   share of v_k(i, m) equal to 0
  slope  pooled within-group least squares of the calls-2..k gain (v_k - v_1) on the call-1 gain v_1 (k >= 2)
se: icc by a bootstrap over start states (1,000 draws, seed 0); D_k and zero share by the sd over start states / sqrt(G);
slope CR1 clustered by start state.

  PYTHONPATH=<harness> python hzn_readout.py --run RUN_DIR --starts STARTS --problems F ... --out PREFIX
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
from collections import defaultdict

from dopt.replay import read_log
from dopt.score import trajectory

C_P, C_F, C_O, M_CAP = 0.5, 0.5, 1.0, 1.0e3
KS = list(range(1, 11))
UNITS = ("qS", "r", "rS")
N_SIB, N_CONT = 4, 3


def viol(res, n_c):
    cons = res.get("constraints") or []
    if not cons:
        return 0.0 if res.get("feasible") else n_c * math.log1p(M_CAP)
    v = 0.0
    for c in cons:
        m = c.get("margin")
        x = M_CAP if m is None else -float(m)
        x = M_CAP if not math.isfinite(x) else min(max(0.0, x), M_CAP)
        v += math.log1p(x)
    return v


class Held:
    def __init__(self, direction, n_c):
        self.d, self.n_c = direction, n_c
        self.inc, self.vmin = None, math.inf

    def add(self, res):
        if res.get("feasible") and res.get("objective") is not None:
            o = float(res["objective"])
            if self.inc is None or (o < self.inc if self.d == "min" else o > self.inc):
                self.inc = o
        self.vmin = min(self.vmin, viol(res, self.n_c))

    def state(self):
        return (True, self.inc) if self.inc is not None else (False, self.vmin)


def reward(before, after, direction, s_p):
    if not before[0]:
        if after[0]:
            return C_P * before[1] + C_F
        return C_P * max(0.0, before[1] - after[1])
    gain = (before[1] - after[1]) if direction == "min" else (after[1] - before[1])
    return C_O * max(0.0, gain) / s_p


def window(recs, prob, t0, s_p, t4_log=True):
    """Per-call (r, dq, w) for the 10 calls after t0 (zeros past the budget or past the log's last call)."""
    h = recs[0]
    p = dict(h["problem"])
    p["witnesses_private"] = prob["witnesses_private"]
    p["objective"] = dict(prob["objective"])
    if t4_log and h["problem_id"].startswith("T4"):
        p["objective"]["q_scale"] = "log"
    d = p["objective"]["direction"]
    B = int(h["budget_B"])
    held = Held(d, len(p.get("constraints") or []))
    for r in recs:
        if r.get("type") == "supplied":
            held.add(r["node"]["result"])
    rs, calls = [], 0
    for r in recs:
        if r.get("type") != "decision" or not r["outcome"]["charged"]:
            continue
        calls += 1
        if calls > B:
            break
        before = held.state()
        if r["outcome"]["kind"] in ("solve", "divergence", "archive") and r.get("node"):
            held.add(r["node"]["result"])
        rs.append(reward(before, held.state(), d, s_p))
    q = trajectory([dict(h, problem=p)] + [r for r in recs[1:] if r.get("type") != "footer"])["q"]
    out = []
    for c in range(t0 + 1, t0 + 11):
        w = 0.3 + 0.7 * (B - c + 1) / B
        if c > B or c > calls:
            out.append((0.0, 0.0, w))
        else:
            out.append((rs[c - 1], q[c] - q[c - 1], w))
    return out, calls


def unit_vals(win, unit):
    if unit == "qS":
        return [w * dq for r, dq, w in win]
    if unit == "r":
        return [r for r, dq, w in win]
    return [w * r for r, dq, w in win]


def cum(x):
    out, s = [], 0.0
    for v in x:
        s += v
        out.append(s)
    return out


# ------------------------------------------------------------------ statistics

def icc_of(groups):
    """groups: list of 4 x 3 value lists. Pooled one-way ANOVA share of the first action."""
    G = len(groups)
    if G < 2:
        return None
    ssb = ssw = 0.0
    for g in groups:
        mi = [sum(row) / N_CONT for row in g]
        M = sum(mi) / N_SIB
        ssb += N_CONT * sum((x - M) ** 2 for x in mi)
        ssw += sum((v - mi[i]) ** 2 for i, row in enumerate(g) for v in row)
    msb, msw = ssb / ((N_SIB - 1) * G), ssw / (N_SIB * (N_CONT - 1) * G)
    sa = (msb - msw) / N_CONT
    tot = sa + msw
    return None if tot <= 1e-30 else sa / tot


def icc_se(groups, reps=1000):
    rng = random.Random(0)
    vals = []
    for _ in range(reps):
        v = icc_of([groups[rng.randrange(len(groups))] for _ in groups])
        if v is not None:
            vals.append(v)
    if len(vals) < 2:
        return None
    m = sum(vals) / len(vals)
    return math.sqrt(sum((x - m) ** 2 for x in vals) / (len(vals) - 1))


def d_of(g):
    probe = [row[0] for row in g]
    top = max(probe)
    best = [i for i, x in enumerate(probe) if abs(x - top) <= 1e-12]
    held = [sum(row[1:]) / (N_CONT - 1) for row in g]
    return sum(held[i] for i in best) / len(best) - sum(held) / N_SIB


def mean_se(x):
    n = len(x)
    if n == 0:
        return None, None
    m = sum(x) / n
    if n < 2:
        return m, None
    return m, math.sqrt(sum((v - m) ** 2 for v in x) / (n - 1) / n)


def slope(gx, gy):
    """gx, gy: per group lists of x (call-1 gain) and y (calls 2..k gain); within-group OLS, CR1 by group."""
    sxx = sxy = 0.0
    dem = []
    for xs, ys in zip(gx, gy):
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        xt, yt = [x - mx for x in xs], [y - my for y in ys]
        dem.append((xt, yt))
        sxx += sum(x * x for x in xt)
        sxy += sum(x * y for x, y in zip(xt, yt))
    if sxx <= 1e-30:
        return None, None
    b = sxy / sxx
    G = len(dem)
    meat = sum(sum(x * (y - b * x) for x, y in zip(xt, yt)) ** 2 for xt, yt in dem)
    se = math.sqrt(meat * G / max(1, G - 1)) / sxx
    return b, se


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--starts", required=True)
    ap.add_argument("--problems", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-t4-log", action="store_true")
    a = ap.parse_args()
    prob = {}
    for fn in a.problems:
        for line in open(fn, encoding="utf-8"):
            if line.strip():
                p = json.loads(line)
                prob[p["problem_id"]] = p
    starts = {int(e["s"]): e for e in (json.loads(l) for l in open(a.starts, encoding="utf-8") if l.strip())}
    counts = defaultdict(int)
    series = {}            # (s, i, m) -> {unit: [v_1..v_10]}
    for s, e in sorted(starts.items()):
        for i in range(N_SIB):
            am = json.load(open(os.path.join(a.run, "A", f"s{s:03d}_i{i}.meta"))) \
                if os.path.exists(os.path.join(a.run, "A", f"s{s:03d}_i{i}.meta")) else {}
            if not am.get("end"):
                counts["A_unfinished"] += 1
                continue
            if am.get("calls_made", 0) < 1:
                counts["A_no_counted_call"] += 1
                continue
            t0 = int(am["start_calls"])
            for m in range(N_CONT):
                mp = os.path.join(a.run, "B", f"s{s:03d}_i{i}_m{m}.meta")
                bm = json.load(open(mp)) if os.path.exists(mp) else {}
                if not bm.get("end"):
                    counts["B_unfinished"] += 1
                    continue
                counts[f"B_end_{bm.get('why')}"] += 1
                recs = read_log(os.path.join(a.run, "B", f"s{s:03d}_i{i}_m{m}.jsonl"))[0]
                win, calls = window(recs, prob[e["problem_id"]], t0, float(e["s_P"]), not a.no_t4_log)
                series[(s, i, m)] = {u: cum(unit_vals(win, u)) for u in UNITS}
                series[(s, i, m)]["calls_in_window"] = min(10, max(0, min(calls, int(recs[0]["budget_B"])) - t0))
    groups = {}
    for s in starts:
        if all((s, i, m) in series for i in range(N_SIB) for m in range(N_CONT)):
            groups[s] = s
        else:
            counts["groups_incomplete"] += 1
    counts["groups"] = len(groups)

    def cells(s):
        e = starts[s]
        return ["all", e["family_id"], e["phase"], f"{e['family_id']}|{e['phase']}"]

    res = {"counts": dict(counts), "k": KS, "cells": {}}
    by_cell = defaultdict(list)
    for s in groups:
        for c in cells(s):
            by_cell[c].append(s)
    for c, ss in sorted(by_cell.items()):
        res["cells"][c] = {"n_groups": len(ss)}
        for u in UNITS:
            rows = []
            for k in KS:
                gv = [[[series[(s, i, m)][u][k - 1] for m in range(N_CONT)] for i in range(N_SIB)] for s in ss]
                g1 = [[[series[(s, i, m)][u][0] for m in range(N_CONT)] for i in range(N_SIB)] for s in ss]
                rest = [[[v - v1 for v, v1 in zip(row, row1)] for row, row1 in zip(g, h)] for g, h in zip(gv, g1)]
                full = sum(1 for s in ss if all(series[(s, i, m)]["calls_in_window"] >= k
                                                for i in range(N_SIB) for m in range(N_CONT)))
                D = [d_of(g) for g in gv]
                dm, dse = mean_se(D)
                z = [sum(1 for row in g for v in row if abs(v) <= 1e-12) / (N_SIB * N_CONT) for g in gv]
                zm, zse = mean_se(z)
                row = {"k": k, "groups": len(ss), "groups_full_window": full, "D": dm, "D_se": dse,
                       "D40": None if dm is None else 40 * dm, "zero": zm, "zero_se": zse,
                       "mean": mean_se([sum(v for row in g for v in row) / (N_SIB * N_CONT) for g in gv])[0]}
                if k >= 2:
                    row["icc"], row["icc_se"] = icc_of(gv), icc_se(gv)
                    row["icc_2k"], row["icc_2k_se"] = icc_of(rest), icc_se(rest)
                    gx = [[g1i[0] for g1i in h for _ in range(N_CONT)] for h in g1]
                    gy = [[v for row in r for v in row] for r in rest]
                    row["slope"], row["slope_se"] = slope(gx, gy)
                rows.append(row)
            res["cells"][c][u] = rows
    with open(a.out + ".json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    write_md(res, a.out + ".md")
    print(json.dumps(res["counts"], indent=1))


def f(x, n=3):
    return "–" if x is None else f"{x:+.{n}f}" if n else str(x)


def write_md(res, path):
    L = ["# hzn1: does a first action's value differ reproducibly, by horizon k (cs3, 100 starts x 4 x 3)", "",
         "Counts: " + ", ".join(f"{k} {v}" for k, v in sorted(res["counts"].items())), "",
         "Columns: groups (with all 12 calls of the window inside the budget) | first-action share icc (se) | icc of "
         "calls 2..k (se) | D_k (se) | 40 D_k | share v_k = 0 | slope of calls-2..k gain on call-1 gain (se) | mean v_k", ""]
    for c, cell in res["cells"].items():
        for u in ("qS", "r"):
            L += [f"## {c}, unit {u} ({cell['n_groups']} groups)", "",
                  "| k | groups (full) | icc | icc calls 2..k | D_k | 40 D_k | zero | slope | mean |",
                  "|---|---|---|---|---|---|---|---|---|"]
            for r in cell[u]:
                L.append(f"| {r['k']} | {r['groups']} ({r['groups_full_window']}) | "
                         f"{f(r.get('icc'))} ({f(r.get('icc_se'))}) | {f(r.get('icc_2k'))} ({f(r.get('icc_2k_se'))}) | "
                         f"{f(r['D'], 4)} ({f(r['D_se'], 4)}) | {f(r['D40'])} | {f(r['zero'], 2)} | "
                         f"{f(r.get('slope'))} ({f(r.get('slope_se'))}) | {f(r['mean'], 4)} |")
            L.append("")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
