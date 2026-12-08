"""hzn2 readout (coordinator 12-08 14:20): does the teacher's action keep its lead when cs3 continues?
Sibling 0 = the teacher's stored reply, siblings 1..3 = cs3's own replies; every sibling continued 3 times by cs3.
v_k(i, m), the units (qS = w dq at the scale of record with T4 log q; r = r3h call reward), the window, the group rule
and the zero-past-the-end rule are hzn1's (hzn_readout.py, imported). Per k = 1..10, per cell (all, phase, family,
family x phase, and the teacher decision's SFT-row flag), se = sd over start states / sqrt(G) (clustered by start):
  L       mean_m v(0, m) - mean over i = 1..3 of mean_m v(i, m)
  L_best  mean_{m=1,2} v(0, m) - mean_{m=1,2} v(b, m), b = the own sibling ranked best by m = 0 (ties share the pick)
  L_nm    L over the starts where the teacher's counted action matches no own sibling's counted action (same verb and
          arguments: canonical action JSON, bundle elements as a sorted multiset; parent ignored)
  slope   hzn1's catch-up slope (calls 2..k gain on the call-1 gain, within group, all 4 siblings)
plus, at call 1: the match share and the outcome classes of the counted call, teacher vs own:
  refused (refused / malformed / unfinished), hit (r > 0), no gain (r = 0 otherwise).

  PYTHONPATH=<harness>:<dir of hzn_readout.py> python hzn2_readout.py --run RUN --starts S --problems F ... --out PREFIX
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

from dopt.replay import read_log
from hzn_readout import UNITS, cum, mean_se, slope, unit_vals, window

KS = list(range(1, 11))
N_SIB, N_CONT = 4, 3
REFUSED = {"refused", "malformed", "unfinished"}


def canon(a):
    if a is None:
        return None
    if isinstance(a, dict) and isinstance(a.get("bundle"), list):
        return json.dumps({"bundle": sorted(json.dumps(x, sort_keys=True) for x in a["bundle"])}, sort_keys=True)
    return json.dumps(a, sort_keys=True)


def first_call(recs, start_dec):
    """outcome of the first charged decision after the start state's start_dec decisions."""
    dec = [r for r in recs if r.get("type") == "decision"]
    for r in dec[start_dec:]:
        if r["outcome"]["charged"]:
            return r["outcome"]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--starts", required=True)
    ap.add_argument("--problems", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    prob = {}
    for fn in a.problems:
        for line in open(fn, encoding="utf-8"):
            if line.strip():
                p = json.loads(line)
                prob[p["problem_id"]] = p
    starts = {int(e["s"]): e for e in (json.loads(l) for l in open(a.starts, encoding="utf-8") if l.strip())}
    counts = defaultdict(int)
    series, call1 = {}, {}
    for s, e in sorted(starts.items()):
        for i in range(N_SIB):
            mp = os.path.join(a.run, "A", f"s{s:03d}_i{i}.meta")
            am = json.load(open(mp)) if os.path.exists(mp) else {}
            if not am.get("end"):
                counts["A_unfinished"] += 1
                continue
            if am.get("calls_made", 0) < 1:
                counts["A_no_counted_call"] += 1
                continue
            arecs = read_log(os.path.join(a.run, "A", f"s{s:03d}_i{i}.jsonl"))[0]
            call1[(s, i)] = first_call(arecs, int(e["upto"]))
            t0 = int(am["start_calls"])
            for m in range(N_CONT):
                bp = os.path.join(a.run, "B", f"s{s:03d}_i{i}_m{m}.meta")
                bm = json.load(open(bp)) if os.path.exists(bp) else {}
                if not bm.get("end"):
                    counts["B_unfinished"] += 1
                    continue
                counts[f"B_end_{bm.get('why')}"] += 1
                recs = read_log(os.path.join(a.run, "B", f"s{s:03d}_i{i}_m{m}.jsonl"))[0]
                win, calls = window(recs, prob[e["problem_id"]], t0, float(e["s_P"]))
                series[(s, i, m)] = {u: cum(unit_vals(win, u)) for u in UNITS}
    groups = [s for s in starts if all((s, i, m) in series for i in range(N_SIB) for m in range(N_CONT))]
    counts["groups"] = len(groups)
    counts["groups_incomplete"] = len(starts) - len(groups)

    match = {}
    for s in groups:
        t = canon((call1[(s, 0)] or {}).get("action"))
        match[s] = t is not None and any(canon((call1[(s, i)] or {}).get("action")) == t for i in range(1, N_SIB))

    def cls(s, i):
        o = call1[(s, i)]
        if o is None or o["kind"] in REFUSED:
            return "refused"
        return "hit" if series[(s, i, 0)]["r"][0] > 1e-12 else "no_gain"

    def cells(s):
        e = starts[s]
        row = "row" if all(e.get("t_eligible") or [False]) else "not_row"
        return ["all", e["phase"], e["family_id"], f"{e['family_id']}|{e['phase']}", f"sft_{row}"]

    by_cell = defaultdict(list)
    for s in groups:
        for c in cells(s):
            by_cell[c].append(s)
    res = {"counts": dict(counts), "k": KS, "cells": {}}
    for c, ss in sorted(by_cell.items()):
        cl_t = defaultdict(int)
        cl_o = defaultdict(int)
        for s in ss:
            cl_t[cls(s, 0)] += 1
            for i in range(1, N_SIB):
                cl_o[cls(s, i)] += 1
        nm = [s for s in ss if not match[s]]
        cell = {"n_groups": len(ss), "match_share": sum(match[s] for s in ss) / len(ss), "n_nomatch": len(nm),
                "call1_teacher": {k: v / len(ss) for k, v in cl_t.items()},
                "call1_own": {k: v / (3 * len(ss)) for k, v in cl_o.items()}}
        for u in ("qS", "r"):
            rows = []
            for k in KS:
                v = lambda s, i, m: series[(s, i, m)][u][k - 1]
                mi = lambda s, i: sum(v(s, i, m) for m in range(N_CONT)) / N_CONT
                L = [mi(s, 0) - sum(mi(s, i) for i in range(1, N_SIB)) / 3 for s in ss]
                Lb = []
                for s in ss:
                    probe = {i: v(s, i, 0) for i in range(1, N_SIB)}
                    top = max(probe.values())
                    best = [i for i, x in probe.items() if abs(x - top) <= 1e-12]
                    held = lambda i: (v(s, i, 1) + v(s, i, 2)) / 2
                    Lb.append(held(0) - sum(held(i) for i in best) / len(best))
                Lnm = [mi(s, 0) - sum(mi(s, i) for i in range(1, N_SIB)) / 3 for s in nm]
                lm, lse = mean_se(L)
                bm_, bse = mean_se(Lb)
                nmm, nmse = mean_se(Lnm)
                row = {"k": k, "L": lm, "L_se": lse, "L40": None if lm is None else 40 * lm, "L_best": bm_,
                       "L_best_se": bse, "L_nomatch": nmm, "L_nomatch_se": nmse,
                       "teacher_mean": mean_se([mi(s, 0) for s in ss])[0],
                       "own_mean": mean_se([sum(mi(s, i) for i in range(1, N_SIB)) / 3 for s in ss])[0]}
                if k >= 2:
                    gx = [[series[(s, i, m)][u][0] for i in range(N_SIB) for m in range(N_CONT)] for s in ss]
                    gy = [[v(s, i, m) - series[(s, i, m)][u][0] for i in range(N_SIB) for m in range(N_CONT)]
                          for s in ss]
                    row["slope"], row["slope_se"] = slope(gx, gy)
                rows.append(row)
            cell[u] = rows
        res["cells"][c] = cell
    with open(a.out + ".json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    write_md(res, a.out + ".md")
    print(json.dumps(res["counts"]))


def f(x, n=3):
    return "–" if x is None else f"{x:+.{n}f}"


def write_md(res, path):
    L = ["# hzn2: does the teacher's action keep its lead when cs3 continues (100 teacher states x (1 teacher + 3 own) x 3)",
         "", "Counts: " + ", ".join(f"{k} {v}" for k, v in sorted(res["counts"].items())), "",
         "L = teacher minus mean own (continuation means); L_best = teacher minus the own sibling ranked best on "
         "continuation 1, both valued on continuations 2-3; L_nm = L without starts where the teacher's action equals "
         "an own action; slope = hzn1 catch-up slope. se clustered by start.", ""]
    order = ["all", "improve", "repair", "T1", "T2", "T3", "T4", "sft_row", "sft_not_row"]
    keys = order + sorted(k for k in res["cells"] if k not in order)
    for c in keys:
        if c not in res["cells"]:
            continue
        cell = res["cells"][c]
        L += [f"## {c} ({cell['n_groups']} groups; match share {cell['match_share']:.2f}, {cell['n_nomatch']} without match)",
              "", "call 1 classes: teacher " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(cell["call1_teacher"].items()))
              + " | own " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(cell["call1_own"].items())), ""]
        for u in ("qS", "r"):
            L += [f"unit {u}", "", "| k | L (se) | 40 L | L_best (se) | L_nm (se) | teacher mean | own mean | slope (se) |",
                  "|---|---|---|---|---|---|---|---|"]
            for r in cell[u]:
                L.append(f"| {r['k']} | {f(r['L'], 4)} ({f(r['L_se'], 4)}) | {f(r['L40'], 2)} | "
                         f"{f(r['L_best'], 4)} ({f(r['L_best_se'], 4)}) | {f(r['L_nomatch'], 4)} ({f(r['L_nomatch_se'], 4)}) | "
                         f"{f(r['teacher_mean'], 4)} | {f(r['own_mean'], 4)} | {f(r.get('slope'))} ({f(r.get('slope_se'))}) |")
            L.append("")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
