"""Readout E (coordinator 12-08 16:55): hzn1 / hzn2 in the reward unit r split by the start's uncapped witness fraction,
held-out vs train f progress of cs3, and the strength of the train and held-out better witnesses. CPU only, existing
files.

Units (hzn_readout.py, imported): r = the r3h call reward (feasible: C_O max(0, objective gain) / s_P, s_P the start
entry's frozen value), rS = w_c r_c with w_c = .3 + .7 (B - c + 1) / B. v_k = sum over the first k calls after the start.
Cells: improve starts with all 4 x 3 continuations (the groups of readout C); (b) f_start >= 1, (c) f_start < 1, with
f_start the uncapped witness fraction of the start incumbent (hzn_split.f_uncapped, T4 log), as in readout C.
hzn1 per k: D_k (se over starts), per-start D_k sign counts and median, share of sum |D_k| held by the start with the
  largest |D_k|, icc and icc of calls 2..k (bootstrap se over starts, 1,000 draws, seed 0), zero share, catch-up slope
  (CR1 by start), mean v_k. k = 1: icc and slope are not defined (call t0 + 1 is shared by a sibling's 3 continuations).
hzn2 per k (unit r): L_k = teacher sibling's continuation mean - mean of the 3 own siblings; L_best,k = teacher minus the
  own sibling ranked best on continuation 1, both on continuations 2-3 (hzn2_readout.py definitions).
episodes: per family, f of the incumbent at calls 5 / 10 / 20 / 40 (median, quartiles over feasible episodes) and the
  per-call rate of f gain in calls 1-10 / 11-20 / 21-40: pooled sum of df_c / number of calls, over the calls c <= the
  episode's calls used whose incumbent before the call is feasible (df_c = f_c - f_{c-1}); restricted to calls with
  f_{c-1} < 1 or f_{c-1} >= 1; se clustered by problem. --wit v4 replaces the better witness by the train-style better
  witness stored in the v4.1 held-out files (witnesses_private.better.v4_better_objective; T2 held-out has v4 witnesses).
witness: per family and file, the ordinary-to-better gap (relative gap |o - b| / |o|, log gap |ln(b / o)|) and, where
  v4_better_objective is stored, the record better witness on the train-style scale (its f with the v4 better).

  PYTHONPATH=<harness>:<dir of hzn_readout.py, hzn2_readout.py, hzn_split.py> python readout_e.py --mode ... --out P
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import statistics
from collections import Counter, defaultdict

from dopt.replay import read_log
from dopt.score import trajectory

from hzn_readout import N_CONT, N_SIB, cum, d_of, icc_of, icc_se, mean_se, slope, unit_vals, window
from hzn_split import f_uncapped

KS = (1, 2, 3, 4, 6, 8, 10)
UNITS = ("r", "rS")
SMALL = 10
FAMS = ("T1", "T2", "T3", "T4")
BANDS = ((1, 10), (11, 20), (21, 40))


def load_problems(files):
    prob = {}
    for fn in files:
        for line in open(fn, encoding="utf-8"):
            if line.strip():
                p = json.loads(line)
                prob[p["problem_id"]] = p
    return prob


def patched(h, prob, t4_log, wit=None):
    p = dict(h["problem"])
    p["witnesses_private"] = copy.deepcopy(prob["witnesses_private"])
    p["objective"] = dict(prob["objective"])
    if t4_log and h["problem_id"].startswith("T4"):
        p["objective"]["q_scale"] = "log"
    if wit == "v4":
        b = p["witnesses_private"]["better"]
        if isinstance(b, dict) and "v4_better_objective" in b:
            p["witnesses_private"]["better"] = {"objective": b["v4_better_objective"]}
    return p


def fseries(recs, prob, t4_log, wit=None):
    h = recs[0]
    tr = trajectory([dict(h, problem=patched(h, prob, t4_log))] + [r for r in recs[1:] if r.get("type") != "footer"])
    pw = patched(h, prob, t4_log, wit)
    log = pw["objective"].get("q_scale") == "log"
    nonpos = sum(1 for o in tr["objective"] if o is not None and log and o <= 0)
    return [None if o is None else f_uncapped(o, pw) for o in tr["objective"]], tr, nonpos


def signs(x):
    pos = sum(1 for v in x if v > 1e-12)
    neg = sum(1 for v in x if v < -1e-12)
    tot = sum(abs(v) for v in x)
    top = max(range(len(x)), key=lambda j: abs(x[j])) if x else None
    return {"pos": pos, "nil": len(x) - pos - neg, "neg": neg, "median": statistics.median(x) if x else None,
            "top_share": None if tot <= 1e-15 else abs(x[top]) / tot, "top_index": top}


# ------------------------------------------------------------------ hzn

def load_hzn(run, starts_path, prob):
    starts = {int(e["s"]): e for e in (json.loads(l) for l in open(starts_path, encoding="utf-8") if l.strip())}
    series, f0 = {}, {}
    for s, e in sorted(starts.items()):
        if e["phase"] != "improve":
            continue
        for i in range(N_SIB):
            mp = os.path.join(run, "A", f"s{s:03d}_i{i}.meta")
            am = json.load(open(mp)) if os.path.exists(mp) else {}
            if not am.get("end") or am.get("calls_made", 0) < 1:
                continue
            t0 = int(am["start_calls"])
            for m in range(N_CONT):
                bp = os.path.join(run, "B", f"s{s:03d}_i{i}_m{m}.meta")
                bm = json.load(open(bp)) if os.path.exists(bp) else {}
                if not bm.get("end"):
                    continue
                recs = read_log(os.path.join(run, "B", f"s{s:03d}_i{i}_m{m}.jsonl"))[0]
                win, _ = window(recs, prob[e["problem_id"]], t0, float(e["s_P"]))
                series[(s, i, m)] = {u: cum(unit_vals(win, u)) for u in UNITS}
                if s not in f0 and i >= 1:
                    f0[s] = fseries(recs, prob[e["problem_id"]], True)[0][t0]
    groups = [s for s in sorted(starts) if s in f0 and all((s, i, m) in series for i in range(N_SIB) for m in range(N_CONT))]
    return starts, series, f0, groups


def hzn1_rows(ss, series, u, starts):
    rows = []
    for k in KS:
        gv = [[[series[(s, i, m)][u][k - 1] for m in range(N_CONT)] for i in range(N_SIB)] for s in ss]
        g1 = [[[series[(s, i, m)][u][0] for m in range(N_CONT)] for i in range(N_SIB)] for s in ss]
        rest = [[[v - v1 for v, v1 in zip(row, row1)] for row, row1 in zip(g, h)] for g, h in zip(gv, g1)]
        D = [d_of(g) for g in gv]
        dm, dse = mean_se(D)
        sg = signs(D)
        sg["top_problem"] = None if sg["top_index"] is None else starts[ss[sg["top_index"]]]["problem_id"]
        zm, zse = mean_se([sum(1 for row in g for v in row if abs(v) <= 1e-12) / (N_SIB * N_CONT) for g in gv])
        vm, vse = mean_se([sum(v for row in g for v in row) / (N_SIB * N_CONT) for g in gv])
        row = {"k": k, "n": len(ss), "D": dm, "D_se": dse, **sg, "zero": zm, "zero_se": zse, "mean": vm, "mean_se": vse,
               "icc": None, "icc_se": None, "icc_2k": None, "icc_2k_se": None, "slope": None, "slope_se": None}
        if k >= 2 and len(ss) >= 2:
            row["icc"], row["icc_se"] = icc_of(gv), icc_se(gv)
            row["icc_2k"], row["icc_2k_se"] = icc_of(rest), icc_se(rest)
            gx = [[h[i][0] for i in range(N_SIB) for _ in range(N_CONT)] for h in g1]
            gy = [[v for row in r for v in row] for r in rest]
            row["slope"], row["slope_se"] = slope(gx, gy)
        rows.append(row)
    return rows


def hzn2_rows(ss, series, u):
    rows = []
    for k in KS:
        v = lambda s, i, m: series[(s, i, m)][u][k - 1]
        mi = lambda s, i: sum(v(s, i, m) for m in range(N_CONT)) / N_CONT
        L, Lb = [], []
        for s in ss:
            L.append(mi(s, 0) - sum(mi(s, i) for i in range(1, N_SIB)) / 3)
            probe = {i: v(s, i, 0) for i in range(1, N_SIB)}
            top = max(probe.values())
            best = [i for i, x in probe.items() if abs(x - top) <= 1e-12]
            held = lambda i: (v(s, i, 1) + v(s, i, 2)) / 2
            Lb.append(held(0) - sum(held(i) for i in best) / len(best))
        lm, lse = mean_se(L)
        bm, bse = mean_se(Lb)
        sl, sb = signs(L), signs(Lb)
        rows.append({"k": k, "n": len(ss), "L": lm, "L_se": lse, "L_pos": sl["pos"], "L_zero": sl["nil"], "L_neg": sl["neg"],
                     "L_median": sl["median"], "L_best": bm, "L_best_se": bse, "Lb_pos": sb["pos"], "Lb_zero": sb["nil"],
                     "Lb_neg": sb["neg"], "Lb_median": sb["median"]})
    return rows


def run_hzn(a):
    prob = load_problems(a.problems)
    starts, series, f0, groups = load_hzn(a.run, a.starts, prob)
    hi = [s for s in groups if f0[s] >= 1 - 1e-12]
    lo = [s for s in groups if f0[s] < 1 - 1e-12]
    cells = {"(b) f_start >= 1": hi, "(c) f_start < 1": lo}
    fam_hi = Counter(starts[s]["family_id"] for s in hi)
    if a.mode == "hzn1":
        for f, n in sorted(fam_hi.items()):
            if n >= SMALL:
                cells[f"(b) f_start >= 1, {f}"] = [s for s in hi if starts[s]["family_id"] == f]
    res = {"mode": a.mode, "groups": len(groups), "families_b": dict(sorted(fam_hi.items())),
           "families_c": dict(sorted(Counter(starts[s]["family_id"] for s in lo).items())), "cells": {}}
    for name, ss in cells.items():
        c = {"n": len(ss), "families": dict(sorted(Counter(starts[s]["family_id"] for s in ss).items()))}
        units = UNITS if a.mode == "hzn1" else ("r",)
        for u in units:
            c[u] = hzn1_rows(ss, series, u, starts) if a.mode == "hzn1" else hzn2_rows(ss, series, u)
        res["cells"][name] = c
    return res


# ------------------------------------------------------------------ episodes

def pct(x, p):
    x = sorted(x)
    if not x:
        return None
    j = (len(x) - 1) * p
    lo, hi = math.floor(j), math.ceil(j)
    return x[lo] + (x[hi] - x[lo]) * (j - lo)


def ratio_se(ys, ns):
    N, Y, G = sum(ns), sum(ys), len(ns)
    if N == 0:
        return None, None
    R = Y / N
    if G < 2:
        return R, None
    e = [y - R * n for y, n in zip(ys, ns)]
    return R, math.sqrt(G / (G - 1) * sum(v * v for v in e)) / N


def run_episodes(a):
    prob = load_problems(a.problems)
    res = {"mode": "episodes", "arms": {}}
    for spec in a.arm:
        name, pat, wit = (spec.split("=") + [""])[:3]
        eps, nonpos = {}, 0
        for fn in sorted(glob.glob(pat, recursive=True)):
            pid = os.path.basename(fn).split("__")[0]
            if pid not in prob:
                continue
            recs = read_log(fn)[0]
            ff, tr, npos = fseries(recs, prob[pid], a.t4_log, wit or None)
            nonpos += npos
            B, cu = tr["B"], min(tr["calls_used"], tr["B"])
            calls = [(c, ff[c - 1], ff[c] - ff[c - 1]) for c in range(1, cu + 1) if ff[c - 1] is not None]
            eps[pid] = {"f": ff, "B": B, "calls": calls}
        arm = {"files": pat, "wit": wit or "file", "n": len(eps), "nonpositive_log_objectives": nonpos, "cells": {}}
        for cell in ("all",) + FAMS:
            ss = [p for p in sorted(eps) if cell == "all" or p.startswith(cell)]
            r = {"n": len(ss), "f_at": {}, "rate": {}}
            for c in (5, 10, 20, 40):
                v = [eps[p]["f"][c] for p in ss if eps[p]["f"][c] is not None]
                r["f_at"][c] = {"n": len(v), "q1": pct(v, .25), "median": pct(v, .5), "q3": pct(v, .75)}
            for lo, hi in BANDS:
                for reg, ok in (("all", lambda f: True), ("f<1", lambda f: f < 1 - 1e-12), ("f>=1", lambda f: f >= 1 - 1e-12)):
                    ys, ns = [], []
                    for p in ss:
                        sel = [d for c, f, d in eps[p]["calls"] if lo <= c <= hi and ok(f)]
                        if sel:
                            ys.append(sum(sel))
                            ns.append(len(sel))
                    R, se = ratio_se(ys, ns)
                    r["rate"][f"{lo}-{hi}|{reg}"] = {"rate": R, "se": se, "calls": sum(ns), "problems": len(ns)}
            arm["cells"][cell] = r
        res["arms"][name] = arm
    return res


# ------------------------------------------------------------------ witnesses

def run_witness(a):
    out = {"mode": "witness", "sets": {}}
    by_name, files = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    for spec in a.wfile:
        name, fn = spec.split("=", 1)
        rows = by_name[name]
        files[name].append(fn)
        for line in open(fn, encoding="utf-8"):
            if not line.strip():
                continue
            p = json.loads(line)
            w = p["witnesses_private"]
            o, b = float(w["ordinary"]["objective"]), float(w["better"]["objective"])
            v4b = w["better"].get("v4_better_objective") if isinstance(w["better"], dict) else None
            mn = p["objective"]["direction"] == "min"
            r = {"pid": p["problem_id"], "o": o, "b": b, "rel_gap": abs(o - b) / abs(o) if o else None,
                 "log_gap": abs(math.log(b / o)) if o > 0 and b > 0 else None, "v4_better": v4b}
            if v4b is not None:
                b4 = float(v4b)
                r["v4_rel_gap"] = abs(o - b4) / abs(o)
                r["v4_log_gap"] = abs(math.log(b4 / o)) if b4 > 0 and o > 0 else None
                pp = {"witnesses_private": {"ordinary": {"objective": o}, "better": {"objective": b4}},
                      "objective": dict(p["objective"])}
                r["record_better_on_v4_scale"] = f_uncapped(b, pp)
                pl = copy.deepcopy(pp)
                pl["objective"]["q_scale"] = "linear"
                r["record_better_on_v4_scale_linear"] = f_uncapped(b, pl)
            rows[p["problem_id"][:2]].append(r)
    for name, rows in by_name.items():
        out["sets"][name] = {"file": ", ".join(files[name]), "families": {}}
        for fam, rr in sorted(rows.items()):
            d = {"n": len(rr)}
            for k in ("rel_gap", "log_gap", "v4_rel_gap", "v4_log_gap", "record_better_on_v4_scale",
                      "record_better_on_v4_scale_linear"):
                v = [x[k] for x in rr if x.get(k) is not None]
                if v:
                    d[k] = {"n": len(v), "q1": pct(v, .25), "median": pct(v, .5), "q3": pct(v, .75), "min": min(v), "max": max(v)}
            d["per_problem"] = rr
            out["sets"][name]["families"][fam] = d
    return out


# ------------------------------------------------------------------ md

def g(x, n=4, sign=True):
    if x is None:
        return "–"
    return f"{x:+.{n}f}" if sign else f"{x:.{n}f}"


def write_md(res, path):
    L = []
    if res["mode"] == "hzn1":
        L += [f"# Readout E item 1: hzn1, units r and rS, by f_start (improve groups {res['groups']}; (b) families "
              f"{res['families_b']}; (c) families {res['families_c']}; cells under {SMALL} starts not split)", ""]
        for name, c in res["cells"].items():
            for u in UNITS:
                L += [f"## {name}, unit {u} (n {c['n']}; {c['families']})", "",
                      "| k | D_k (se) | D_k signs +/0/- | median D_k | largest start's share of sum abs D (problem) | icc (se) | "
                      "icc calls 2..k (se) | zero | slope (se) | mean v_k (se) |", "|---" * 10 + "|"]
                for r in c[u]:
                    L.append(f"| {r['k']} | {g(r['D'])} ({g(r['D_se'], 4, False)}) | {r['pos']}/{r['nil']}/{r['neg']} | "
                             f"{g(r['median'])} | {g(r['top_share'], 2, False)} ({r['top_problem']}) | "
                             f"{g(r['icc'], 2)} ({g(r['icc_se'], 2, False)}) | {g(r['icc_2k'], 2)} ({g(r['icc_2k_se'], 2, False)}) | "
                             f"{g(r['zero'], 2, False)} | {g(r['slope'], 2)} ({g(r['slope_se'], 2, False)}) | "
                             f"{g(r['mean'])} ({g(r['mean_se'], 4, False)}) |")
                L.append("")
    elif res["mode"] == "hzn2":
        L += [f"# Readout E item 2: hzn2, unit r, by f_start (improve groups {res['groups']}; (b) families "
              f"{res['families_b']}; (c) families {res['families_c']})", ""]
        for name, c in res["cells"].items():
            L += [f"## {name} (n {c['n']}; {c['families']})", "",
                  "| k | L_k (se) | L signs +/0/- | median L | L_best,k (se) | L_best signs +/0/- | median L_best |",
                  "|---|---|---|---|---|---|---|"]
            for r in c["r"]:
                L.append(f"| {r['k']} | {g(r['L'])} ({g(r['L_se'], 4, False)}) | {r['L_pos']}/{r['L_zero']}/{r['L_neg']} | "
                         f"{g(r['L_median'])} | {g(r['L_best'])} ({g(r['L_best_se'], 4, False)}) | "
                         f"{r['Lb_pos']}/{r['Lb_zero']}/{r['Lb_neg']} | {g(r['Lb_median'])} |")
            L.append("")
    elif res["mode"] == "episodes":
        L += ["# Readout E item 3: f of the incumbent and per-call rate of f gain", ""]
        for name, arm in res["arms"].items():
            L += [f"## {name} (better witness: {arm['wit']}; {arm['n']} episodes; non-positive objectives under log "
                  f"{arm['nonpositive_log_objectives']}; files {arm['files']})", "",
                  "| cell (n) | f at 5: median [q1, q3] (n) | f at 10 | f at 20 | f at 40 |", "|---|---|---|---|---|"]
            for cell, r in arm["cells"].items():
                L.append(f"| {cell} ({r['n']}) | " + " | ".join(
                    f"{g(r['f_at'][c]['median'], 3)} [{g(r['f_at'][c]['q1'], 3)}, {g(r['f_at'][c]['q3'], 3)}] ({r['f_at'][c]['n']})"
                    for c in (5, 10, 20, 40)) + " |")
            L += ["", "per-call rate of f gain (se; calls, problems):", "",
                  "| cell | calls | all feasible calls | calls at f < 1 | calls at f >= 1 |", "|---|---|---|---|---|"]
            for cell, r in arm["cells"].items():
                for lo, hi in BANDS:
                    L.append(f"| {cell} | {lo}-{hi} | " + " | ".join(
                        (lambda x: f"{g(x['rate'])} ({g(x['se'], 4, False)}; {x['calls']}, {x['problems']})")(r["rate"][f"{lo}-{hi}|{reg}"])
                        for reg in ("all", "f<1", "f>=1")) + " |")
            L.append("")
    else:
        L += ["# Readout E item 4: ordinary-to-better witness gaps", "",
              "rel gap = |o - b| / |o|; log gap = |ln(b / o)|; v4 = the train-style better witness stored in the v4.1 "
              "files; record better on v4 scale = f of the record better witness with the v4 better (family scale; "
              "T4 log, others linear) and with linear scale", ""]
        for name, s in res["sets"].items():
            L += [f"## {name} ({s['file']})", "", "| family (n) | quantity | median [q1, q3] | min | max |", "|---|---|---|---|---|"]
            for fam, d in s["families"].items():
                for k in ("rel_gap", "log_gap", "v4_rel_gap", "v4_log_gap", "record_better_on_v4_scale",
                          "record_better_on_v4_scale_linear"):
                    if k in d:
                        x = d[k]
                        L.append(f"| {fam} ({d['n']}) | {k} | {x['median']:.3f} [{x['q1']:.3f}, {x['q3']:.3f}] | "
                                 f"{x['min']:.3f} | {x['max']:.3f} |")
            L.append("")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("hzn1", "hzn2", "episodes", "witness"), required=True)
    ap.add_argument("--run")
    ap.add_argument("--starts")
    ap.add_argument("--arm", action="append", default=[], help="NAME=GLOB[=v4]")
    ap.add_argument("--wfile", action="append", default=[], help="NAME=problem file")
    ap.add_argument("--problems", action="append", default=[])
    ap.add_argument("--t4-log", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"hzn1": run_hzn, "hzn2": run_hzn, "episodes": run_episodes, "witness": run_witness}[a.mode](a)
    with open(a.out + ".json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    write_md(res, a.out + ".md")
    print(json.dumps({"mode": a.mode, "out": a.out}))


if __name__ == "__main__":
    main()
