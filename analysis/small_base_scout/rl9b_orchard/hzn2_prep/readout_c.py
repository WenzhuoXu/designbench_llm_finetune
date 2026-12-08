"""Readout C (coordinator 12-08 16:50): the hzn and whole-episode quantities on the uncapped witness fraction f, so the
starts and episodes that q caps at 1 become visible. CPU only, existing files.

f (the witness fraction before q's clip; q = .5 + .5 clip(f, 0, 1) while feasible, 0 while infeasible):
  min objective (T1 power, T3 mass, T4 added cost): f = (o - x) / (o - b); max objective (T2 L/D): f = (x - o) / (b - o)
  with o, b the ordinary and better witness objectives of the problem file; T4 with q_scale log uses ln o, ln b, ln x.
  f = 1 at the better witness, 0 at the ordinary one, > 1 past the better witness, < 0 below the ordinary one; it is
  undefined while no feasible design is held. The unit is the problem's own witness gap, so f compares positions
  relative to the two witnesses, not physical amounts, across problems.
Modes:
  hzn1     improve starts, fS = w_c df_c (w_c as hzn_readout); D_k, icc, zero, slope, rate (hzn_split.hzn1_cell) for
           all / f_start >= 1 / f_start < 1, and f_start >= 1 by start call bin and stall bin; in f_start >= 1 the
           distribution of f_start, f after 10 calls and df_10 = f[t0 + 10] - f[t0] per continuation
  hzn2     improve starts, L_k and L_best,k (hzn2_readout definitions) in fS; call-1 classes in f_start >= 1
  episodes teacher vs cs3 on the 200 train problems (episode files of readout A) or one arm on held-out problems:
           f at calls 10/20/30/40, final f, share ending f > 1, q = 1 share of calls and first call at q = 1
T4: hzn modes use log (the hzn readouts' rule); episodes use the problem file's q_scale unless --t4-log forces log.

  PYTHONPATH=<harness>:<dir of hzn_readout.py, hzn2_readout.py, hzn_split.py> python readout_c.py --mode ... --out P
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import Counter, defaultdict

from dopt.replay import read_log
from dopt.score import trajectory

from hzn_readout import N_CONT, N_SIB, cum, mean_se
from hzn2_readout import REFUSED, first_call
from hzn_split import call_bin, f_uncapped, hzn1_cell, stall_bin, start_features

SMALL = 10
KS2 = (1, 2, 4, 8, 10)


def patched(h, prob, t4_log):
    p = dict(h["problem"])
    p["witnesses_private"] = prob["witnesses_private"]
    p["objective"] = dict(prob["objective"])
    if t4_log and h["problem_id"].startswith("T4"):
        p["objective"]["q_scale"] = "log"
    return p


def fseries(recs, prob, t4_log):
    h = recs[0]
    p = patched(h, prob, t4_log)
    tr = trajectory([dict(h, problem=p)] + [r for r in recs[1:] if r.get("type") != "footer"])
    ff = [None if o is None else f_uncapped(o, p) for o in tr["objective"]]
    return ff, tr["q"], tr["B"], tr["first_feasible_call"]


def pct(x, p):
    if not x:
        return None
    x = sorted(x)
    return x[min(len(x) - 1, max(0, int(math.ceil(p * len(x))) - 1))]


def dist(x):
    return {"n": len(x), "mean": mean_se(x)[0], "median": pct(x, .5), "p90": pct(x, .9),
            "min": min(x) if x else None, "max": max(x) if x else None}


def load_problems(files):
    prob = {}
    for fn in files:
        for line in open(fn, encoding="utf-8"):
            if line.strip():
                p = json.loads(line)
                prob[p["problem_id"]] = p
    return prob


# ------------------------------------------------------------------ hzn

def load_hzn(a, prob):
    starts = {int(e["s"]): e for e in (json.loads(l) for l in open(a.starts, encoding="utf-8") if l.strip())}
    series, df1, d10, f10, feat, call1 = {}, {}, {}, {}, {}, {}
    for s, e in sorted(starts.items()):
        if e["phase"] != "improve":
            continue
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
                ff, q, B, _ = fseries(recs, prob[e["problem_id"]], True)
                win = []
                for c in range(t0 + 1, t0 + 11):
                    w = 0.3 + 0.7 * (B - c + 1) / B
                    ok = c <= B and ff[c] is not None and ff[c - 1] is not None
                    win.append(w * (ff[c] - ff[c - 1]) if ok else 0.0)
                series[(s, i, m)] = cum(win)
                c10 = min(t0 + 10, B)
                d10[(s, i, m)] = ff[c10] - ff[t0]
                f10[(s, i, m)] = ff[c10]
                if m == 0:
                    df1[(s, i)] = ff[t0 + 1] - ff[t0]
                    call1[(s, i)] = first_call(recs, int(e["upto"]))
                if s not in feat and i >= 1:
                    feat[s] = start_features(recs, prob[e["problem_id"]], t0)
                    feat[s]["f_start"] = ff[t0]
    groups = [s for s in sorted(starts) if s in feat and starts[s]["phase"] == "improve"
              and all((s, i, m) in series for i in range(N_SIB) for m in range(N_CONT))]
    return starts, series, df1, d10, f10, feat, call1, groups


def l_rows(ss, series):
    rows = []
    for k in KS2:
        v = lambda s, i, m: series[(s, i, m)][k - 1]
        mi = lambda s, i: sum(v(s, i, m) for m in range(N_CONT)) / N_CONT
        L, Lb, T, O = [], [], [], []
        for s in ss:
            own = sum(mi(s, i) for i in range(1, N_SIB)) / 3
            L.append(mi(s, 0) - own)
            T.append(mi(s, 0))
            O.append(own)
            probe = {i: v(s, i, 0) for i in range(1, N_SIB)}
            top = max(probe.values())
            best = [i for i, x in probe.items() if abs(x - top) <= 1e-12]
            held = lambda i: (v(s, i, 1) + v(s, i, 2)) / 2
            Lb.append(held(0) - sum(held(i) for i in best) / len(best))
        lm, lse = mean_se(L)
        bm, bse = mean_se(Lb)
        rows.append({"k": k, "n": len(ss), "L": lm, "L_se": lse, "L_best": bm, "L_best_se": bse,
                     "teacher": mean_se(T)[0], "own": mean_se(O)[0]})
    return rows


def run_hzn(a):
    prob = load_problems(a.problems)
    starts, series, df1, d10, f10, feat, call1, groups = load_hzn(a, prob)
    hi = [s for s in groups if feat[s]["f_start"] >= 1 - 1e-12]
    lo = [s for s in groups if feat[s]["f_start"] < 1 - 1e-12]
    cells = {"all improve": groups, "f_start >= 1": hi, "f_start < 1": lo}
    if a.mode == "hzn1":
        for b in ("0-9", "10-19", "20-30"):
            cells[f"f_start >= 1, call {b}"] = [s for s in hi if call_bin(feat[s]["t0"]) == b]
        for b in ("0-1", "2-4", ">=5"):
            cells[f"f_start >= 1, stall {b}"] = [s for s in hi if stall_bin(feat[s]["stall"]) == b]
    res = {"mode": a.mode, "groups": len(groups), "cells": {}, "families": {}}
    for name, ss in cells.items():
        fam = Counter(starts[s]["family_id"] for s in ss)
        if not ss:
            res["cells"][name] = {"n": 0}
            continue
        if a.mode == "hzn1":
            cell = hzn1_cell(ss, series, df1)
        else:
            cell = {"rows": l_rows(ss, series)}
            ct, co = Counter(), Counter()
            for s in ss:
                for i in range(N_SIB):
                    o = call1.get((s, i))
                    c = "refused" if o is None or o["kind"] in REFUSED else "hit" if df1[(s, i)] > 1e-12 else "no_gain"
                    (ct if i == 0 else co)[c] += 1
            cell["call1_teacher"] = {k: v / len(ss) for k, v in sorted(ct.items())}
            cell["call1_own"] = {k: v / (3 * len(ss)) for k, v in sorted(co.items())}
        cell["n"] = len(ss)
        cell["families"] = dict(sorted(fam.items()))
        cell["f_start"] = dist([feat[s]["f_start"] for s in ss])
        own = range(1, N_SIB) if a.mode == "hzn2" else range(N_SIB)
        dd = [d10[(s, i, m)] for s in ss for i in own for m in range(N_CONT)]
        mv = [x for x in dd if x > 1e-12]
        cell["d10_all"] = dist(dd)
        cell["d10_movers"] = dist(mv)
        cell["movers"] = {"continuations": len(mv), "of": len(dd),
                          "starts_with_a_mover": sum(1 for s in ss if any(d10[(s, i, m)] > 1e-12 for i in own
                                                                         for m in range(N_CONT)))}
        cell["f10"] = dist([f10[(s, i, m)] for s in ss for i in own for m in range(N_CONT)])
        res["cells"][name] = cell
    return res


# ------------------------------------------------------------------ episodes

def run_episodes(a):
    prob = load_problems(a.problems)
    arms = {}
    for spec in a.arm:
        name, d, pat = spec.split("=", 2)
        eps = {}
        for fn in sorted(glob.glob(os.path.join(d, "**", pat), recursive=True)):
            pid = os.path.basename(fn).split("__")[0]
            if pid not in prob:
                continue
            recs = read_log(fn)[0]
            ff, q, B, ffc = fseries(recs, prob[pid], a.t4_log)
            q1 = [c for c in range(1, B + 1) if q[c] >= 1 - 1e-12]
            eps[pid] = {"f": ff, "q": q, "B": B, "ffc": ffc, "q1_share": len(q1) / B,
                        "q1_first": q1[0] if q1 else None, "scale": patched(recs[0], prob[pid], a.t4_log)["objective"].get("q_scale", "linear")}
        arms[name] = eps
    names = list(arms)
    pids = sorted(set.intersection(*[set(arms[n]) for n in names]))
    res = {"mode": "episodes", "arms": names, "n": len(pids), "t4_log": a.t4_log, "cells": {}, "per_problem": {}}
    for cell in ("all", "T1", "T2", "T3", "T4"):
        ss = pids if cell == "all" else [p for p in pids if p.startswith(cell)]
        r = {"n": len(ss), "scale": dict(Counter(arms[names[0]][p]["scale"] for p in ss))}
        for n in names:
            E = arms[n]
            x = {}
            for c in (10, 20, 30, 40):
                v = [E[p]["f"][c] for p in ss if E[p]["f"][c] is not None]
                x[f"f{c}"] = dist(v)
            fin = [E[p]["f"][E[p]["B"]] for p in ss if E[p]["f"][E[p]["B"]] is not None]
            above = [v for v in fin if v > 1 + 1e-12]
            x["final_above1_share"] = len(above) / len(ss) if ss else None
            x["final_above1"] = dist(above)
            x["never_feasible"] = sum(1 for p in ss if E[p]["f"][E[p]["B"]] is None)
            x["q1_share"] = mean_se([E[p]["q1_share"] for p in ss])
            fc = [E[p]["q1_first"] for p in ss if E[p]["q1_first"] is not None]
            x["q1_first"] = dist([float(v) for v in fc])
            x["q1_by"] = {c: sum(1 for v in fc if v <= c) for c in (10, 20, 40)}
            r[n] = x
        if len(names) == 2:
            A, Bm = arms[names[0]], arms[names[1]]
            both = [p for p in ss if A[p]["f"][A[p]["B"]] is not None and Bm[p]["f"][Bm[p]["B"]] is not None]
            d = [A[p]["f"][A[p]["B"]] - Bm[p]["f"][Bm[p]["B"]] for p in both]
            m, se = mean_se(d)
            r["final_diff"] = {"n": len(d), "mean": m, "se": se, "median": pct(d, .5),
                               "W": sum(1 for v in d if v > 1e-12), "L": sum(1 for v in d if v < -1e-12)}
        res["cells"][cell] = r
    for p in pids:
        res["per_problem"][p] = {n: {"q1_share": arms[n][p]["q1_share"], "q1_first": arms[n][p]["q1_first"],
                                     "f_final": arms[n][p]["f"][arms[n][p]["B"]], "ffc": arms[n][p]["ffc"]}
                                 for n in names}
    return res


# ------------------------------------------------------------------ md

def g(x, n=3):
    return "–" if x is None else f"{x:+.{n}f}"


def dmd(d, n=3):
    if not d or not d.get("n"):
        return "n 0"
    t = " TOO SMALL" if d["n"] < SMALL else ""
    return (f"n {d['n']}{t}: mean {g(d['mean'], n)}, median {g(d['median'], n)}, p90 {g(d['p90'], n)}, "
            f"min {g(d['min'], n)}, max {g(d['max'], n)}")


def write_md(res, path):
    L = [f"# Readout C, mode {res['mode']}", ""]
    if res["mode"] in ("hzn1", "hzn2"):
        L.append(f"improve groups {res['groups']}; unit fS = w_c df_c (T4 log); cells under {SMALL} starts marked")
        for name, c in res["cells"].items():
            if not c.get("n"):
                L += ["", f"## {name}: n 0"]
                continue
            t = " TOO SMALL" if c["n"] < SMALL else ""
            L += ["", f"## {name} (n {c['n']}{t}; families {c['families']})", ""]
            if res["mode"] == "hzn1":
                L += ["| k | D_k (se) | icc (se) | zero | slope (se) | rate (se) | mean v_k |", "|---|---|---|---|---|---|---|"]
                for r in c["rows"]:
                    L.append(f"| {r['k']} | {g(r['D'], 4)} ({g(r['D_se'], 4)}) | {g(r['icc'], 2)} ({g(r['icc_se'], 2)}) | "
                             f"{r['zero']:.2f} | {g(r['slope'], 2)} ({g(r['slope_se'], 2)}) | {g(r['rate'], 4)} "
                             f"({g(r['rate_se'], 4)}) | {g(r['v'], 4)} |")
            else:
                L += ["| k | L (se) | L_best (se) | teacher | own |", "|---|---|---|---|---|"]
                for r in c["rows"]:
                    L.append(f"| {r['k']} | {g(r['L'], 4)} ({g(r['L_se'], 4)}) | {g(r['L_best'], 4)} "
                             f"({g(r['L_best_se'], 4)}) | {g(r['teacher'], 4)} | {g(r['own'], 4)} |")
                L.append(f"\ncall 1: teacher {json.dumps({k: round(v, 2) for k, v in c['call1_teacher'].items()})}; "
                         f"own {json.dumps({k: round(v, 2) for k, v in c['call1_own'].items()})}")
            L += ["", f"- f_start: {dmd(c['f_start'])}", f"- f after 10 calls: {dmd(c['f10'])}",
                  f"- df_10 all continuations: {dmd(c['d10_all'])}", f"- df_10 among movers: {dmd(c['d10_movers'])}",
                  f"- movers: {c['movers']['continuations']} of {c['movers']['of']} continuations; "
                  f"{c['movers']['starts_with_a_mover']} of {c['n']} starts have one"]
    else:
        names = res["arms"]
        L.append(f"arms {names}; problems {res['n']}; T4 forced log: {res['t4_log']}")
        for cell, r in res["cells"].items():
            t = " TOO SMALL" if r["n"] < SMALL else ""
            L += ["", f"## {cell} (n {r['n']}{t}; q_scale {r['scale']})", ""]
            for n in names:
                x = r[n]
                L += [f"### {n}", ""] + [f"- f at call {c}: {dmd(x[f'f{c}'])}" for c in (10, 20, 30, 40)]
                L += [f"- never feasible: {x['never_feasible']}; ending f > 1: {x['final_above1_share']:.2f}; "
                      f"among those: {dmd(x['final_above1'])}",
                      f"- share of calls at q = 1: {g(x['q1_share'][0])} (se {g(x['q1_share'][1])}); first call at q = 1: "
                      f"{dmd(x['q1_first'], 1)}; reached by call 10/20/40: {x['q1_by'][10]}/{x['q1_by'][20]}/{x['q1_by'][40]}", ""]
            if "final_diff" in r:
                d = r["final_diff"]
                L.append(f"- final f, {names[0]} - {names[1]} (both feasible, n {d['n']}): mean {g(d['mean'])} "
                         f"(se {g(d['se'])}), median {g(d['median'])}, W/L {d['W']}/{d['L']}")
        if len(names) == 1:
            L += ["", "## per problem", "", "| problem | q = 1 share | first call at q = 1 | final f | first feasible call |",
                  "|---|---|---|---|---|"]
            for p, v in res["per_problem"].items():
                x = v[names[0]]
                L.append(f"| {p} | {x['q1_share']:.3f} | {x['q1_first']} | {g(x['f_final'])} | {x['ffc']} |")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("hzn1", "hzn2", "episodes"), required=True)
    ap.add_argument("--run")
    ap.add_argument("--starts")
    ap.add_argument("--arm", action="append", default=[], help="NAME=DIR=GLOB")
    ap.add_argument("--problems", action="append", required=True)
    ap.add_argument("--t4-log", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = run_hzn(a) if a.mode in ("hzn1", "hzn2") else run_episodes(a)
    with open(a.out + ".json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    write_md(res, a.out + ".md")
    print(json.dumps({"mode": a.mode, "out": a.out, "cells": {k: v.get("n") for k, v in res["cells"].items()}}))


if __name__ == "__main__":
    main()
