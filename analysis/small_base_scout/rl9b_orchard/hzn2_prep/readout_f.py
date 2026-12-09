"""Readout F (coordinator 12-08 19:50): move-class profile, step size, use of feedback, targeting, end designs and deep
gains, from stored episodes only (CPU). This file builds the per-decision table (mode table) and the F1 / F2 / F3 / F6
aggregations from it (mode agg).

Episode sets (seed 0): train = the 200 v4 train problems, Flash teacher (hzn2/teacher_v4) and cs3 (pool_v1_9b
episodes); held-out = the 40 held-out problems, cs3, run2 g40, run2k g32, 27B g24 (readout D's files).

F0 move classes (verb -> class; a decision's class is the class shared by all its sub-actions, MULTI when they differ,
NONE when no action was parsed):
  T1  SET_W, SET_L, SET_M (integer multiplier), SET_BIAS, SET_CC, SET_RZ          SIZING
  T2  MOVE_CP (one CST coefficient), SET_LE_RADIUS                                  SIZING
      SCALE_THICKNESS (one scalar on all thickness coefficients), SET_CAMBER (max camber, position: all camber
      coefficients)                                                                 SIZING, flagged global
  T3  SET_RADIUS SIZING; SET_MATERIAL SELECTION; INSTALL_MEMBER, REMOVE_MEMBER STRUCTURE; MOVE_JOINT PLACEMENT
  T4  PLACE, MOVE_SINK PLACEMENT; ROTATE PLACEMENT (discrete, flagged); REMOVE_SPREADER STRUCTURE; SET_REGION_K SIZING;
      ADD_SPREADER by the parent design's cell: empty -> STRUCTURE, same material -> SIZING (thickness), other
      material -> SELECTION
Per-decision quantities (charged calls numbered c = 1..B as in readout D; uncharged decisions carry the next call's
band):
  phase   of the incumbent before the call: infeasible / feasible with train-style f < 1 / f >= 1 (f = hzn_split
          f_uncapped, T4 log; train-style better witness = the v4 better witness: v4_better_objective on held-out,
          the file's on train)
  hit     improve phases: the call's design is feasible and strictly better than the incumbent; infeasible phase: the
          held state improves by rank (feasible, or lower total violation V, hzn_readout.viol)
  r       r3h call reward (hzn_readout.reward) with s_P = dopt_rl.reward.objective_scale and pool_r3h_9b family units
  df      f(incumbent after) - f(incumbent before), feasible phases only: record better witness on held-out (the file's),
          train-style on train (the file's, which is the v4 better)
  infeas  the call evaluated a design that is infeasible (kind solve with result infeasible, or kind divergence) while
          the incumbent was feasible
  element / direction  from the design diff against the parent node: element = the first two keys of each changed leaf
          (T1 params.<name>, T2 upper|lower.<i>, T3 r|installed|mat.<member>, offset.<joint>, T4 components|sinks|
          spreader|k.<id>); direction = sign of each numeric change
  step    SIZING leaves only: T1 |ln(new / old)|; T2 |new - old| / max(|old|, .02); T3 radius |ln(new / old)|;
          T4 k and same-material spreader thickness |ln(new / old)|; a decision's step = median over its SIZING leaves

  PYTHONPATH=<harness>:<impl_r2>:<hzn_split dir> python readout_f.py table --set NAME=POLICY=GLOB=train|heldout ...
      --problems F ... --units pool_r3h_9b/family_units.json --out PREFIX
  python readout_f.py agg --table PREFIX.jsonl --out PREFIX
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics
from collections import Counter, defaultdict

FAMS = ("T1", "T2", "T3", "T4")
BANDS = ((1, 5), (6, 10), (11, 20), (21, 40))
PHASES = ("infeasible", "f<1", "f>=1")
CLASSES = ("SIZING", "STRUCTURE", "PLACEMENT", "SELECTION", "MULTI", "NONE")
NODESIGN = ("refused", "malformed", "unfinished")
SMALL = 30
VERB_CLASS = {
    "T1": {"SET_W": "SIZING", "SET_L": "SIZING", "SET_M": "SIZING", "SET_BIAS": "SIZING", "SET_CC": "SIZING",
           "SET_RZ": "SIZING", "MATCH": "MULTI"},
    "T2": {"MOVE_CP": "SIZING", "SET_LE_RADIUS": "SIZING", "SCALE_THICKNESS": "SIZING", "SET_CAMBER": "SIZING"},
    "T3": {"SET_RADIUS": "SIZING", "SET_MATERIAL": "SELECTION", "INSTALL_MEMBER": "STRUCTURE",
           "REMOVE_MEMBER": "STRUCTURE", "MOVE_JOINT": "PLACEMENT"},
    "T4": {"PLACE": "PLACEMENT", "MOVE_SINK": "PLACEMENT", "ROTATE": "PLACEMENT", "REMOVE_SPREADER": "STRUCTURE",
           "SET_REGION_K": "SIZING", "ADD_SPREADER": None},
}
EPS = 1e-12


def band_of(c):
    for lo, hi in BANDS:
        if lo <= c <= hi:
            return f"{lo}-{hi}"
    return None


# ------------------------------------------------------------------ table

def subs_of(act):
    if isinstance(act, dict) and "bundle" in act:
        return [s for s in act["bundle"] if isinstance(s, list) and s]
    if isinstance(act, list) and act and isinstance(act[0], str):
        return [act]
    return []


def sub_class(fam, s, parent):
    v = s[0]
    if fam == "T4" and v == "ADD_SPREADER":
        cell, mat = str(s[1]), str(s[2]) if len(s) > 2 else None
        cur = ((parent or {}).get("spreader") or {}).get(cell)
        if cur is None:
            return "STRUCTURE"
        return "SIZING" if str(cur[0]) == mat else "SELECTION"
    return VERB_CLASS.get(fam, {}).get(v, "OTHER:" + v)


def flatten(x, pre=()):
    out = {}
    if isinstance(x, dict):
        if not x:
            out[pre] = None
        for k, v in x.items():
            out.update(flatten(v, pre + (str(k),)))
    elif isinstance(x, list):
        if not x:
            out[pre] = None
        for i, v in enumerate(x):
            out.update(flatten(v, pre + (str(i),)))
    else:
        out[pre] = x
    return out


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def diff(fam, pd, cd):
    """Changed leaves: {path: (old, new)} with path = tuple of keys."""
    a, b = flatten(pd or {}), flatten(cd or {})
    out = {}
    for k in set(a) | set(b):
        x, y = a.get(k), b.get(k)
        if isnum(x) and isnum(y):
            if abs(float(x) - float(y)) > 1e-12 * max(1.0, abs(float(x))):
                out[k] = (x, y)
        elif x != y:
            out[k] = (x, y)
    return out


def sizing_leaf(fam, path, ch, pd, cd):
    """Relative step of a SIZING leaf, or None when the leaf is not a sizing quantity."""
    x, y = ch
    if not (isnum(x) and isnum(y)):
        return None
    x, y = float(x), float(y)
    if fam == "T2":
        return abs(y - x) / max(abs(x), 0.02)
    if fam == "T1" and path[0] == "params":
        pass
    elif fam == "T3" and path[0] == "r":
        pass
    elif fam == "T4" and path[0] == "k":
        pass
    elif fam == "T4" and path[0] == "spreader" and len(path) == 3 and path[2] == "1":
        pm = ((pd or {}).get("spreader") or {}).get(path[1])
        cm = ((cd or {}).get("spreader") or {}).get(path[1])
        if not (pm and cm and str(pm[0]) == str(cm[0])):
            return None
    else:
        return None
    if x > 0 and y > 0:
        return abs(math.log(y / x))
    return None


def episode_rows(fn, prob, units, wit_tr, set_name, policy):
    from dopt.replay import read_log
    from dopt_rl.reward import objective_scale
    from hzn_readout import Held, reward
    from readout_e import fseries

    recs = read_log(fn)[0]
    h = recs[0]
    pid = h["problem_id"]
    fam = pid[:2]
    ff_tr, tr, _ = fseries(recs, prob, True, wit_tr)
    ff_rec, _, _ = fseries(recs, prob, True, None)
    d = prob["objective"]["direction"]
    B = int(h["budget_B"])
    held = Held(d, len(h["problem"].get("constraints") or []))
    s_p = objective_scale(prob, units.get(fam))
    nodes = {}
    for r in recs:
        if r.get("type") == "supplied":
            held.add(r["node"]["result"])
            nodes[r["node"]["id"]] = r["node"]
    rows, calls, seen_keys, seen_designs = [], 0, set(), []
    for t, r in enumerate(recs):
        if r.get("type") != "decision":
            continue
        o = r["outcome"]
        ch = bool(o.get("charged"))
        if ch:
            calls += 1
            if calls > B:
                break
        c = calls if ch else calls + 1
        if c > B:
            break
        before = held.state()
        f_b = ff_tr[c - 1] if c - 1 < len(ff_tr) else None
        phase = "infeasible" if not before[0] else ("f>=1" if f_b is not None and f_b >= 1 - EPS else "f<1")
        node = r.get("node") if o["kind"] in ("solve", "divergence", "archive") else None
        par_id = o.get("parent") if o.get("parent") is not None else (r.get("parsed") or {}).get("parent")
        parent = nodes.get(par_id, {}).get("design") if par_id is not None else None
        ss = subs_of(o.get("action"))
        cls_set = sorted({sub_class(fam, s, parent) for s in ss})
        cls = "NONE" if not cls_set else (cls_set[0] if len(cls_set) == 1 else "MULTI")
        row = {"set": set_name, "policy": policy, "fam": fam, "pid": pid, "t": t, "kind": o["kind"], "charged": ch,
               "call": c if ch else None, "band": band_of(c), "phase": phase, "cls": cls, "sub_cls": cls_set,
               "n_sub": len(ss), "verbs": sorted({s[0] for s in ss}), "global": any(s[0] in ("SCALE_THICKNESS", "SET_CAMBER")
                                                                                   for s in ss)}
        design = node.get("design") if node else None
        res = node.get("result") if node else None
        if ch and node is not None:
            held.add(res)
        after = held.state()
        if ch:
            row["r"] = reward(before, after, d, s_p)
            if before[0]:
                row["hit"] = bool(after[1] is not None and (after[1] < before[1] - EPS * max(1, abs(before[1]))
                                                            if d == "min" else after[1] > before[1] + EPS * max(1, abs(before[1]))))
            else:
                row["hit"] = bool(after[0] or after[1] < before[1] - 1e-12)
            fa_tr = ff_tr[c] if c < len(ff_tr) else None
            fa_rec = ff_rec[c] if c < len(ff_rec) else None
            fb_rec = ff_rec[c - 1] if c - 1 < len(ff_rec) else None
            row["f_before"] = f_b
            row["df_tr"] = None if (f_b is None or fa_tr is None) else fa_tr - f_b
            row["df_rec"] = None if (fb_rec is None or fa_rec is None) else fa_rec - fb_rec
            row["infeas"] = bool(before[0] and ((o["kind"] == "solve" and res is not None and not res.get("feasible"))
                                                or o["kind"] == "divergence"))
        if design is not None:
            dd = diff(fam, parent, design) if parent is not None else {}
            el = sorted({".".join(p[:2]) for p in dd})
            dirs = {}
            for p, (x, y) in dd.items():
                e = ".".join(p[:2])
                if isnum(x) and isnum(y):
                    dirs.setdefault(e, set()).add(".".join(p[2:]) + ("+" if y > x else "-"))
                else:
                    dirs.setdefault(e, set()).add("set:" + json.dumps(y)[:40])
            steps = [s for p, chg in dd.items() if (s := sizing_leaf(fam, p, chg, parent, design)) is not None]
            row["elements"] = el
            row["dirs"] = {e: sorted(v) for e, v in dirs.items()}
            row["step"] = statistics.median(steps) if steps else None
            row["n_changed"] = len(dd)
            key = node.get("key")
            row["repeat_exact"] = key in seen_keys if key is not None else None
            flat = {p: v for p, v in flatten(design).items()}
            near = False
            for f2 in seen_designs:
                if f2.keys() != flat.keys():
                    continue
                ok = True
                for p, v in flat.items():
                    w = f2[p]
                    if isnum(v) and isnum(w):
                        if abs(float(v) - float(w)) > 0.01 * max(abs(float(w)), 1e-9):
                            ok = False
                            break
                    elif v != w:
                        ok = False
                        break
                if ok:
                    near = True
                    break
            row["repeat_near"] = near and not row["repeat_exact"]
            if key is not None:
                seen_keys.add(key)
            seen_designs.append(flat)
            nodes[node["id"]] = node
        elif o["kind"] == "revisit":
            row["repeat_exact"] = True
        rows.append(row)
    return rows


def run_table(a):
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from readout_e import load_problems
    prob = load_problems(a.problems)
    units = json.load(open(a.units))
    n = Counter()
    with open(a.out + ".jsonl", "w", encoding="utf-8") as fo:
        for spec in a.set:
            set_name, policy, pat, kind = spec.split("=")
            wit_tr = "v4" if kind == "heldout" else None
            for fn in sorted(glob.glob(pat, recursive=True)):
                pid = os.path.basename(fn).split("__")[0]
                if pid not in prob:
                    continue
                for row in episode_rows(fn, prob[pid], units, wit_tr, set_name, policy):
                    fo.write(json.dumps(row) + "\n")
                n[(set_name, policy)] += 1
    print(json.dumps({"episodes": {f"{k[0]}|{k[1]}": v for k, v in n.items()}}))


# ------------------------------------------------------------------ aggregation

def mean(x):
    x = [v for v in x if v is not None]
    return sum(x) / len(x) if x else None


def g(x, n=3, sign=False):
    if x is None:
        return "–"
    return f"{x:+.{n}f}" if sign else f"{x:.{n}f}"


def f1(rows):
    """Cells family x set x policy x band x phase over charged decisions."""
    cells = defaultdict(list)
    for r in rows:
        if r["charged"]:
            cells[(r["fam"], r["set"], r["policy"], r["band"], r["phase"])].append(r)
    out = []
    for k in sorted(cells):
        rr = cells[k]
        n = len(rr)
        share = Counter(r["cls"] for r in rr)
        hits = [r for r in rr if r.get("hit")]
        rec = {"fam": k[0], "set": k[1], "policy": k[2], "band": k[3], "phase": k[4], "n": n, "small": n < SMALL,
               "share": {c: share.get(c, 0) / n for c in CLASSES}, "hit": len(hits) / n,
               "r_per_hit": mean([r["r"] for r in hits]), "df_per_hit": mean([r["df_rec"] for r in hits]),
               "infeas": (sum(1 for r in rr if r.get("infeas")) / n) if k[4] != "infeasible" else None,
               "refused": sum(1 for r in rr if r["kind"] == "refused") / n,
               "malformed": sum(1 for r in rr if r["kind"] == "malformed") / n,
               "unfinished": sum(1 for r in rr if r["kind"] == "unfinished") / n, "by_class": {}}
        for c in CLASSES:
            cc = [r for r in rr if r["cls"] == c]
            if cc:
                ch = [r for r in cc if r.get("hit")]
                rec["by_class"][c] = {"n": len(cc), "hit": len(ch) / len(cc), "r_per_hit": mean([r["r"] for r in ch]),
                                      "df_per_hit": mean([r["df_rec"] for r in ch])}
        out.append(rec)
    return out


def write_f1(res, path):
    L = ["# Readout F1: move-class profile per family x policy x call band x phase (charged decisions)", "",
         "Phase = the incumbent before the call: infeasible / feasible below the train-style better witness (f < 1) / "
         "at or past it (f >= 1). hit = the call beats the incumbent (feasible phases: feasible and strictly better; "
         "infeasible phase: feasible, or lower total violation). r = r3h call reward per hit; df = f gain per hit with "
         "the record better witness on held-out and the train-style (file) witness on train, feasible phases only. "
         "infeas = share of calls that evaluated an infeasible design (or diverged) while the incumbent was feasible. "
         f"Cells under {SMALL} decisions are marked small (*).", ""]
    for fam in FAMS:
        L += [f"## {fam}", "",
              "| set | policy | band | phase | n | SIZ | STR | PLA | SEL | MULTI | NONE | hit | r/hit | df/hit | infeas | refused | malformed |",
              "|---" * 17 + "|"]
        for r in res:
            if r["fam"] != fam:
                continue
            s = r["share"]
            L.append(f"| {r['set']} | {r['policy']} | {r['band']} | {r['phase']} | {r['n']}{'*' if r['small'] else ''} | "
                     + " | ".join(g(s[c], 2) for c in CLASSES)
                     + f" | {g(r['hit'], 2)} | {g(r['r_per_hit'])} | {g(r['df_per_hit'], 3, True)} | {g(r['infeas'], 2)} | "
                       f"{g(r['refused'], 2)} | {g(r['malformed'], 2)} |")
        L += ["", f"### {fam} by class (n, hit, r/hit, df/hit)", "",
              "| set | policy | band | phase | " + " | ".join(CLASSES) + " |", "|---" * (4 + len(CLASSES)) + "|"]
        for r in res:
            if r["fam"] != fam:
                continue
            cells = []
            for c in CLASSES:
                b = r["by_class"].get(c)
                cells.append("–" if not b else f"{b['n']}{'*' if b['n'] < SMALL else ''}: {g(b['hit'], 2)}, {g(b['r_per_hit'])}, "
                                                f"{g(b['df_per_hit'], 3, True)}")
            L.append(f"| {r['set']} | {r['policy']} | {r['band']} | {r['phase']} | " + " | ".join(cells) + " |")
        L.append("")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def f0_table(rows):
    v = defaultdict(Counter)
    for r in rows:
        if r["charged"]:
            for verb in r["verbs"]:
                v[(r["fam"], verb)][r["set"] + "|" + r["policy"]] += 1
    multi = defaultdict(Counter)
    for r in rows:
        if r["charged"] and r["cls"] == "MULTI":
            multi[r["fam"]]["+".join(r["sub_cls"])] += 1
    return {"verbs": {f"{k[0]} {k[1]}": dict(c) for k, c in sorted(v.items())},
            "multi_mixes": {f: dict(c.most_common(8)) for f, c in sorted(multi.items())}}


POLS = (("train", "teacher"), ("train", "cs3"), ("heldout", "cs3"), ("heldout", "run2_g40"), ("heldout", "run2k_g32"),
        ("heldout", "rl27b_g24"))
PGROUP = {"infeasible": "repair", "f<1": "improve", "f>=1": "improve"}


def pctl(x, p):
    x = sorted(x)
    if not x:
        return None
    j = (len(x) - 1) * p
    lo, hi = math.floor(j), math.ceil(j)
    return x[lo] + (x[hi] - x[lo]) * (j - lo)


def gain_of(r):
    return r["r"] if r["phase"] == "infeasible" else r["df_rec"]


def hit_stats(rr):
    h = [r for r in rr if r.get("hit")]
    return {"n": len(rr), "hit": len(h) / len(rr) if rr else None, "gain": mean([gain_of(r) for r in h]),
            "r": mean([r["r"] for r in h])}


def f2(rows):
    """SIZING step size: per family, tercile cutpoints over the pure-SIZING calls of the compared policies (train:
    teacher + cs3; held-out: the four arms); per policy x phase group x tercile and per band median step."""
    out = {"cuts": {}, "cells": []}
    siz = [r for r in rows if r["charged"] and r["cls"] == "SIZING" and r.get("step") is not None]
    for fam in FAMS:
        for st in ("train", "heldout"):
            xs = [r["step"] for r in siz if r["fam"] == fam and r["set"] == st]
            cuts = (pctl(xs, 1 / 3), pctl(xs, 2 / 3))
            out["cuts"][f"{fam}|{st}"] = cuts
            for s2, pol in POLS:
                if s2 != st:
                    continue
                pr = [r for r in siz if r["fam"] == fam and r["set"] == st and r["policy"] == pol]
                for pg in ("repair", "improve"):
                    gr = [r for r in pr if PGROUP[r["phase"]] == pg]
                    if not gr:
                        continue
                    rec = {"fam": fam, "set": st, "policy": pol, "group": pg, "n": len(gr),
                           "median_step": pctl([r["step"] for r in gr], .5),
                           "median_step_hits": pctl([r["step"] for r in gr if r.get("hit")], .5),
                           "median_step_nohit": pctl([r["step"] for r in gr if not r.get("hit")], .5),
                           "band_median": {b: pctl([r["step"] for r in gr if r["band"] == b], .5)
                                           for b in ("1-5", "6-10", "11-20", "21-40")},
                           "band_n": {b: sum(1 for r in gr if r["band"] == b) for b in ("1-5", "6-10", "11-20", "21-40")},
                           "terciles": {}}
                    for k, (lo, hi) in enumerate(((-1, cuts[0]), (cuts[0], cuts[1]), (cuts[1], math.inf))):
                        tr = [r for r in gr if (r["step"] > lo if k else r["step"] >= 0) and r["step"] <= hi]
                        rec["terciles"][f"t{k + 1}"] = hit_stats(tr)
                    out["cells"].append(rec)
    return out


def rel_dir(a, b):
    """Next decision b relative to decision a: repeat (same element, same direction), reverse (same element, other
    direction or value), element (other element, same class), class (other class)."""
    ea, eb = set(a.get("elements") or []), set(b.get("elements") or [])
    common = ea & eb
    if not common:
        return "element" if a["cls"] == b["cls"] else "class"
    for e in common:
        da, db = set(a["dirs"].get(e, [])), set(b["dirs"].get(e, []))
        for x in da:
            if x.startswith("set:"):
                if x not in db:
                    return "reverse"
                continue
            opp = x[:-1] + ("-" if x.endswith("+") else "+")
            if opp in db:
                return "reverse"
        if not (da & db):
            return "reverse"
    return "repeat"


def f3(rows):
    eps = defaultdict(list)
    for r in rows:
        eps[(r["set"], r["policy"], r["fam"], r["pid"])].append(r)
    after_hit, after_miss = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    reps = defaultdict(lambda: Counter())
    runs = defaultdict(list)
    enders = defaultdict(Counter)
    for (st, pol, fam, pid), rr in eps.items():
        ch = [r for r in rr if r["charged"]]
        key = (fam, st, pol)
        reps[key]["episodes"] += 1
        reps[key]["charged"] += len(ch)
        reps[key]["revisit_uncharged"] += sum(1 for r in rr if not r["charged"] and r["kind"] == "revisit")
        reps[key]["exact_charged"] += sum(1 for r in ch if r.get("repeat_exact") and "elements" in r)
        reps[key]["near_charged"] += sum(1 for r in ch if r.get("repeat_near"))
        for a, b in zip(ch, ch[1:]):
            if "elements" not in a:
                continue
            pg = PGROUP[a["phase"]]
            cat = "nodesign" if "elements" not in b else rel_dir(a, b)
            (after_hit if a.get("hit") else after_miss)[key + (pg,)][cat].append(b)
        run, start = 0, None
        for r in ch:
            if r.get("hit"):
                if run:
                    runs[key].append(run)
                    enders[key][r["cls"]] += 1
                run = 0
            else:
                run += 1
        if run:
            runs[key].append(run)
            enders[key]["(episode end)"] += 1
    out = {"after_hit": [], "after_miss": [], "repeats": [], "runs": []}
    for name, src in (("after_hit", after_hit), ("after_miss", after_miss)):
        for k in sorted(src):
            tot = sum(len(v) for v in src[k].values())
            out[name].append({"fam": k[0], "set": k[1], "policy": k[2], "group": k[3], "n": tot,
                              "cats": {c: {"share": len(v) / tot, **hit_stats(v)} for c, v in sorted(src[k].items())}})
    for k in sorted(reps):
        c = reps[k]
        out["repeats"].append({"fam": k[0], "set": k[1], "policy": k[2], **dict(c),
                               "revisit_per_ep": c["revisit_uncharged"] / c["episodes"],
                               "exact_charged_per_ep": c["exact_charged"] / c["episodes"],
                               "near_charged_per_ep": c["near_charged"] / c["episodes"]})
    for k in sorted(runs):
        longest, lend = [], Counter()
        for (st, pol, fam, pid), rr in eps.items():
            if (fam, st, pol) != k:
                continue
            run, best, best_end = 0, 0, None
            ch = [r for r in rr if r["charged"]]
            for j, r in enumerate(ch):
                if r.get("hit"):
                    run = 0
                    continue
                run += 1
                if run > best:
                    best = run
                    nxt = ch[j + 1] if j + 1 < len(ch) else None
                    best_end = "(episode end)" if nxt is None else (nxt["cls"] if nxt.get("hit") else None)
            longest.append(best)
            lend[(best_end or "(episode end)") if best else "(no miss)"] += 1
        out["runs"].append({"fam": k[0], "set": k[1], "policy": k[2], "episodes": len(longest),
                            "longest_median": pctl(longest, .5), "longest_q1": pctl(longest, .25),
                            "longest_q3": pctl(longest, .75), "longest_max": max(longest),
                            "runs_ge5": sum(1 for x in runs[k] if x >= 5), "ended_by": dict(enders[k].most_common()),
                            "longest_ended_by": dict(lend.most_common())})
    return out


def f6(rows):
    """Calls at or past the train-style better witness (phase f >= 1): per class n, hit, df/hit, share of the summed
    df; SIZING by step tercile (F2 cuts)."""
    out = []
    for fam in FAMS:
        for st, pol in POLS:
            rr = [r for r in rows if r["charged"] and r["fam"] == fam and r["set"] == st and r["policy"] == pol
                  and r["phase"] == "f>=1"]
            if not rr:
                continue
            tot = sum(r["df_rec"] or 0 for r in rr if r.get("hit"))
            rec = {"fam": fam, "set": st, "policy": pol, "n": len(rr), "df_sum": tot, "classes": {}}
            for c in CLASSES:
                cc = [r for r in rr if r["cls"] == c]
                if cc:
                    s = hit_stats(cc)
                    s["df_share"] = (sum(r["df_rec"] or 0 for r in cc if r.get("hit")) / tot) if tot > 0 else None
                    rec["classes"][c] = s
            out.append(rec)
    return out


def write_f2_f3_f6(r2, r3, r6, path):
    L = ["# Readout F2 / F3 / F6", "",
         "## F2: SIZING step size (pure-SIZING charged calls with a design)", "",
         "Step: T1 |ln(new/old)|, T2 |new - old| / max(|old|, .02), T3 radius |ln(new/old)|, T4 k and same-material "
         "spreader thickness |ln(new/old)|; per decision the median over its SIZING leaves. Terciles: cut points per "
         "family over the compared policies (train: teacher + cs3; held-out: the four arms). gain/hit: r in repair, "
         f"df (record witness on held-out, train-style on train) in improve. * = under {SMALL}.", "",
         "Tercile cut points: " + "; ".join(f"{k} {g(v[0])} / {g(v[1])}" for k, v in r2["cuts"].items()), "",
         "| family | set | policy | group | n | median step (hits / no-hit) | median step by band 1-5 / 6-10 / 11-20 / 21-40 | "
         "t1: n, hit, gain/hit | t2 | t3 |", "|---" * 10 + "|"]
    for c in r2["cells"]:
        t = c["terciles"]
        L.append(f"| {c['fam']} | {c['set']} | {c['policy']} | {c['group']} | {c['n']} | {g(c['median_step'])} "
                 f"({g(c['median_step_hits'])} / {g(c['median_step_nohit'])}) | "
                 + " / ".join(f"{g(c['band_median'][b])}{'*' if c['band_n'][b] < SMALL else ''}" for b in c["band_median"]) + " | "
                 + " | ".join(f"{t[k]['n']}{'*' if t[k]['n'] < SMALL else ''}: {g(t[k]['hit'], 2)}, {g(t[k]['gain'])}"
                              for k in ("t1", "t2", "t3")) + " |")
    L += ["", "## F3 (a, b): the next charged call after a hit / after a no-gain call", "",
          "Categories of the next call against the call before it: repeat = same element, same direction; reverse = "
          "same element, other direction or value; element = other element, same class; class = other class; "
          "nodesign = refused / malformed / unfinished. Cell: share, then the next call's hit rate (n). group = phase "
          "of the first call (repair = infeasible incumbent).", ""]
    cats = ("repeat", "reverse", "element", "class", "nodesign")
    for name in ("after_hit", "after_miss"):
        L += [f"### {name.replace('_', ' ')}", "", "| family | set | policy | group | n | " + " | ".join(cats) + " |",
              "|---" * (5 + len(cats)) + "|"]
        for c in r3[name]:
            cells = []
            for k in cats:
                v = c["cats"].get(k)
                cells.append("–" if not v else f"{g(v['share'], 2)}, hit {g(v['hit'], 2)} ({v['n']}{'*' if v['n'] < SMALL else ''})")
            L.append(f"| {c['fam']} | {c['set']} | {c['policy']} | {c['group']} | {c['n']} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## F3 (c): repeats of an evaluated design, per episode", "",
          "revisit = exact repeat answered from the record, uncharged; exact charged = a charged call whose design key "
          "was already evaluated; near = every numeric leaf within 1% of an earlier evaluated design, same discrete "
          "values, not exact.", "",
          "| family | set | policy | episodes | revisits (uncharged) / ep | exact charged / ep | near charged / ep |",
          "|---|---|---|---|---|---|---|"]
    for c in r3["repeats"]:
        L.append(f"| {c['fam']} | {c['set']} | {c['policy']} | {c['episodes']} | {g(c['revisit_per_ep'], 2)} | "
                 f"{g(c['exact_charged_per_ep'], 2)} | {g(c['near_charged_per_ep'], 2)} |")
    L += ["", "## F3 (d): longest run of charged calls without a hit, and the class of the hit that ends a run", "",
          "| family | set | policy | episodes | longest run median [q1, q3] (max) | longest run ended by (episodes) | "
          "runs of 5+ | any run ended by |", "|---|---|---|---|---|---|---|---|"]
    for c in r3["runs"]:
        L.append(f"| {c['fam']} | {c['set']} | {c['policy']} | {c['episodes']} | {g(c['longest_median'], 1)} "
                 f"[{g(c['longest_q1'], 1)}, {g(c['longest_q3'], 1)}] ({c['longest_max']}) | "
                 + ", ".join(f"{k} {v}" for k, v in c["longest_ended_by"].items()) + f" | {c['runs_ge5']} | "
                 + ", ".join(f"{k} {v}" for k, v in c["ended_by"].items()) + " |")
    L += ["", "## F6: calls at or past the train-style better witness (f >= 1): which classes produce the gains", "",
          "Cell: n, hit rate, df/hit, share of the policy's summed df at f >= 1.", "",
          "| family | set | policy | n | summed df | " + " | ".join(CLASSES[:5]) + " |", "|---" * 10 + "|"]
    for c in r6:
        cells = []
        for k in CLASSES[:5]:
            v = c["classes"].get(k)
            cells.append("–" if not v else f"{v['n']}{'*' if v['n'] < SMALL else ''}: {g(v['hit'], 2)}, {g(v['gain'], 3, True)}, "
                                           f"{g(v['df_share'], 2)}")
        L.append(f"| {c['fam']} | {c['set']} | {c['policy']} | {c['n']} | {g(c['df_sum'], 2)} | " + " | ".join(cells) + " |")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def run_agg(a):
    rows = [json.loads(l) for l in open(a.table, encoding="utf-8") if l.strip()]
    r2, r3, r6 = f2(rows), f3(rows), f6(rows)
    with open(a.out + "_f236.json", "w", encoding="utf-8") as fh:
        json.dump({"f2": r2, "f3": r3, "f6": r6}, fh, indent=1)
    write_f2_f3_f6(r2, r3, r6, a.out + "_f236.md")
    res = f1(rows)
    with open(a.out + "_f1.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    write_f1(res, a.out + "_f1.md")
    with open(a.out + "_f0.json", "w", encoding="utf-8") as fh:
        json.dump(f0_table(rows), fh, indent=1)
    print(json.dumps({"rows": len(rows), "f1_cells": len(res)}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("table", "agg"))
    ap.add_argument("--set", action="append", default=[], help="SET=POLICY=GLOB=train|heldout")
    ap.add_argument("--problems", action="append", default=[])
    ap.add_argument("--units")
    ap.add_argument("--table")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    (run_table if a.mode == "table" else run_agg)(a)


if __name__ == "__main__":
    main()
