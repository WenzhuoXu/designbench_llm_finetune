"""Readout F7 (coordinator 12-08 19:50): hzn1 own-sibling groups (100 start states x 4 first actions x 3 continuations,
cs3 policy, train problems). A sibling's first action = the first charged call after the start (call t0 + 1 of its A
log); its label = its move class (readout F0), with SIZING split by step tercile (readout F2 train cut points of the
family). A group qualifies when its 4 complete siblings carry more than one label.

Values: v_k(i, m) as in hzn_readout (window of calls t0+1 .. t0+k on the B log, units r and qS); a sibling's value =
mean over its 3 continuations; k = 2, 5, 8.
Within-group differences, per family x start phase (repair; improve with train-style f_start < 1 or >= 1):
  label contrast  d_L = mean v of the group's siblings labelled L - mean v of its other siblings (groups where L occurs
                  and is not the only label)
  step contrast   among the group's pure-SIZING siblings: mean v of those in the highest tercile present - mean v of
                  those in the lowest tercile present (groups whose SIZING siblings span two terciles or more)
Mean over groups, se = sd / sqrt(n groups); n under 10 marked too small.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dopt.replay import read_log  # noqa: E402
from hzn_readout import N_CONT, N_SIB, cum, unit_vals, window  # noqa: E402
from readout_e import fseries, load_problems  # noqa: E402
from readout_f import diff, sizing_leaf, sub_class, subs_of  # noqa: E402

KS = (2, 5, 8)
UNITS = ("r", "qS")
SMALL = 10


def first_action(recs, t0, fam):
    nodes = {}
    for r in recs:
        if r.get("type") == "supplied":
            nodes[r["node"]["id"]] = r["node"]
    calls = 0
    for r in recs:
        if r.get("type") != "decision":
            continue
        o = r["outcome"]
        node = r.get("node") if o["kind"] in ("solve", "divergence", "archive") else None
        if o.get("charged"):
            calls += 1
        if calls == t0 + 1 and o.get("charged"):
            par_id = o.get("parent") if o.get("parent") is not None else (r.get("parsed") or {}).get("parent")
            parent = (nodes.get(par_id) or {}).get("design")
            ss = subs_of(o.get("action"))
            cl = sorted({sub_class(fam, s, parent) for s in ss})
            cls = "NONE" if not cl else (cl[0] if len(cl) == 1 else "MULTI")
            step = None
            if node is not None and parent is not None and cls == "SIZING":
                dd = diff(fam, parent, node["design"])
                st = [x for p, ch in dd.items() if (x := sizing_leaf(fam, p, ch, parent, node["design"])) is not None]
                step = statistics.median(st) if st else None
            return {"cls": cls, "step": step, "kind": o["kind"]}
        if node is not None:
            nodes[node["id"]] = node
    return None


def mse(x):
    if not x:
        return None, None
    m = sum(x) / len(x)
    if len(x) < 2:
        return m, None
    return m, statistics.stdev(x) / math.sqrt(len(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--starts", required=True)
    ap.add_argument("--problems", action="append", required=True)
    ap.add_argument("--cuts", required=True, help="f_f236.json (F2 cut points)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    prob = load_problems(a.problems)
    cuts = json.load(open(a.cuts))["f2"]["cuts"]
    starts = [json.loads(l) for l in open(a.starts) if l.strip()]
    groups, dropped = [], Counter()
    for e in starts:
        s, pid = int(e["s"]), e["problem_id"]
        fam = pid[:2]
        p = prob[pid]
        sibs, phase = [], None
        for i in range(N_SIB):
            am = json.load(open(os.path.join(a.run, "A", f"s{s:03d}_i{i}.meta")))
            if not am.get("end") or am.get("calls_made", 0) < 1:
                break
            t0 = int(am["start_calls"])
            fa = first_action(read_log(os.path.join(a.run, "A", f"s{s:03d}_i{i}.jsonl"))[0], t0, fam)
            if fa is None:
                break
            vals = {u: {k: [] for k in KS} for u in UNITS}
            for m in range(N_CONT):
                bp = os.path.join(a.run, "B", f"s{s:03d}_i{i}_m{m}")
                bm = json.load(open(bp + ".meta")) if os.path.exists(bp + ".meta") else {}
                if not bm.get("end"):
                    break
                recs = read_log(bp + ".jsonl")[0]
                win, _ = window(recs, p, t0, float(e["s_P"]))
                for u in UNITS:
                    c = cum(unit_vals(win, u))
                    for k in KS:
                        vals[u][k].append(c[k - 1])
                if phase is None:
                    if e["phase"] != "improve":
                        phase = "repair"
                    else:
                        f0 = fseries(recs, p, True)[0][t0]
                        phase = "f>=1" if f0 is not None and f0 >= 1 - 1e-12 else "f<1"
            if len(vals["r"][KS[0]]) < N_CONT:
                break
            lab = fa["cls"]
            if lab == "SIZING" and fa["step"] is not None:
                lo, hi = cuts[f"{fam}|train"]
                fa["terc"] = 1 if fa["step"] <= lo else (2 if fa["step"] <= hi else 3)
                lab = f"SIZING t{fa['terc']}"
            fa["label"] = lab
            fa["v"] = {u: {k: sum(v) / len(v) for k, v in vals[u].items()} for u in UNITS}
            sibs.append(fa)
        if len(sibs) < N_SIB:
            dropped["incomplete"] += 1
            continue
        groups.append({"s": s, "pid": pid, "fam": fam, "phase": phase, "sibs": sibs,
                       "labels": sorted({x["label"] for x in sibs})})
    qual = [gp for gp in groups if len(gp["labels"]) > 1]
    res = {"groups": len(groups), "qualifying": len(qual), "dropped": dict(dropped),
           "by_cell": Counter(f"{gp['fam']}|{gp['phase']}" for gp in groups),
           "qual_by_cell": Counter(f"{gp['fam']}|{gp['phase']}" for gp in qual),
           "label_mix": Counter(x["label"] for gp in groups for x in gp["sibs"]), "cells": {}}
    cells = {}
    for gp in qual:
        for key in (f"{gp['fam']}|{gp['phase']}", f"all|{gp['phase']}", f"{gp['fam']}|all", "all|all"):
            cells.setdefault(key, []).append(gp)
    for key, gs in cells.items():
        out = {"n": len(gs), "labels": {}, "step": {}}
        labs = sorted({x["label"] for gp in gs for x in gp["sibs"]})
        for L in labs:
            for u in UNITS:
                for k in KS:
                    d = []
                    for gp in gs:
                        a_ = [x["v"][u][k] for x in gp["sibs"] if x["label"] == L]
                        b_ = [x["v"][u][k] for x in gp["sibs"] if x["label"] != L]
                        if a_ and b_:
                            d.append(sum(a_) / len(a_) - sum(b_) / len(b_))
                    m, se = mse(d)
                    out["labels"].setdefault(L, {})[f"{u}_v{k}"] = {"d": m, "se": se, "n": len(d)}
        for u in UNITS:
            for k in KS:
                d = []
                for gp in gs:
                    sz = [x for x in gp["sibs"] if x.get("terc")]
                    ts = {x["terc"] for x in sz}
                    if len(ts) < 2:
                        continue
                    hi_, lo_ = max(ts), min(ts)
                    vh = [x["v"][u][k] for x in sz if x["terc"] == hi_]
                    vl = [x["v"][u][k] for x in sz if x["terc"] == lo_]
                    d.append(sum(vh) / len(vh) - sum(vl) / len(vl))
                m, se = mse(d)
                out["step"][f"{u}_v{k}"] = {"d": m, "se": se, "n": len(d)}
        res["cells"][key] = out
    with open(a.out + ".json", "w") as fh:
        json.dump(res, fh, indent=1)
    g = lambda x, n=3: "–" if x is None else f"{x:+.{n}f}"
    Lm = ["# Readout F7: hzn1 own-sibling groups (cs3, train problems)", "",
          f"Groups with all 4 x 3 continuations: {len(groups)} of {len(starts)}; qualifying (siblings' first actions "
          f"carry more than one label): {len(qual)}. Groups per family|phase: "
          + ", ".join(f"{k} {v}" for k, v in sorted(res['by_cell'].items())) + "; qualifying: "
          + ", ".join(f"{k} {v}" for k, v in sorted(res['qual_by_cell'].items())) + ".",
          "", "First-action labels over all complete groups: "
          + ", ".join(f"{k} {v}" for k, v in res["label_mix"].most_common()) + ".", "",
          "Cell: mean within-group difference (se) [n groups]; * = under 10 groups (too small).", ""]
    order = sorted(res["cells"], key=lambda k: (k.split("|")[0] == "all", k))
    for key in order:
        c = res["cells"][key]
        Lm += [f"## {key} ({c['n']} qualifying groups{', too small' if c['n'] < SMALL else ''})", "",
               "| contrast | " + " | ".join(f"{u} v{k}" for u in UNITS for k in KS) + " |", "|---" * (1 + 2 * len(KS)) + "|"]
        rows = [(f"label {L} vs its siblings", v) for L, v in sorted(c["labels"].items())] + [
            ("SIZING highest - lowest step tercile", c["step"])]
        def cellfmt(z):
            if z["n"] == 0:
                return "–"
            se = "–" if z["se"] is None else f"{z['se']:.3f}"
            return f"{g(z['d'])} ({se}) [{z['n']}{'*' if z['n'] < SMALL else ''}]"
        for name, v in rows:
            Lm.append(f"| {name} | " + " | ".join(cellfmt(v[f"{u}_v{k}"]) for u in UNITS for k in KS) + " |")
        Lm.append("")
    with open(a.out + ".md", "w") as fh:
        fh.write("\n".join(Lm) + "\n")
    print(json.dumps({"groups": len(groups), "qualifying": len(qual)}))


if __name__ == "__main__":
    main()
