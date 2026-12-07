"""Per-family call breakdown of existing held-out episodes (coordinator 12-07 12:25, task 2; CPU only, no generation).

  PYTHONPATH=<repo_meas> python call_breakdown.py --arm NAME=GLOB [--arm ...] --problems FILE [...]
        --ref NAME --out PREFIX

Each arm is a glob of episode files (one seed). Witnesses and objective (with its q_scale, T4 log in heldout_rev2)
come from the problems files, as dopt.rescore does at the scale of record. Per episode, from dopt.score.trajectory:
  ffc        calls until the first feasible design (0 = the supplied start is feasible; never = B + 1 = 41 in
             medians and paired means, reported separately as n_never)
  q_first    q of the incumbent at the first feasible call (>= 0.5), obj_first its objective
  S@P        dopt.score.s_at(q, P) for P = 10, 20, 30, 40
  hits       per charged call in calls 1-20 and 21-40, pooled over episodes:
               feas  = the call ran the solver and returned a feasible design
               impr  = the call replaced the incumbent (a strictly better feasible objective)
               refus = the harness refused the action (charged, no solve)
  think      reply.think_tokens and reply.forced_close per decision, binned by the call index the decision leads to
             (charged calls so far + 1): 1-10, 11-20, 21-30, 31-40; non-charged decisions (revisits) included
Writes PREFIX.json and PREFIX.md. Paired rows: arm minus ref per problem (mean, se, W/T/L).
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import statistics
from collections import defaultdict

from dopt.replay import read_log
from dopt.score import s_at, trajectory

PS = (10, 20, 30, 40)
BINS = ((1, 10), (11, 20), (21, 30), (31, 40))
SOLVE_KINDS = ("solve", "divergence", "archive")


def load_problems(files):
    prob = {}
    for f in files:
        for l in open(f, encoding="utf-8"):
            if l.strip():
                p = json.loads(l)
                prob[p["problem_id"]] = p
    return prob


def episode(recs, prob):
    h, foot = recs[0], recs[-1]
    if foot.get("type") != "footer" or foot.get("failed"):
        return None
    pid = h["problem_id"]
    p = copy.deepcopy(h["problem"])
    if pid in prob:
        p["witnesses_private"] = prob[pid]["witnesses_private"]
        p["objective"] = dict(prob[pid]["objective"])
    recs = [dict(h, problem=p)] + recs[1:]
    tr = trajectory(recs)
    q, obj, B = tr["q"], tr["objective"], tr["B"]
    ffc = tr["first_feasible_call"]
    out = {"pid": pid, "fam": pid.split("_")[0], "B": B, "ffc": ffc,
           "q_first": q[ffc] if ffc is not None else None,
           "obj_first": obj[ffc] if ffc is not None else None,
           "S": {P: s_at(q, P) for P in PS}, "q_B": q[B]}
    win = {w: {"calls": 0, "feas": 0, "impr": 0, "refus": 0} for w in (1, 2)}
    think = {b: [] for b in range(len(BINS))}
    forced = {b: [] for b in range(len(BINS))}
    calls = 0
    for r in recs:
        if r["type"] != "decision":
            continue
        idx = min(calls + 1, B)
        b = (idx - 1) // 10
        rep = r.get("reply") or {}
        if rep.get("think_tokens") is not None and b < len(BINS):
            think[b].append(rep["think_tokens"])
            forced[b].append(1 if rep.get("forced_close") else 0)
        o = r["outcome"]
        if not o["charged"]:
            continue
        calls += 1
        if calls > B:
            break
        w = win[1 if calls <= 20 else 2]
        w["calls"] += 1
        if o["kind"] == "refused":
            w["refus"] += 1
        if o["kind"] in SOLVE_KINDS and r.get("node"):
            res = r["node"]["result"]
            if res["feasible"] and res["objective"] is not None:
                w["feas"] += 1
        if obj[calls] is not None and obj[calls] != obj[calls - 1]:
            w["impr"] += 1
    out["win"] = win
    out["think"] = think
    out["forced"] = forced
    return out


def load_arm(pattern, prob):
    eps = {}
    for path in sorted(glob.glob(pattern)):
        if not path.endswith(".jsonl"):
            continue
        for recs in read_log(path):
            e = episode(recs, prob)
            if e is not None and e["pid"] not in eps:
                eps[e["pid"]] = e
    return eps


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def se(xs):
    return statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else None


def ffc_val(e):
    return e["ffc"] if e["ffc"] is not None else e["B"] + 1


def summarise(eps):
    fams = sorted({e["fam"] for e in eps.values()}) + ["all"]
    out = {}
    for f in fams:
        es = [e for e in eps.values() if f == "all" or e["fam"] == f]
        if not es:
            continue
        reach = [e for e in es if e["ffc"] is not None]
        d = {"n": len(es), "n_never": len(es) - len(reach),
             "ffc_median": statistics.median([ffc_val(e) for e in es]),
             "ffc_mean_reached": mean([e["ffc"] for e in reach]),
             "q_first": mean([e["q_first"] for e in reach]),
             "S": {P: mean([e["S"][P] for e in es]) for P in PS}}
        for w in (1, 2):
            c = sum(e["win"][w]["calls"] for e in es)
            d[f"w{w}"] = {"calls": c, **{k: (sum(e["win"][w][k] for e in es) / c if c else None)
                                         for k in ("feas", "impr", "refus")}}
        d["think"] = {}
        for b in range(len(BINS)):
            t = [x for e in es for x in e["think"][b]]
            fc = [x for e in es for x in e["forced"][b]]
            d["think"][b] = {"n": len(t), "mean": mean(t), "forced": mean(fc)}
        out[f] = d
    return out


def paired(a, b):
    common = sorted(set(a) & set(b))
    fams = sorted({a[p]["fam"] for p in common}) + ["all"]
    out = {}
    for f in fams:
        ps = [p for p in common if f == "all" or a[p]["fam"] == f]
        d = {"n": len(ps)}
        for P in PS:
            x = [a[p]["S"][P] - b[p]["S"][P] for p in ps]
            d[f"S{P}"] = {"mean": mean(x), "se": se(x), "W": sum(v > 1e-9 for v in x),
                          "T": sum(abs(v) <= 1e-9 for v in x), "L": sum(v < -1e-9 for v in x)}
        x = [ffc_val(a[p]) - ffc_val(b[p]) for p in ps]
        d["ffc"] = {"mean": mean(x), "se": se(x), "earlier": sum(v < 0 for v in x),
                    "same": sum(v == 0 for v in x), "later": sum(v > 0 for v in x)}
        both = [p for p in ps if a[p]["q_first"] is not None and b[p]["q_first"] is not None]
        x = [a[p]["q_first"] - b[p]["q_first"] for p in both]
        d["q_first"] = {"n": len(both), "mean": mean(x), "se": se(x)}
        out[f] = d
    return out


def f3(x, nd=3):
    return "–" if x is None else f"{x:.{nd}f}"


def write_md(res, path):
    L = ["# Call breakdown, held-out seed 0", ""]
    L.append("Witnesses and q scale from the measurement's problem files (T4 log). ffc never = 41 in medians "
             "and paired means. Hit rates are per charged call, pooled over episodes.")
    for name, s in res["arms"].items():
        L += ["", f"## {name}", "",
              "| fam | n | never feas | ffc median | ffc mean (reached) | q first feas | S@10 | S@20 | S@30 | S@40 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for f, d in s.items():
            L.append(f"| {f} | {d['n']} | {d['n_never']} | {d['ffc_median']:g} | {f3(d['ffc_mean_reached'], 1)} | "
                     f"{f3(d['q_first'])} | " + " | ".join(f3(d['S'][P]) for P in PS) + " |")
        L += ["", "| fam | calls 1-20 | feas | impr | refused | calls 21-40 | feas | impr | refused |",
              "|---|---|---|---|---|---|---|---|---|"]
        for f, d in s.items():
            L.append(f"| {f} | " + " | ".join(
                f"{d[w]['calls']} | {f3(d[w]['feas'])} | {f3(d[w]['impr'])} | {f3(d[w]['refus'])}"
                for w in ("w1", "w2")) + " |")
        L += ["", "| fam | think 1-10 | 11-20 | 21-30 | 31-40 | forced 1-10 | 11-20 | 21-30 | 31-40 |",
              "|---|---|---|---|---|---|---|---|---|"]
        for f, d in s.items():
            th = d["think"]
            L.append(f"| {f} | " + " | ".join(f3(th[b]["mean"], 0) for b in range(len(BINS))) + " | "
                     + " | ".join(f3(th[b]["forced"], 2) for b in range(len(BINS))) + " |")
    for key, pr in res["pairs"].items():
        L += ["", f"## Paired {key} (per problem)", "",
              "| fam | n | dS@10 | dS@20 | dS@30 | dS@40 (W/T/L) | d ffc (earlier/same/later) | d q first (n) |",
              "|---|---|---|---|---|---|---|---|"]
        for f, d in pr.items():
            c = [f"{f3(d[f'S{P}']['mean'])} ({f3(d[f'S{P}']['se'])})" for P in PS]
            s40 = d["S40"]
            c[-1] += f" {s40['W']}/{s40['T']}/{s40['L']}"
            ff = d["ffc"]
            qf = d["q_first"]
            L.append(f"| {f} | {d['n']} | " + " | ".join(c) +
                     f" | {f3(ff['mean'], 1)} ({f3(ff['se'], 1)}) {ff['earlier']}/{ff['same']}/{ff['later']} | "
                     f"{f3(qf['mean'])} ({f3(qf['se'])}, {qf['n']}) |")
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--problems", action="append", required=True)
    ap.add_argument("--pair", action="append", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    prob = load_problems(a.problems)
    eps = {}
    for s in a.arm:
        name, pat = s.split("=", 1)
        eps[name] = load_arm(pat, prob)
    res = {"n_episodes": {k: len(v) for k, v in eps.items()},
           "arms": {k: summarise(v) for k, v in eps.items()},
           "pairs": {}}
    for pr in a.pair:
        x, y = pr.split(":")
        res["pairs"][f"{x} - {y}"] = paired(eps[x], eps[y])
    res["episodes"] = {k: {p: {kk: vv for kk, vv in e.items() if kk not in ("think", "forced")}
                           for p, e in v.items()} for k, v in eps.items()}
    json.dump(res, open(a.out + ".json", "w"), indent=1, default=str)
    write_md(res, a.out + ".md")
    print(json.dumps(res["n_episodes"]))


if __name__ == "__main__":
    main()
