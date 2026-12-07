"""Step size of incumbent improvements by call window (coordinator 12-07 13:50, owner's question on the 27B RL
policy: more steps, smaller reward per step?). Existing seed-0 held-out episodes only, CPU.

  PYTHONPATH=<repo_meas> python call_steps.py --arm NAME=GLOB ... --problems FILE ... --units T1=..,T2=.. \
        --pair A:B ... --out PREFIX

Per charged call c (1..B), from dopt.score.trajectory with the problems files' witnesses (scale of record):
  q_before = q[c-1], q_after = q[c]; an IMPROVEMENT is a call after which the incumbent objective changed while an
  incumbent already existed (q_before > 0). A FIRST-FEASIBLE call (q_before = 0, q_after > 0) is counted apart.
  size in q        = q_after - q_before (capped at 1 by the q definition)
  size in units    = (objective gain, signed by direction) / s_P, s_P = reward.py objective_scale: |objective of
                     design #0| (reading0) if finite and nonzero, else the first prior_eval, else the family unit
                     (pool_v1_9b/family_units.json)
Windows: calls 1-10, 11-20, 21-30, 31-40. q bins of the incumbent before the call: none (infeasible), < .6,
.6-.8, >= .8. Think tokens: reply.think_tokens of the decision that made the charged call.
Writes PREFIX.json and PREFIX.md.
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
from dopt.score import trajectory

WINS = ((1, 10), (11, 20), (21, 30), (31, 40))
QAT = (5, 10, 20, 30, 40)
QBINS = ("none", "<.6", ".6-.8", ">=.8")


def qbin(q):
    if q <= 0:
        return "none"
    if q < 0.6:
        return "<.6"
    if q < 0.8:
        return ".6-.8"
    return ">=.8"


def s_p(problem, unit):
    cands = [problem.get("reading0")] + [e.get("reading") for e in (problem.get("prior_evals") or [])]
    for rd in cands:
        f = ((rd or {}).get("result") or {}).get("objective")
        if f is not None and math.isfinite(f) and f != 0.0:
            return abs(float(f)), "design0"
    return float(unit), "family_unit"


def episode(recs, prob, units):
    h, foot = recs[0], recs[-1]
    if foot.get("type") != "footer" or foot.get("failed"):
        return None
    pid = h["problem_id"]
    p = copy.deepcopy(h["problem"])
    src = prob.get(pid)
    if src:
        p["witnesses_private"] = src["witnesses_private"]
        p["objective"] = dict(src["objective"])
    fam = pid.split("_")[0]
    scale, s_src = s_p(src or p, units[fam])
    sign = 1.0 if p["objective"]["direction"] == "min" else -1.0      # gain = sign * (before - after)
    recs = [dict(h, problem=p)] + recs[1:]
    tr = trajectory(recs)
    q, obj, B = tr["q"], tr["objective"], tr["B"]
    calls = []
    c = 0
    for r in recs:
        if r["type"] != "decision" or not r["outcome"]["charged"]:
            continue
        c += 1
        if c > B:
            break
        rep = r.get("reply") or {}
        ev = {"c": c, "q0": q[c - 1], "q1": q[c], "kind": r["outcome"]["kind"],
              "think": rep.get("think_tokens"), "forced": 1 if rep.get("forced_close") else 0}
        changed = obj[c] is not None and obj[c] != obj[c - 1]
        ev["first"] = changed and q[c - 1] <= 0
        ev["impr"] = changed and q[c - 1] > 0
        if ev["impr"]:
            ev["dq"] = q[c] - q[c - 1]
            ev["du"] = sign * (obj[c - 1] - obj[c]) / scale
        calls.append(ev)
    return {"pid": pid, "fam": fam, "B": B, "s_P": scale, "s_P_src": s_src,
            "q_at": {k: q[min(k, B)] for k in QAT}, "calls": calls}


def load(pattern, prob, units):
    eps = {}
    for path in sorted(glob.glob(pattern)):
        if path.endswith(".jsonl"):
            for recs in read_log(path):
                e = episode(recs, prob, units)
                if e and e["pid"] not in eps:
                    eps[e["pid"]] = e
    return eps


def mean(x):
    return sum(x) / len(x) if x else None


def med(x):
    return statistics.median(x) if x else None


def se(x):
    return statistics.stdev(x) / math.sqrt(len(x)) if len(x) > 1 else None


def stats(evs):
    imp = [e for e in evs if e["impr"]]
    th_i = [e["think"] for e in imp if e["think"] is not None]
    th_n = [e["think"] for e in evs if not e["impr"] and not e["first"] and e["think"] is not None]
    return {"calls": len(evs), "impr": len(imp), "rate": len(imp) / len(evs) if evs else None,
            "first": sum(e["first"] for e in evs),
            "refused": (sum(e["kind"] == "refused" for e in evs) / len(evs)) if evs else None,
            "dq_mean": mean([e["dq"] for e in imp]), "dq_med": med([e["dq"] for e in imp]),
            "du_mean": mean([e["du"] for e in imp]), "du_med": med([e["du"] for e in imp]),
            "think_impr": mean(th_i), "think_not": mean(th_n), "n_think_impr": len(th_i), "n_think_not": len(th_n)}


def summarise(eps):
    fams = sorted({e["fam"] for e in eps.values()}) + ["all"]
    out = {}
    for f in fams:
        es = [e for e in eps.values() if f == "all" or e["fam"] == f]
        evs = [c for e in es for c in e["calls"]]
        d = {"n": len(es), "win": {}, "qbin": {}, "q_at": {}}
        for a, b in WINS:
            d["win"][f"{a}-{b}"] = stats([c for c in evs if a <= c["c"] <= b])
        for qb in QBINS:
            d["qbin"][qb] = stats([c for c in evs if qbin(c["q0"]) == qb])
        for k in QAT:
            d["q_at"][k] = mean([e["q_at"][k] for e in es])
        d["all"] = stats(evs)
        out[f] = d
    return out


def paired_q(a, b):
    common = sorted(set(a) & set(b))
    fams = sorted({a[p]["fam"] for p in common}) + ["all"]
    out = {}
    for f in fams:
        ps = [p for p in common if f == "all" or a[p]["fam"] == f]
        out[f] = {k: {"mean": mean([a[p]["q_at"][k] - b[p]["q_at"][k] for p in ps]),
                      "se": se([a[p]["q_at"][k] - b[p]["q_at"][k] for p in ps])} for k in QAT}
        out[f]["n"] = len(ps)
    return out


def f(x, nd=3):
    return "–" if x is None else (f"{x:,.0f}" if nd == 0 else f"{x:.{nd}f}")


def write_md(res, path):
    L = ["# Incumbent-improvement step size by call window, held-out seed 0", "",
         "Improvement = a charged call that replaced an existing feasible incumbent (first feasibility counted apart). "
         "dq = q gain at the scale of record (q <= 1); du = objective gain / s_P (reward.py objective_scale). "
         "Pooled over the family's charged calls.", ""]
    for name, s in res["arms"].items():
        L += [f"## {name}", "", "| fam | window | calls | impr rate | first-feas | refused | dq mean | dq median | "
              "du mean | du median | think impr / not |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for fam, d in s.items():
            for w, x in list(d["win"].items()) + [("1-40", d["all"])]:
                L.append(f"| {fam} | {w} | {x['calls']} | {f(x['rate'])} | {x['first']} | {f(x['refused'])} | "
                         f"{f(x['dq_mean'])} | {f(x['dq_med'])} | {f(x['du_mean'], 4)} | {f(x['du_med'], 4)} | "
                         f"{f(x['think_impr'], 0)} / {f(x['think_not'], 0)} |")
        L += ["", "| fam | q@5 | q@10 | q@20 | q@30 | q@40 |", "|---|---|---|---|---|---|"]
        for fam, d in s.items():
            L.append(f"| {fam} | " + " | ".join(f(d["q_at"][k]) for k in QAT) + " |")
        L += ["", "| fam | incumbent q before call | calls | impr rate | dq mean | dq median | du mean | du median | "
              "think impr / not |", "|---|---|---|---|---|---|---|---|---|"]
        for fam, d in s.items():
            for qb, x in d["qbin"].items():
                L.append(f"| {fam} | {qb} | {x['calls']} | {f(x['rate'])} | {f(x['dq_mean'])} | {f(x['dq_med'])} | "
                         f"{f(x['du_mean'], 4)} | {f(x['du_med'], 4)} | {f(x['think_impr'], 0)} / "
                         f"{f(x['think_not'], 0)} |")
        L.append("")
    for key, pr in res["pairs"].items():
        L += [f"## Paired q of the incumbent, {key} (per problem, mean (se))", "",
              "| fam | n | q@5 | q@10 | q@20 | q@30 | q@40 |", "|---|---|---|---|---|---|---|"]
        for fam, d in pr.items():
            L.append(f"| {fam} | {d['n']} | " + " | ".join(f"{f(d[k]['mean'])} ({f(d[k]['se'])})" for k in QAT) + " |")
        L.append("")
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--problems", action="append", required=True)
    ap.add_argument("--units", required=True)
    ap.add_argument("--pair", action="append", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    prob = {}
    for fn in a.problems:
        for l in open(fn, encoding="utf-8"):
            if l.strip():
                p = json.loads(l)
                prob[p["problem_id"]] = p
    units = {k: float(v) for k, v in (x.split("=") for x in a.units.split(","))}
    eps = {}
    for s in a.arm:
        n, pat = s.split("=", 1)
        eps[n] = load(pat, prob, units)
    res = {"n": {k: len(v) for k, v in eps.items()}, "arms": {k: summarise(v) for k, v in eps.items()}, "pairs": {},
           "s_P_src": {k: dict(sorted(defaultdict(int, {}).items())) for k in eps}}
    for k, v in eps.items():
        cnt = defaultdict(int)
        for e in v.values():
            cnt[f"{e['fam']}:{e['s_P_src']}"] += 1
        res["s_P_src"][k] = dict(cnt)
    for pr in a.pair:
        x, y = pr.split(":")
        res["pairs"][f"{x} - {y}"] = paired_q(eps[x], eps[y])
    json.dump(res, open(a.out + ".json", "w"), indent=1, default=str)
    write_md(res, a.out + ".md")
    print(json.dumps({"n": res["n"], "s_P_src": res["s_P_src"]}))


if __name__ == "__main__":
    main()
