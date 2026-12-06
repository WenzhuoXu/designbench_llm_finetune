#!/usr/bin/env python3
"""Behaviour readings of episode logs, per arm (method) x family and overall, for the coordinator's "is the trained 9B a
suitable RL starting point" verdict (12-06). Reads existing episodes only. Seed 0 unless --all-seeds.
Columns:
  episodes, decisions
  think tok / decision (mean), closed / budget / im_end shares of decisions (reply.think_end)
  calls used / episode (footer ledger.calls_used, of budget_B), share of episodes ending before the budget
  malformed+unfinished / decision, refused / decision (decision outcome.kind, as meas_table.py)
  improve hit / decision: on improve-start problems (problem.start != "repair"), a decision whose solved node becomes
    the incumbent (decision.incumbent == outcome.node)
  repair ends-feasible: on repair-start problems, share of episodes with an incumbent at the end
  S_B (footer score)
  python3 start_readings.py --episodes DIR [--episodes DIR ...] [--md out.md]"""
import argparse, collections, glob, json, os

ap = argparse.ArgumentParser()
ap.add_argument("--episodes", action="append", required=True)
ap.add_argument("--md")
ap.add_argument("--all-seeds", action="store_true")
a = ap.parse_args()
acc = collections.defaultdict(lambda: collections.Counter())
for d in a.episodes:
    for p in glob.glob(os.path.join(d, "**", "*.jsonl"), recursive=True):
        if not a.all_seeds and not p.endswith("__s0.jsonl"):
            continue
        try:
            recs = [json.loads(l) for l in open(p)]
        except Exception:
            continue
        if not recs or recs[-1].get("type") != "footer" or recs[-1].get("failed"):
            continue
        h, f = recs[0], recs[-1]
        prob = h.get("problem") or {}
        fam, start, B = prob.get("family") or h.get("family"), prob.get("start"), h.get("budget_B") or prob.get("budget_B") or 40
        for key in ((h.get("method"), fam), (h.get("method"), "all")):
            c = acc[key]
            c["episodes"] += 1
            used = (f.get("ledger") or {}).get("calls_used") or 0
            c["calls"] += used
            c["early"] += used < B
            c["S_B"] += (f.get("score") or {}).get("S_B") or 0.0
            if start == "repair":
                c["repair_eps"] += 1
                c["repair_feas"] += f.get("incumbent") is not None
            for r in recs:
                if r.get("type") != "decision":
                    continue
                rep, out = r.get("reply") or {}, r.get("outcome") or {}
                c["dec"] += 1
                c["think"] += rep.get("think_tokens") or 0
                c["end_" + str(rep.get("think_end"))] += 1
                k = out.get("kind")
                c["malformed"] += k in ("malformed", "unfinished")
                c["refused"] += k == "refused"
                if start != "repair":
                    c["imp_dec"] += 1
                    c["imp_hit"] += k == "solve" and out.get("node") is not None and r.get("incumbent") == out.get("node")
R = lambda x, y, n=3: "-" if not y else ("%." + str(n) + "f") % (x / y)
L = ["| arm | family | episodes | decisions | think tok / dec | closed | budget | im_end | calls used / ep | ends before budget"
     " | malformed / dec | refused / dec | improve hit / dec | repair ends feasible | S_B |", "|" + "---|" * 15]
for (m, fam) in sorted(acc, key=lambda k: (str(k[0]), k[1] == "all", str(k[1]))):
    c = acc[(m, fam)]
    L.append("| %s | %s | %d | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
        m, fam, c["episodes"], c["dec"], R(c["think"], c["dec"], 0), R(c["end_closed"], c["dec"]), R(c["end_budget"], c["dec"]),
        R(c["end_im_end"], c["dec"]), R(c["calls"], c["episodes"], 1), R(c["early"], c["episodes"]),
        R(c["malformed"], c["dec"]), R(c["refused"], c["dec"]), R(c["imp_hit"], c["imp_dec"]),
        R(c["repair_feas"], c["repair_eps"]), R(c["S_B"], c["episodes"])))
txt = "\n".join(L) + "\n"
print(txt)
if a.md:
    open(a.md, "w").write(txt)
