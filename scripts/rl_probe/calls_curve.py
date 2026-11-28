"""Feasible rate against simulator calls: greedy runs (1 call per turn), best-of-K runs (K calls per turn), check runs
(harness v3rc: 1 + the turn's checks whose move was read), API runs (harness v3ra --budget: the turn's own charge, in
which a commit of a move already called at the design is free; --commit-cost1 counts every executed commit 1 instead).

An episode counts as feasible within N calls when the simulator calls of its turns up to and including the first turn
after which the design is feasible add up to at most N. Per variant, per-problem rates averaged over problems (each
file's runs pooled within its arm).

usage: python calls_curve.py --a NAME FILE... --b NAME FILE... [--variants v1,v2] [--calls 1,2,4,8,...]
           [--b-legal legal_count_per_problem.json]
--b-legal: arm B is the phi_select policy (every legal move scored each turn): each of its turns costs the size of
the problem's legal move set ({"variant|problem_id": n}, counted on the start state; later states' sets may differ).
"""
import argparse
import collections
import json


def load(paths, variants, legal=None, commit1=False):
    per = collections.defaultdict(list)          # (variant, problem) -> [calls up to the first feasible design or None]
    for p in paths:
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            ep = r.get("episode") or r
            if r.get("rl_error") not in (None, "calls_turns_mismatch") or ep.get("crashed") or ep.get("feasible_start"):
                continue
            if variants and ep["variant"] not in variants:
                continue
            calls, hit = 0, None
            for t in ep.get("turns") or []:
                if legal is not None:
                    calls += int(legal["%s|%s" % (ep["variant"], ep["problem_id"])])
                elif t.get("api"):
                    calls += int(t.get("charged") or 0)
                    com = t.get("commit") or {}
                    if commit1 and com.get("cached"):
                        calls += 1
                elif t.get("best_of"):
                    calls += int(t["best_of"]["k"])
                elif "checks" in t:
                    calls += 1 + sum(1 for c in t["checks"] if not c.get("parse"))
                else:
                    calls += 1
                if t.get("feasible_after"):
                    hit = calls
                    break
            per[(ep["variant"], ep["problem_id"])].append(hit)
    return per


ap = argparse.ArgumentParser()
ap.add_argument("--a", nargs="+", required=True)
ap.add_argument("--b", nargs="+", required=True)
ap.add_argument("--variants", default="")
ap.add_argument("--calls", default="1,2,4,8,12,16,20,24,40,80,160")
ap.add_argument("--b-legal", default=None)
ap.add_argument("--commit-cost1", action="store_true", help="v3ra records: a cached commit costs 1 (sensitivity)")
a = ap.parse_args()
vs = set(a.variants.split(",")) if a.variants else None
A = load(a.a[1:], vs, commit1=a.commit_cost1)
B = load(a.b[1:], vs, json.load(open(a.b_legal)) if a.b_legal else None, commit1=a.commit_cost1)
calls = [int(x) for x in a.calls.split(",")]
keys = sorted(set(A) & set(B))
fams = sorted({v for v, _ in keys})


def rate(eps, n):
    return sum(1 for hit in eps if hit is not None and hit <= n) / len(eps)


print("feasible within N simulator calls (per-problem rate, mean over problems); A=%s B=%s" % (a.a[0], a.b[0]))
print("%-10s %4s " % ("variant", "prob") + " ".join("%11s" % ("N=%d" % n) for n in calls))
for f in fams + ["all"]:
    ks = [k for k in keys if f == "all" or k[0] == f]
    ra = ["%.3f" % (sum(rate(A[k], n) for k in ks) / len(ks)) for n in calls]
    rb = ["%.3f" % (sum(rate(B[k], n) for k in ks) / len(ks)) for n in calls]
    print("%-10s %4d " % (f, len(ks)) + " ".join("%5s/%5s" % (x, y) for x, y in zip(ra, rb)))
