#!/usr/bin/env python3
"""Per family: S_B / S_20 of arm A and arm B on the problems both have (dopt.rescore per_problem, seed means), with the
paired A - B difference (mean, se, W/T/L), at each problem's scale of record and on the log-q scale.
  python3 train_vs_teacher.py RESCORE.json A B"""
import json, math, sys

d = json.load(open(sys.argv[1]))
A, B = sys.argv[2], sys.argv[3]
P = {}
for r in d["per_problem"]:
    P.setdefault(r["method"], {})[r["problem_id"]] = r


def stats(xs):
    n = len(xs)
    mu = sum(xs) / n
    se = math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1) / n) if n > 1 else float("nan")
    w = sum(x > 1e-9 for x in xs)
    l = sum(x < -1e-9 for x in xs)
    return "%+.3f (se %.3f, %d/%d/%d)" % (mu, se, w, n - w - l, l)


common = sorted(set(P.get(A, {})) & set(P.get(B, {})))
print("| family | n | scale | %s S_B | %s S_B | A - B dS_B | %s S_20 | %s S_20 | A - B dS_20 |" % (A, B, A, B))
print("|---|---|---|---|---|---|---|---|---|")
for fam in sorted({P[A][p]["family"] for p in common}) + ["all"]:
    ps = [p for p in common if fam == "all" or P[A][p]["family"] == fam]
    for mode in ("record", "log"):
        sc = lambda p: P[A][p]["scale_of_record"] if mode == "record" else "log"
        a = [P[A][p]["S_B_" + sc(p)] for p in ps]
        b = [P[B][p]["S_B_" + sc(p)] for p in ps]
        a20 = [P[A][p]["S_20_" + sc(p)] for p in ps]
        b20 = [P[B][p]["S_20_" + sc(p)] for p in ps]
        scales = "/".join(sorted({sc(p) for p in ps}))
        print("| %s | %d | %s | %.3f | %.3f | %s | %.3f | %.3f | %s |" % (
            fam, len(ps), scales, sum(a) / len(a), sum(b) / len(b), stats([x - y for x, y in zip(a, b)]),
            sum(a20) / len(a20), sum(b20) / len(b20), stats([x - y for x, y in zip(a20, b20)])))
