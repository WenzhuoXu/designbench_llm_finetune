"""The parent's think-cap rule (11-28) on two api1 episode files of the same problems: arm A (6000-token cap) vs arm B
(3000). Y = mean over problems of the mean over N in 5, 10, 20 of [feasible within N charged calls], recounted from
the turn records; paired bootstrap se over problems; force-closed share of replies; call rate by choice.
Rule: CAP=6000 when Y_A - Y_B >= .05, or when A's force-closed share is under .40 and Y_A >= Y_B; else CAP=3000.

usage: python cap_rule.py A_6000.jsonl B_3000.jsonl
"""
import json
import random
import sys


def read(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        ep = r["episode"]
        if ep.get("feasible_start") or ep.get("crashed"):
            continue
        spent, hit, rep, forced, turns, called = 0, None, 0, 0, 0, 0
        for t in ep["turns"]:
            spent += sum(int(x.get("charged") or 0) for x in t.get("calls") or []) + int((t.get("commit") or {}).get("charged") or 0)
            if hit is None and t.get("feasible_after"):
                hit = spent
            turns += 1
            called += int(any(not x.get("parse") for x in t.get("calls") or []))
            for x in t.get("replies") or []:
                rep += 1
                forced += int(bool(x.get("think_forced")))
        out[r["problem_id"]] = {"v": r["variant"], "f": [float(hit is not None and hit <= n) for n in (5, 10, 20)],
                                "rep": rep, "forced": forced, "turns": turns, "called": called}
    return out


A, B = read(sys.argv[1]), read(sys.argv[2])
keys = sorted(set(A) & set(B))
print("# cap_rule: A %s (%d problems) vs B %s (%d); common %d" % (sys.argv[1], len(A), sys.argv[2], len(B), len(keys)))
fams = sorted({A[k]["v"] for k in keys})
for f in fams + ["all"]:
    ks = [k for k in keys if f == "all" or A[k]["v"] == f]
    for name, X in (("A", A), ("B", B)):
        fs = [sum(X[k]["f"][i] for k in ks) / len(ks) for i in range(3)]
        y = sum(sum(X[k]["f"]) / 3 for k in ks) / len(ks)
        rep = sum(X[k]["rep"] for k in ks)
        print("%-10s %s n %2d  f@5 %.3f f@10 %.3f f@20 %.3f  Y %.3f  forced %.3f  callrate %.3f" % (
            f, name, len(ks), fs[0], fs[1], fs[2], y, sum(X[k]["forced"] for k in ks) / max(1, rep),
            sum(X[k]["called"] for k in ks) / max(1, sum(X[k]["turns"] for k in ks))))
d = [sum(A[k]["f"]) / 3 - sum(B[k]["f"]) / 3 for k in keys]
rng = random.Random(0)
boots = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(10000))
m = sum(boots) / len(boots)
se = (sum((b - m) ** 2 for b in boots) / (len(boots) - 1)) ** 0.5
diff = sum(d) / len(d)
fa = sum(A[k]["forced"] for k in keys) / max(1, sum(A[k]["rep"] for k in keys))
cap = 6000 if (diff >= 0.05 or (fa < 0.40 and diff >= 0)) else 3000
print("Y_A - Y_B = %+.3f (se %.3f, 95%% %+.3f..%+.3f); A force-closed %.3f" % (diff, se, boots[250], boots[9749], fa))
print("RULE: %s CAP=%d" % ("6k ahead by >= .05" if diff >= 0.05 else ("6k force-closed < .40 and Y not lower" if cap == 6000
                                                                     else "neither condition holds"), cap))
