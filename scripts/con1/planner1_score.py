"""planner1 measurement (CPU): feasible within 5 / 10 / 20 simulator calls and Y = their mean, per family and pooled,
for the stage-1 planner (episodes.jsonl) and for pref1's two existing runs on the same problems (pref1_subset.tsv), with
a paired bootstrap over problems of planner - pref1 (each run, and their mean).

    python planner1_score.py --episodes episodes.jsonl --pref1 pref1_subset.tsv [--boot 10000] [--seed 0]
"""
import argparse
import json
import random

NS = (5, 10, 20)
FAM = ["circuit2", "frame3d2", "grid2", "seir2"]


def feas(hit):
    return [float(hit is not None and hit <= n) for n in NS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--pref1", required=True)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    P = {}
    for l in open(a.episodes):
        r = json.loads(l)
        P[r["problem_id"]] = (r["variant"], feas(r["calls_to_feasible"]), r)
    R = {}
    for l in open(a.pref1):
        if l.startswith("#") or not l.strip():
            continue
        p, v, h, ra, rb = l.rstrip("\n").split("\t")
        fa, fb = feas(None if ra == "-" else int(ra)), feas(None if rb == "-" else int(rb))
        R[p] = (v, fa, fb, [(x + y) / 2 for x, y in zip(fa, fb)])
    keys = sorted(set(P) & set(R))
    rng = random.Random(a.seed)
    print("planner1 (stage-1 adapter as a greedy planner) vs pref1, %d problems with both (planner %d, pref1 %d)" % (
        len(keys), len(P), len(R)))
    print("%-9s %3s | %-26s | %-26s | %-26s | %s" % ("scope", "n", "planner f5 f10 f20 (Y)", "pref1 a", "pref1 b",
                                                     "Y planner - pref1 mean (se) [a, b]"))
    for scope in FAM + ["pooled"]:
        ks = [k for k in keys if scope == "pooled" or P[k][0] == scope]
        if not ks:
            continue

        def mean(fn):
            m = [sum(fn(k)[i] for k in ks) / len(ks) for i in range(3)]
            return m, sum(m) / 3

        mp, yp = mean(lambda k: P[k][1])
        ma, ya = mean(lambda k: R[k][1])
        mb, yb = mean(lambda k: R[k][2])
        d = [sum(P[k][1]) / 3 - sum(R[k][3]) / 3 for k in ks]
        boots = []
        for _ in range(a.boot):
            boots.append(sum(d[rng.randrange(len(d))] for _ in d) / len(d))
        mu = sum(boots) / len(boots)
        se = (sum((b - mu) ** 2 for b in boots) / (len(boots) - 1)) ** 0.5
        fmt = lambda m, y: "%.3f %.3f %.3f (%.3f)" % (m[0], m[1], m[2], y)  # noqa: E731
        print("%-9s %3d | %-26s | %-26s | %-26s | %+.3f (%.3f) [%+.3f, %+.3f]" % (
            scope, len(ks), fmt(mp, yp), fmt(ma, ya), fmt(mb, yb), sum(d) / len(d), se, yp - ya, yp - yb))
    eps = [P[k][2] for k in keys]
    q = sum(r["questions"] for r in eps)
    print("planner: %d questions, %d simulator calls, %d skipped turns (no move kept); per turn mean kept %.1f of %.1f "
          "legal, %.1f predicted refused, %.1f unread" % (
              q, sum(r["calls"] for r in eps), sum(r["skipped_turns"] for r in eps),
              *[sum(t[k] for r in eps for t in r["turns"]) / max(1, sum(len(r["turns"]) for r in eps))
                for k in ("n_kept", "n_legal", "n_refused_pred", "n_unread")]))
    print("PLANNER1_SCORE_DONE")


if __name__ == "__main__":
    main()
