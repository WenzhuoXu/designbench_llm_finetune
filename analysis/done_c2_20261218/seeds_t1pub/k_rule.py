"""k rule for added T1pub held-out seeds (coordinator 12-27).
Per-episode total S_40 on the scale of record (cells.load: each episode rescored against the record problem file's
witnesses and objective, not the run-time footer score; strict, no cell filled in, nothing computed while a cell of
either line is missing, unfinished or failed). Paired difference A - B per (circuit, seed) over the stored seeds
(default 0-2); one-way random-effects ANOVA (circuits x seeds):
s_w^2 = MS_within, s_b^2 = (MS_between - MS_within) / n_seeds.
k = smallest multiple of 3 with s_w^2 / k <= s_b^2, capped by K_UPPER; K_UPPER when s_b^2 <= 0.
Run with the harness on PYTHONPATH. usage: k_rule.py PROBLEMS EPDIR_A EPDIR_B [K_UPPER] [SEEDS lo-hi, default 0-2]"""
import json, sys, statistics as st
import cells as C

pf, a, b = sys.argv[1], sys.argv[2], sys.argv[3]
kup = int(sys.argv[4]) if len(sys.argv) > 4 else None
lo, hi = (int(x) for x in (sys.argv[5] if len(sys.argv) > 5 else "0-2").split("-"))
seeds = list(range(lo, hi + 1))
prob = C.problems(pf)
(A, ia), (B, ib) = C.load(a, prob, seeds), C.load(b, prob, seeds)
C.require({"A": ia, "B": ib})
circ = sorted(prob)
keys = [(c, s) for c in circ for s in seeds]
d = {k: A[k]["S_B"] - B[k]["S_B"] for k in keys}
n, g = len(seeds), len(circ)
means = {c: st.mean(d[(c, s)] for s in seeds) for c in circ}
grand = st.mean(means.values())
msw = sum((d[(c, s)] - means[c]) ** 2 for c in circ for s in seeds) / (g * (n - 1))
msb = n * sum((means[c] - grand) ** 2 for c in circ) / (g - 1)
s_w2, s_b2 = msw, (msb - msw) / n
k_rule = None
if s_b2 > 0:
    k_rule = 3
    while s_w2 / k_rule > s_b2:
        k_rule += 3
k = kup if k_rule is None else (min(k_rule, kup) if kup else k_rule)
cnt = lambda i: {x: (len(i[x]) if isinstance(i[x], list) else i[x]) for x in ("files", "footers", "failed", "cells")}
print(json.dumps(dict(problems=pf, problems_sha256=C.sha256(pf), A=a, B=b, counts_A=cnt(ia), counts_B=cnt(ib),
                      pairs_used=len(keys), circuits=circ, seeds=seeds,
                      S40_A={f"{c}__s{s}": round(A[(c, s)]["S_B"], 4) for c, s in keys},
                      S40_B={f"{c}__s{s}": round(B[(c, s)]["S_B"], 4) for c, s in keys},
                      diff={f"{c}__s{s}": round(d[(c, s)], 4) for c, s in keys},
                      circuit_mean_diff={c: round(v, 4) for c, v in means.items()}, mean_diff=round(grand, 4),
                      MS_between=msb, MS_within=msw, s_b2=s_b2, s_w2=s_w2, k_rule=k_rule, k_upper=kup, k=k), indent=1))
