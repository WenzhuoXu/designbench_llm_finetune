"""k rule for added T1pub held-out seeds (coordinator 12-27).
Per-episode total S_40 on the scale of record: each episode rescored against the record problem file's witnesses and
objective (as dopt.rescore score; T1pub linear), not the footer score written at run time.
Paired difference A - B per (circuit, seed); one-way random-effects ANOVA (circuits x seeds):
s_w^2 = MS_within, s_b^2 = (MS_between - MS_within) / n_seeds.
k = smallest multiple of 3 with s_w^2 / k <= s_b^2, capped by K_UPPER; K_UPPER when s_b^2 <= 0.
Run with the harness on PYTHONPATH. usage: k_rule.py PROBLEMS EPDIR_A EPDIR_B [K_UPPER]"""
import copy, glob, json, os, sys, statistics as st
from dopt.replay import read_log
from dopt.score import episode_score


def rescored(epdir, prob):
    out = {}
    for path in sorted(glob.glob(os.path.join(epdir, "**", "*.jsonl"), recursive=True)):
        for recs in read_log(path):
            h, foot = recs[0], recs[-1]
            if foot.get("type") != "footer":
                continue
            p = copy.deepcopy(h["problem"])
            pid = h["problem_id"]
            p["witnesses_private"] = prob[pid]["witnesses_private"]
            p["objective"] = dict(prob[pid]["objective"])
            p["objective"].setdefault("q_scale", "linear")
            sc = None if foot.get("failed") else episode_score([dict(h, problem=p)] + recs[1:])
            out[(pid, int(h["seed"]))] = sc["S_B"] if sc else 0.0
    return out


pf, a, b = sys.argv[1], sys.argv[2], sys.argv[3]
kup = int(sys.argv[4]) if len(sys.argv) > 4 else None
prob = {json.loads(l)["problem_id"]: json.loads(l) for l in open(pf) if l.strip()}
A, B = rescored(a, prob), rescored(b, prob)
keys = sorted(set(A) | set(B))
circ = sorted({c for c, _ in keys}); seeds = sorted({s for _, s in keys})
d = {k: A.get(k, 0.0) - B.get(k, 0.0) for k in keys}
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
print(json.dumps(dict(problems=pf, A=a, B=b, circuits=circ, seeds=seeds,
                      S40_A={f"{c}__s{s}": round(A.get((c, s), 0.0), 4) for c, s in keys},
                      S40_B={f"{c}__s{s}": round(B.get((c, s), 0.0), 4) for c, s in keys},
                      diff={f"{c}__s{s}": round(d[(c, s)], 4) for c, s in keys},
                      circuit_mean_diff={c: round(v, 4) for c, v in means.items()}, mean_diff=round(grand, 4),
                      MS_between=msb, MS_within=msw, s_b2=s_b2, s_w2=s_w2, k_rule=k_rule, k_upper=kup, k=k), indent=1))
