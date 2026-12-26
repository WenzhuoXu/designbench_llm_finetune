"""Thirds of the logged quantities (question a), signal per update and training return per cell (question d)."""
import json, math, statistics as st, sys
sys.path.insert(0, "/project/community/wxu2/dopt_b1_9b/mpr1_cause")
from keys import steps
R = "/project/community/wxu2/dopt_b1_9b"
M, F = steps(R + "/mpr1/logs/train_mpr.log"), steps(R + "/fcr1/logs/train_gpg.log")
def thirds(S):
    k = sorted(S); n = len(k)
    return [k[i * n // 3:(i + 1) * n // 3] for i in range(3)]
def mean(v):
    v = [x for x in v if x is not None and x == x]
    return sum(v) / len(v) if v else float("nan")
def se(v): return st.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else float("nan")
rec = {}
for l in open(R + "/mpr1/mpr_records.jsonl"):
    r = json.loads(l); rec[r["step"]] = r
prog = {}
for l in open(R + "/mpr1/progress.jsonl"):
    r = json.loads(l); prog[r["step"]] = r
print("steps logged", len(M), len(F), "records", len(rec), "progress", len(prog))
# mean KL terms: actor/kl_loss of mpr1 = .05 x (KL_on + KL_T2pub anchors + KL_T3 anchors)
print("== mpr1 thirds"); T = thirds(M)
for k in ("actor/kl_loss", "actor/pg_loss", "actor/grad_norm", "actor/logratio_abs", "actor/ppo_kl", "mpr/sampler_carried_min", "mpr/mu_over_pi", "dopt/rows_trained", "gpk/think_budget_all", "dopt/progress_fixed", "response_length/mean", "actor/mpr/coef_on_T4_improve", "actor/mpr/coef_on_T4_repair", "actor/mpr/coef_on_T1pub_repair", "actor/mpr/coef_on_T1pub_improve", "actor/mpr/coef_off_T4_improve", "actor/mpr/coef_off_T4_repair", "actor/mpr/coef_off_T1pub_repair", "actor/mpr/coef_off_T1pub_improve"):
    print("%-36s" % k, " ".join("%.4g" % mean([M[s].get(k) for s in t]) for t in T), "| first %.4g last %.4g" % (M[min(M)].get(k, float("nan")), M[max(M)].get(k, float("nan"))))
print("== fcr1 thirds"); TF = thirds(F)
for k in ("actor/kl_loss", "actor/pg_loss", "actor/grad_norm", "actor/logratio_abs", "actor/ppo_kl", "actor/clipfrac_mb0", "actor/clipfrac_mb1", "dopt/rows_trained", "dopt/rows_total", "dopt/groups", "dopt/groups_with_signal", "dopt/adv_abs_mean_trained", "dopt/think_end/budget", "actor/replay_token_frac", "exr1/injected_rows", "dopt/progress_fixed", "critic/advantages/max"):
    print("%-36s" % k, " ".join("%.4g" % mean([F[s].get(k) for s in t]) for t in TF), "| first %.4g last %.4g" % (F[min(F)].get(k, float("nan")), F[max(F)].get(k, float("nan"))))
print("kl per step mpr1", " ".join("%.3g" % (M[s]["actor/kl_loss"]) for s in sorted(M)))
print("kl per step fcr1", " ".join("%.3g" % (F[s]["actor/kl_loss"]) for s in sorted(F)))
print("== d: per update, mpr1")
tr = thirds(rec)
def q(v, p):
    v = sorted(v); i = p * (len(v) - 1); a = int(i); return v[a] + (v[min(a + 1, len(v) - 1)] - v[a]) * (i - a)
for name, f in (("rows_on", lambda r: r["rows_on"]), ("rows_off", lambda r: r["rows_off"]), ("on sessions", lambda r: sum(1 for t in r["trajectories"] if t["guided"] is None)),
                ("groups", lambda r: sum(c["groups"] for c in r["cells"].values())), ("contrast groups", lambda r: sum(c["contrast_groups"] for c in r["cells"].values())),
                ("mean |A|", lambda r: r["A_on_abs_mean"]), ("sd A", lambda r: st.pstdev([t["A"] for t in r["trajectories"] if t["A"] is not None])),
                ("p5 A", lambda r: q([t["A"] for t in r["trajectories"] if t["A"] is not None], .05)), ("p95 A", lambda r: q([t["A"] for t in r["trajectories"] if t["A"] is not None], .95)),
                ("share rows A>0", lambda r: mean([float(t["A"] > 0) for t in r["trajectories"] if t["A"] is not None and abs(t["A"]) > 1e-12])),
                ("rows |A|>.1", lambda r: sum(1 for t in r["trajectories"] if t["A"] is not None and abs(t["A"]) > .1)),
                ("rows only u (x=0)", lambda r: sum(1 for t in r["trajectories"] if t["A"] is not None and abs(t["A"]) > 1e-12 and abs(t["x"]) < 1e-9)),
                ("S_ref", lambda r: r["scale"]["ref"])):
    v = {s: f(rec[s]) for s in rec}
    print("%-20s" % name, " ".join("%.4g" % mean([v[s] for s in t]) for t in tr), "| min %.4g max %.4g" % (min(v.values()), max(v.values())))
for c in ("T4|improve", "T4|repair", "T1pub|repair", "T1pub|improve"):
    v = {s: [t for t in rec[s]["trajectories"] if t["cell"] == c and t["guided"] is None] for s in rec}
    print("--", c)
    for name, f in (("sessions", len), ("mean G", lambda x: mean([t["G"] for t in x])), ("share G>0", lambda x: mean([float(t["G"] > 0) for t in x])), ("mean D", lambda x: mean([t["D"] for t in x])),
                    ("model failure", lambda x: mean([float(bool(t["mfail"])) for t in x])), ("nonzero A rows", lambda x: sum(1 for t in x if t["A"] is not None and abs(t["A"]) > 1e-12)),
                    ("mean |A|", lambda x: mean([abs(t["A"]) for t in x if t["A"] is not None]))):
        w = {s: f(v[s]) for s in v}
        print("   %-16s" % name, " ".join("%.4g" % mean([w[s] for s in t]) for t in tr))
    ps = {s: prog[s]["by_cell"].get(c) for s in prog}
    th = [[ps[s] for s in t if ps[s] is not None] for t in thirds(prog)]
    a, b = th[0], th[2]
    # slope over the updates
    xs = [s for s in sorted(ps) if ps[s] is not None]; ys = [ps[s] for s in xs]; mx, my = mean(xs), mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs); bs = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    sb = math.sqrt(sum((y - my - bs * (x - mx)) ** 2 for x, y in zip(xs, ys)) / (len(xs) - 2) / sxx)
    print("   fixed-start v_hat by thirds", " ".join("%.4f(%.4f)" % (mean(t), se(t)) for t in th), "last-first %.4f se %.4f" % (mean(b) - mean(a), math.hypot(se(a), se(b))), "slope x72 %.4f se %.4f" % (72 * bs, 72 * sb), "sd per update %.4f" % st.stdev(ys))
print("total progress slope")
xs = sorted(prog); ys = [prog[s]["progress"] for s in xs]; mx, my = mean(xs), mean(ys); sxx = sum((x - mx) ** 2 for x in xs)
bs = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx; sb = math.sqrt(sum((y - my - bs * (x - mx)) ** 2 for x, y in zip(xs, ys)) / (len(xs) - 2) / sxx)
print("slope x72 %.4f se %.4f sd per update %.4f" % (72 * bs, 72 * sb, st.stdev(ys)))
print("fcr1 progress", " ".join("%.3f" % json.loads(l)["progress"] for l in open(R + "/fcr1/progress.jsonl")))
for f in ("T4", "T3", "T1pub"):
    print("fcr1", f, " ".join("%.3f" % json.loads(l)["by_family"].get(f, float("nan")) for l in open(R + "/fcr1/progress.jsonl")))
print("time per update min", mean([M[s].get("dopt/update_minutes") for s in M]), mean([F[s].get("dopt/update_minutes") for s in F]))
r = rec[max(rec)]; print("last record: contexts", {k: r[k] for k in ("N", "Z_PG", "Z_on", "Z_anchor", "rows_on", "rows_off", "anchor_rows")}); print(r["cells"])
