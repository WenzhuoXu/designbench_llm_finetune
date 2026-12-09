"""Selected metrics of cap1 updates vs run2 update 1..3 and run2's mean over its 41 updates.  cmp_u.py CAP1_LOG RUN2_LOG"""
import re
import sys

PAT = re.compile(r"(?<![\w/|])([A-Za-z_][\w/|.\-]*):(-?[0-9.]+(?:[eE][-+]?[0-9]+)?|nan|inf)")


def steps(fn):
    out = {}
    for line in open(fn, errors="replace"):
        if "training/global_step:" not in line:
            continue
        d = {k: float(v) for k, v in PAT.findall(line)}
        out[int(d["training/global_step"])] = d
    return out


cap, r2 = steps(sys.argv[1]), steps(sys.argv[2])
K = ["actor/ppo_kl", "actor/pg_clipfrac", "actor/clipfrac_mb0", "actor/ppo_kl_mb0", "actor/grad_norm", "actor/pg_loss",
     "actor/entropy", "actor/lr", "dopt/invalid_frac", "dopt/rows_trained", "dopt/rows_total", "dopt/signal_frac",
     "dopt/r_mean", "dopt/think_end/budget", "dopt/think_end/closed", "dopt/think_end/im_end", "response_length/mean",
     "response_length/clip_ratio", "dopt/adv_abs_mean", "dopt/adv_abs_mean_trained", "dopt/branch_rows_kept",
     "global_seqlen/mean", "perf/throughput", "dopt/progress", "dopt/contrast_groups_per_day"]
ks = [k for k in K if any(k in d for d in list(cap.values()) + list(r2.values()))]
extra = sorted({k for d in cap.values() for k in d if (k.startswith("actor/") or k.startswith("dopt/")) and k not in ks
                and "/T" not in k and "draws" not in k})
print("%-32s %10s %10s %10s %10s %10s" % ("metric", "cap1 u1", "cap1 u2", "run2 u1", "run2 u2", "run2 mean"))
for k in ks + extra:
    xs = [d[k] for d in r2.values() if k in d]
    print("%-32s %10s %10s %10s %10s %10s" % (k, *(("%.4g" % cap[s][k]) if s in cap and k in cap[s] else "-" for s in (1, 2)),
                                          *(("%.4g" % r2[s][k]) if s in r2 and k in r2[s] else "-" for s in (1, 2)),
                                          ("%.4g" % (sum(xs) / len(xs))) if xs else "-"))
