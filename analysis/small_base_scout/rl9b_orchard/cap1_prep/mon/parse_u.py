"""Per-update metrics from a veRL train_gpg.log: start mix (dopt_pool/draws/*), adv share per cell, timings, and
a few health metrics; run2 timing means for comparison. Usage: parse_u.py CAP1_LOG RUN2_LOG"""
import re
import sys

PAT = re.compile(r"(?<![\w/|])([A-Za-z_][\w/|.\-]*):(-?[0-9.]+(?:[eE][-+]?[0-9]+)?|nan|inf)")


def steps(fn):
    out = {}
    for line in open(fn, errors="replace"):
        if "training/global_step:" not in line and not re.search(r"\bstep:\d+ - ", line):
            continue
        d = {k: float(v) for k, v in PAT.findall(line)}
        s = d.get("training/global_step", d.get("step"))
        if s is not None:
            out[int(s)] = d
    return out


cap, r2 = steps(sys.argv[1]), steps(sys.argv[2])
T = ("timing_s/gen", "timing_s/old_log_prob", "timing_s/adv", "timing_s/update_actor", "timing_s/update_weights",
     "timing_s/save_checkpoint", "timing_s/step")
print("cap1 steps logged:", sorted(cap))
print("run2 steps logged:", len(r2))
for k in T:
    xs = [d[k] for d in r2.values() if k in d]
    print("run2 %-26s mean %8.1f max %8.1f n %d" % (k, sum(xs) / len(xs), max(xs), len(xs)) if xs else "run2 %s absent" % k)
for s in sorted(cap):
    d = cap[s]
    print("== update", s)
    dr = {k.split("draws/")[1]: v for k, v in d.items() if k.startswith("dopt_pool/draws/")}
    print("draws", dict(sorted(dr.items())), "sum", sum(dr.values()))
    print("adv_share", {k.split("adv_share/")[1]: round(v, 3) for k, v in sorted(d.items()) if "adv_share/" in k})
    for k in T:
        print("  %-26s %s" % (k, d.get(k)))
    for k in ("actor/entropy", "actor/pg_loss", "actor/grad_norm", "actor/ppo_kl", "actor/pg_clipfrac", "dopt/r_mean",
              "dopt/groups", "dopt/groups_with_signal", "dopt/signal_frac", "dopt/rows_total", "dopt/rows_trained",
              "dopt/invalid_frac", "dopt/update_skipped", "dopt/adv_gain", "dopt/think_end/budget", "dopt/think_end/closed",
              "dopt/think_end/im_end", "response_length/mean", "response_length/clip_ratio", "dopt_pool/fixed_draw_frac",
              "dopt_pool/learner", "dopt_pool/live", "dopt/update_minutes"):
        if k in d:
            print("  %-28s %s" % (k, round(d[k], 4)))
