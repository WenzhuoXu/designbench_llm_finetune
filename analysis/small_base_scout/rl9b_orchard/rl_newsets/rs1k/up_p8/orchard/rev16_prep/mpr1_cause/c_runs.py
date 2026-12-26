import glob, os, re, sys, math
sys.path.insert(0, "/project/community/wxu2/dopt_b1_9b/mpr1_cause")
from keys import steps
R = "/project/community/wxu2/dopt_b1_9b"
for d in ("rs1k2", "t4d1p", "rs1k3", "imp1", "pkb1", "txr1", "exr1", "fcr1", "cbr1", "mfr1", "sgo1L", "cbd1e", "gpk1g", "mpr1"):
    for f in sorted(glob.glob(f"{R}/{d}/logs/train*.log")):
        try: S = steps(f)
        except Exception as e: print(d, f, repr(e)[:100]); continue
        if not S: continue
        k = sorted(S); a, b = S[k[0]], S[k[-1]]
        g = lambda x, q: x.get(q, float("nan"))
        mean = lambda q: sum(S[s].get(q, float("nan")) for s in k) / len(k)
        print("%-6s %-22s updates %d-%d lr %.3g kl_coef %.3g KL first %.3g last %.3g grad mean %.3g logratio %.3g rows_trained %.0f progress first3 %.3f last3 %.3f mb1 %s" % (d, os.path.basename(f), k[0], k[-1], g(b, "actor/lr"), g(b, "actor/kl_coef"), g(a, "actor/kl_loss"), g(b, "actor/kl_loss"),
              mean("actor/grad_norm"), mean("actor/logratio_abs"), mean("dopt/rows_trained"), sum(g(S[s], "dopt/progress_fixed") for s in k[:3]) / 3, sum(g(S[s], "dopt/progress_fixed") for s in k[-3:]) / 3, any("mb1" in q for q in b)))
