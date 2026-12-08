"""Per-start spread of the readout C fS quantities (median, sign counts, largest start's share of the sum)."""
import argparse, sys
from hzn_readout import N_CONT, N_SIB, d_of
from readout_c import load_hzn, load_problems

ap = argparse.ArgumentParser()
ap.add_argument("--mode"); ap.add_argument("--run"); ap.add_argument("--starts"); ap.add_argument("--problems", action="append")
a = ap.parse_args()
prob = load_problems(a.problems)
starts, series, df1, d10, f10, feat, call1, groups = load_hzn(a, prob)
cells = {"all": groups, "f>=1": [s for s in groups if feat[s]["f_start"] >= 1 - 1e-12],
         "f<1": [s for s in groups if feat[s]["f_start"] < 1 - 1e-12]}
for name, ss in cells.items():
    for k in (1, 2, 4, 8, 10):
        v = lambda s, i, m: series[(s, i, m)][k - 1]
        if a.mode == "hzn1":
            if k == 1:
                continue
            x = [d_of([[v(s, i, m) for m in range(N_CONT)] for i in range(N_SIB)]) for s in ss]
        else:
            mi = lambda s, i: sum(v(s, i, m) for m in range(N_CONT)) / N_CONT
            x = [mi(s, 0) - sum(mi(s, i) for i in range(1, N_SIB)) / 3 for s in ss]
        xs = sorted(x)
        tot = sum(abs(y) for y in x) or 1.0
        print(f"{a.mode} {name} k{k} n {len(x)} median {xs[len(xs) // 2]:+.4f} pos {sum(y > 1e-12 for y in x)} "
              f"neg {sum(y < -1e-12 for y in x)} largest |start| share {max(abs(y) for y in x) / tot:.2f}")
