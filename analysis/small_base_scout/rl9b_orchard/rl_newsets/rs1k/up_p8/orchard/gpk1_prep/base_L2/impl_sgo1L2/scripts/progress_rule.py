"""B1 stop rule (owner 12-03: "如果一直有提升就不要停" - do not stop while it keeps improving).

Reads $RUN/progress.jsonl (one line per training batch, written by dopt_rl/trainer.py::_dopt_progress) and
decides on the current phase's records only (the last record's mode):
  value per batch = mean per-call reward on fixed pool prefixes (initial / base), stratum-balanced;
  windows of W batches; improvement between consecutive windows = (mean_new - mean_old) / se > 1
  (Welch se from the per-batch values).
STOP when the last two window-to-window comparisons both show no improvement (the last 3W batches are flat
or falling). Never stops before 3W batches of the current phase.

  python progress_rule.py RUN_DIR [--window 24] [--mode TAG]     exit 10 = stop, 0 = continue, prints one summary line
cap4 (12-09): --mode TAG counts only records of that tag (gpg_cap4), so the start run's records that the seed carries
over are never read as the current phase; without --mode the last record's tag is used, as before.
"""
import argparse
import json
import math
import os
import sys


def _stats(xs):
    n = len(xs)
    m = sum(xs) / n
    v = sum((x - m) ** 2 for x in xs) / max(1, n - 1)
    return m, v, n


def improvement(old, new):
    mo, vo, no = _stats(old)
    mn, vn, nn = _stats(new)
    se = math.sqrt(vo / no + vn / nn)
    return (mn - mo), (mn - mo) / se if se > 0 else (math.inf if mn > mo else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--window", type=int, default=24)
    ap.add_argument("--mode", default="")
    a = ap.parse_args()
    path = os.path.join(a.run, "progress.jsonl")
    if not os.path.exists(path):
        print("progress: no records yet")
        return 0
    recs = []
    for line in open(path):
        try:
            recs.append(json.loads(line))
        except ValueError:
            continue
    if not recs:
        print("progress: no records yet")
        return 0
    mode = a.mode or recs[-1].get("mode")
    # one value per update: a cached-rollout replay writes a second record for the same step, so keep the last
    # record of each step, in step order; records of other tags (earlier phases, the pre-mix1 updates) stay in
    # the file and are not counted
    last = {}
    for r in recs:
        if r.get("mode") == mode:
            last[int(r.get("step", 0))] = r
    xs = [last[k]["progress"] for k in sorted(last) if last[k].get("progress") is not None]
    W = a.window
    if len(xs) < 3 * W:
        print(f"progress: mode {mode}, {len(xs)} batches (< {3 * W}); continue")
        return 0
    A, B, C = xs[-3 * W:-2 * W], xs[-2 * W:-W], xs[-W:]
    d1, z1 = improvement(A, B)
    d2, z2 = improvement(B, C)
    stop = z1 <= 1.0 and z2 <= 1.0
    print(f"progress: mode {mode}, {len(xs)} batches; windows of {W}: means "
          f"{_stats(A)[0]:.4f} -> {_stats(B)[0]:.4f} -> {_stats(C)[0]:.4f}; "
          f"z {z1:.2f}, {z2:.2f}; {'STOP (flat for two windows)' if stop else 'continue'}")
    return 10 if stop else 0


if __name__ == "__main__":
    sys.exit(main())
