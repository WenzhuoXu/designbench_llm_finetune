"""cap2 scale seed: per cell, the range estimator c logs (p95 - p5 of A^ret over contrast rows at every j) against the
range estimator h would log on the same rows (j = 0 contrast rows only, 12-row minimum), same reward, gamma .95.
Rows rebuilt as trainer._row_table does, from a stored rollout cache (every row of the update, before any drop).
  range_j0.py CACHE.pt [CACHE2.pt ...] --impl IMPL_WITH_R3H_ADV
Prints per cell and cache: contrast rows (j>=0 / j=0), range c, range h, ratio h / c, and a group bootstrap 90% interval
of the ratio (groups = draws, resampled with replacement, 400 draws)."""
import argparse
import sys
from collections import defaultdict

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("caches", nargs="+")
ap.add_argument("--impl", required=True)
ap.add_argument("--boot", type=int, default=400)
a = ap.parse_args()
sys.path.insert(0, a.impl)
from dopt_rl.adv import GAMMA, OMEGA, SCALE_MIN_ROWS, dopt_b1c_advantages, parse_key  # noqa: E402


def unwrap(v):
    v = getattr(v, "data", v)
    return v if isinstance(v, dict) else {}


def rows_of(path):
    blob = torch.load(path, weights_only=False, map_location="cpu")
    R = []
    for k, one in zip(blob["keys"], blob["rows"]):
        e = unwrap(one.get("extra_fields"))
        uu, s, jj = parse_key(k)
        d = e.get("dopt") or {}
        R.append({"uid": uu, "sess": s, "j": int(d.get("j", jj)), "c": int(d.get("c", 0)), "r": float(d.get("r", 0.0)),
                  "u": float(d.get("u", 0.0)), "cell": f"{d.get('family_id')}|{d.get('phase0')}"})
    return blob.get("global_steps"), R


def ranges(R, branch):
    cols = ([r["uid"] for r in R], [r["sess"] for r in R], [r["j"] for r in R], [r["c"] for r in R],
            [r["r"] for r in R], [r["u"] for r in R], [r["cell"] for r in R])
    _a, rg, n = dopt_b1c_advantages(*cols, {}, gamma=GAMMA, omega=OMEGA, gain=1.0, branch_only=branch,
                                    up_cap=None, min_rows=12 if branch else SCALE_MIN_ROWS)
    return rg, n


rng = np.random.default_rng(0)
for path in a.caches:
    step, R = rows_of(path)
    rc, nc = ranges(R, False)
    rh, nh = ranges(R, True)
    print(f"\ncache {path} global_steps {step} rows {len(R)}")
    print("| cell | contrast rows j>=0 | contrast rows j=0 | range c (j>=0) | range h (j=0) | h / c | 90% interval |")
    print("|---|---|---|---|---|---|---|")
    by_uid = defaultdict(list)
    for r in R:
        by_uid[r["uid"]].append(r)
    for cell in sorted(set(r["cell"] for r in R)):
        uids = sorted({r["uid"] for r in R if r["cell"] == cell})
        ratios = []
        for _ in range(a.boot):
            pick = rng.choice(len(uids), size=len(uids), replace=True)
            Rb = []
            for m, ix in enumerate(pick):
                for r in by_uid[uids[ix]]:
                    Rb.append(dict(r, uid=f"{uids[ix]}#{m}"))
            bc, _ = ranges(Rb, False)
            bh, _ = ranges(Rb, True)
            if cell in bc and cell in bh and bc[cell] > 0:
                ratios.append(bh[cell] / bc[cell])
        iv = "%.2f-%.2f (%d)" % (np.percentile(ratios, 5), np.percentile(ratios, 95), len(ratios)) if ratios else "-"
        c_, h_ = rc.get(cell), rh.get(cell)
        print("| %s | %d | %d | %s | %s | %s | %s |" % (cell, nc.get(cell, 0), nh.get(cell, 0),
              "%.4f" % c_ if c_ is not None else "-", "%.4f" % h_ if h_ is not None else "-",
              "%.2f" % (h_ / c_) if (c_ and h_ is not None) else "-", iv))
