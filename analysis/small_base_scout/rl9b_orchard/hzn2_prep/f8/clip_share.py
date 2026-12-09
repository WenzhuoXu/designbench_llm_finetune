"""Estimator c's clip, recomputed on a stored update's rows (the clip count is not logged). For one rollout cache
(every row of the update as the trainer saw it, saved before any row is dropped) and the S that update divided by:
rows whose scaled return term was clipped at +-S_ref / rows in contrast groups, per cell. Rows are built as
trainer.py _row_table builds them (key -> uid, sess, j; extra_fields['dopt'] -> j, c, r, u, family_id, phase0).
  clip_share.py CACHE.pt SCALE.json [--dump OUT.jsonl]
SCALE.json = an adv_scale state whose 'S' (and gain) the update used."""
import argparse
import json
from collections import Counter, defaultdict

import numpy as np
import torch

from dopt_rl.adv import OMEGA, GAMMA, dopt_b1c_advantages, parse_key, scale_divisors, scale_ref

ap = argparse.ArgumentParser()
ap.add_argument("cache")
ap.add_argument("scale")
ap.add_argument("--dump", default=None)
a = ap.parse_args()
blob = torch.load(a.cache, weights_only=False, map_location="cpu")
print("cache", a.cache, "global_steps", blob.get("global_steps"), "rows", len(blob["rows"]))


def unwrap(v):
    v = getattr(v, "data", v)
    return v if isinstance(v, dict) else {}


R = []
for k, one in zip(blob["keys"], blob["rows"]):
    e = unwrap(one.get("extra_fields"))
    uu, s, jj = parse_key(k)
    d = e.get("dopt") or {}
    R.append({"key": k, "uid": uu, "sess": s, "j": int(d.get("j", jj)), "c": int(d.get("c", 0)), "r": float(d.get("r", 0.0)),
              "u": float(d.get("u", 0.0)), "kind": d.get("kind"), "prefix_id": d.get("prefix_id"), "stratum": d.get("stratum"),
              "family_id": d.get("family_id"), "phase0": d.get("phase0"), "think_end": d.get("think_end"),
              "session": e.get("dopt_session")})
st = json.load(open(a.scale))
S, gain = st["S"], float(st.get("gain", 1.0))
cells = [f"{r['family_id']}|{r['phase0']}" for r in R]
args = ([r["uid"] for r in R], [r["sess"] for r in R], [r["j"] for r in R], [r["c"] for r in R], [r["r"] for r in R],
        [r["u"] for r in R], cells, S)
adv_c, ranges, counts = dopt_b1c_advantages(*args, gamma=GAMMA, omega=OMEGA, gain=gain, clip=True)
adv_n, _, _ = dopt_b1c_advantages(*args, gamma=GAMMA, omega=OMEGA, gain=gain, clip=False)
clipped = np.abs(adv_c - adv_n) > 1e-12
ref = scale_ref(S)
div = scale_divisors(S)
print("S_ref %.5f gain %.2f gamma %.3f" % (ref, gain, GAMMA))
print("ranges (the update's dopt/adv_range):", json.dumps({k: round(v, 5) for k, v in sorted(ranges.items())}))
by = defaultdict(Counter)
an, ac = defaultdict(float), defaultdict(float)
for i, c in enumerate(cells):
    an[c] += abs(adv_n[i])
    ac[c] += abs(adv_c[i])
    if clipped[i]:
        by[c]["clipped"] += 1
        by[c]["pos" if adv_n[i] > adv_c[i] else "neg"] += 1
tot = sum(ac.values()) or 1.0
print("| cell | contrast rows | clipped | clip share | clipped +/- | divisor | abs adv kept after clip | adv share |")
print("|---|---|---|---|---|---|---|---|")
for c in sorted(set(cells)):
    n = counts.get(c, 0)
    k = by[c]["clipped"]
    print("| %s | %d | %d | %s | %d/%d | %.3f | %s | %.3f |" % (c, n, k, "%.3f" % (k / n) if n else "-", by[c]["pos"], by[c]["neg"],
          div.get(c, 1.0), "%.3f" % (ac[c] / an[c]) if an[c] else "-", ac[c] / tot))
n_all = sum(counts.values())
print("all: contrast rows %d, clipped %d (%.3f)" % (n_all, int(clipped.sum()), clipped.sum() / max(1, n_all)))
if a.dump:
    with open(a.dump, "w") as f:
        for i, r in enumerate(R):
            d = {k: v for k, v in r.items() if isinstance(v, (str, int, float, bool, type(None)))}
            d.update(cell=cells[i], clipped=bool(clipped[i]), adv_c=float(adv_c[i]), adv_n=float(adv_n[i]))
            f.write(json.dumps(d) + "\n")
