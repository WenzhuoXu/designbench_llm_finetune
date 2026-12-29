"""adv_diag2 against the installed flat-start rule (adv.dopt_txr1_advantages) on random groups without an infrastructure failure, and the 4i rules with one."""
import random
import numpy as np
from dopt_rl.adv import dopt_txr1_advantages, txr1_valid
from dopt_rl.adv_diag2 import diag2_advantages, scale_of
from dopt_rl.trainer_mpr1 import K_CELL
rng = random.Random(3)
def group(u, cell, n=8, infra=0.0):
    out = []
    for s in range(n):
        k = rng.choices(["solve", "refused", "malformed", "unfinished"], [85, 7, 5, 3])[0]
        e = rng.choices(["closed", "budget"], [92, 8])[0]
        g = max(0.0, rng.gauss(0, .1)) if cell.endswith("improve") else rng.gauss(0, 1)
        bad = rng.random() < infra
        out.append({"uid": u, "sess": s, "j": 0, "cell": cell, "stratum": cell + "|c0", "family_id": "T4", "phase0": cell.split("|")[1], "kind": k, "think_end": e,
                    "think_tokens": 8000 if e == "budget" else rng.randint(500, 7999), "Gp": None if bad else g, "D": 0.0 if cell.endswith("repair") else -max(0.0, rng.gauss(-.05, .05)),
                    "pv": not bad, "pk": {}, "tree": None, "c": 0, "kl_anchor": False})
    return out
S, worst = {}, 0.0
for t in range(200):
    rows = [r for g in range(56) for r in group(f"g{g}", "T4|repair" if g % 5 == 4 else "T4|improve")]
    if t % 40 == 0:
        S = {}
    mine0 = diag2_advantages(rows, K_CELL, S, .10)
    Su = mine0["scale"]["S_used"]                            # self-seeded at the first update: the installed function gets the same scale
    ref, rngs, vh = dopt_txr1_advantages(rows, {**K_CELL}, Su)
    worst = max(worst, float(np.max(np.abs(np.asarray(ref) - np.asarray(mine0["A"])))))
    assert set(rngs) == set(mine0["scale"]["ranges"]) and all(abs(rngs[c] - mine0["scale"]["ranges"][c]) < 1e-12 for c in rngs), (rngs, mine0["scale"]["ranges"])
    for i, v in enumerate(vh):
        assert (v is None) == (mine0["vhat"][i] is None) and (v is None or abs(v - mine0["vhat"][i]) < 1e-12)
    S = mine0["scale"]["S_after"]
print("largest |A - installed rule| over 200 updates of 448 rows:", worst)
assert worst < 1e-12
rows = [r for g in range(56) for r in group(f"g{g}", "T4|improve", infra=.15)]
o = diag2_advantages(rows, K_CELL, {}, .10)
by = {}
for i, r in enumerate(rows):
    by.setdefault(r["uid"], []).append(i)
for ix in by.values():
    live = [i for i in ix if not o["infra"][i]]
    assert all(o["A"][i] == 0.0 for i in ix if o["infra"][i])
    assert abs(sum(o["u"][i] for i in live)) < 1e-12 and abs(sum(o["x"][i] for i in ix)) < 1e-12
    assert all(o["x"][i] == 0.0 for i in live if not o["valid"][i])
    if sum(o["valid"][i] for i in live) >= 2:
        assert all(o["a_ret"][i] is not None for i in live if o["valid"][i])
print("infrastructure rows:", sum(o["infra"]), "A = 0; siblings keep return and u; u and x sum to 0 over the live rows")
r = dict(rows[0], pk={"fin_missing": 1}, pv=True, Gp=.3)
assert diag2_advantages([r] + rows[1:8], K_CELL, {}, .1)["A"][0] == 0.0
s = scale_of({"T4|improve": 1.0, "T4|repair": 4.0}, {"T4|improve": 2.0})
assert s["ref"] == 2.5 and s["div"] == {"T4|improve": 1.0, "T4|repair": 1.6} and abs(s["S_after"]["T4|improve"] - 1.2) < 1e-12 and s["S_after"]["T4|repair"] == 4.0
print("adv_check ok")
