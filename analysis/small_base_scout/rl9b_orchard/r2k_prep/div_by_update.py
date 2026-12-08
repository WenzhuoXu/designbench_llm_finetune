"""Per update k: max |logged dopt/adv_div at k - scale_divisors(S after k-1)| and the same against S after k.
usage: python div_by_update.py TRAIN_LOG SEED_JSON IMPL_DIR"""
import json
import re
import sys

log_path, seed_path, impl = sys.argv[1:4]
sys.path.insert(0, impl)
from dopt_rl.adv import scale_divisors  # noqa: E402

pat_step = re.compile(r"\bstep:(\d+) - ")
pat_kv = re.compile(r"dopt/(adv_range|adv_div)/([^:\s]+):([-+0-9.eE]+)")
ranges, divs = {}, {}
for line in open(log_path, encoding="utf-8", errors="replace"):
    m = pat_step.search(line)
    if not m or "dopt/adv_" not in line:
        continue
    s = int(m.group(1))
    if s in ranges:
        continue
    r, d = {}, {}
    for kind, cell, v in pat_kv.findall(line):
        (r if kind == "adv_range" else d)[cell] = float(v)
    ranges[s], divs[s] = r, d
seed = json.load(open(seed_path, encoding="utf-8"))
b = float(seed.get("beta", 0.2))


def replay(upto):
    S = dict(seed["S"])
    for s in range(1, upto + 1):
        for k, v in ranges[s].items():
            S[k] = v if k not in S else (1.0 - b) * S[k] + b * v
    return S


for k in sorted(divs):
    dv0, dv1 = scale_divisors(replay(k - 1)), scale_divisors(replay(k))
    e0 = max(abs(float(dv0[c]) - divs[k][c]) for c in divs[k])
    e1 = max(abs(float(dv1[c]) - divs[k][c]) for c in divs[k])
    tag = "S after k-1" if e0 < 1e-9 else ("S after k (k folded before it ran)" if e1 < 1e-9 else "NEITHER")
    print(f"update {k:3d}: vs S(k-1) {e0:.2e}  vs S(k) {e1:.2e}  -> {tag}")
