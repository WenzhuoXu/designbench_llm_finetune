"""hzn1 phase A start states (coordinator 12-08 ~12:00): 100 draws, 25 per family, from pool_r3h_9b with impl_r3h's own
sampler exactly as r3h draws at its first update: DoptPrefixDataset (dopt_rl/pool.py md5 c00a909b), seed 0 (b1_9b.yaml
sets no data.seed), dopt_k_calls 10, fixed / learner / reserved-per-stratum 8 / 8 / 1, no learner entries yet, no
observe() between draws, items 0..N-1 in order (veRL SequentialSampler; family = item % 4). The first 64 draws are
r3h's update-1 starts; draws 17-25 of a family continue the same sampler state (slots 0-8 again: reserved strata, then
UCB over the family's strata by draw count, least-recently-drawn problem first).

  PYTHONPATH=<impl_r3h> <python with torch> hzn_draw.py POOL_DIR OUT_JSONL [N]

Writes OUT_JSONL (one pool entry per start, `log` relative to POOL_DIR, plus start index s and draw item) and prints the
stratum mix and the calls-left distribution."""
import collections
import json
import os
import sys

from dopt_rl.pool import DoptPrefixDataset

pool, out = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 100
cfg = {"dopt_k_calls": 10, "dopt_fix_slots": 8, "dopt_lrn_slots": 8, "dopt_fix_per_stratum": 1, "seed": 0}
ds = DoptPrefixDataset(os.path.join(pool, "pool.jsonl"), config=cfg)
rows = []
for item in range(n):
    e = dict(ds[item]["extra_info"])
    e["log"] = os.path.relpath(e["log"], pool)
    e["s"] = item
    rows.append(e)
tmp = out + ".tmp"
with open(tmp, "w", encoding="utf-8", newline="\n") as f:
    for e in rows:
        f.write(json.dumps(e, sort_keys=True) + "\n")
os.replace(tmp, out)
mix = collections.Counter(e["stratum"] for e in rows)
fam_phase = collections.Counter((e["family_id"], e["phase"]) for e in rows)
left = collections.Counter((e["family_id"], min(e["remaining"], 11)) for e in rows)
print(json.dumps({"n": len(rows), "problems": len({e["problem_id"] for e in rows}),
                  "source": dict(collections.Counter(e["source"] for e in rows)),
                  "family_phase": {f"{k[0]}|{k[1]}": v for k, v in sorted(fam_phase.items())},
                  "stratum": dict(sorted(mix.items())),
                  "calls_left_capped_11": {f"{k[0]}|{k[1]}": v for k, v in sorted(left.items())}}, indent=1))
