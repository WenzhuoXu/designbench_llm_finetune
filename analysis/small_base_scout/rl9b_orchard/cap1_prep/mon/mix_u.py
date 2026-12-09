"""Per cell of one stored update (rollout cache): draws, fixed / learner split (prefix in pool.jsonl = fixed), rows,
invalid_frac (u < 0), think budget reached (think_end == 'budget'), j = 0 rows.
  mix_u.py CACHE.pt POOL.jsonl"""
import json
import sys
from collections import Counter, defaultdict

import torch

cache, pool = sys.argv[1], sys.argv[2]
fixed = set()
for line in open(pool, encoding="utf-8"):
    if line.strip():
        fixed.add(json.loads(line)["prefix_id"])
blob = torch.load(cache, weights_only=False, map_location="cpu")


def unwrap(v):
    v = getattr(v, "data", v)
    return v if isinstance(v, dict) else {}


uid_cell, uid_src = {}, {}
rows = defaultdict(Counter)
for k, one in zip(blob["keys"], blob["rows"]):
    d = unwrap(one.get("extra_fields")).get("dopt") or {}
    uid = k.rsplit("_", 2)[0]
    cell = f"{d.get('family_id')}|{d.get('phase0')}"
    uid_cell[uid] = cell
    uid_src[uid] = "F" if d.get("prefix_id") in fixed else "L"
    rows[cell]["rows"] += 1
    rows[cell]["invalid"] += int(float(d.get("u", 0.0)) < 0)
    rows[cell]["budget"] += int(str(d.get("think_end")) == "budget")
    rows[cell]["j0"] += int(int(d.get("j", 0)) == 0)
draws = Counter((uid_cell[u], uid_src[u]) for u in uid_cell)
print("cache", cache, "global_steps", blob.get("global_steps"), "rows", len(blob["rows"]), "draws", len(uid_cell))
print("| cell | draws | fixed | learner | rows | invalid_frac | think budget reached |")
print("|---|---|---|---|---|---|---|")
for c in sorted(rows):
    f, l = draws[(c, "F")], draws[(c, "L")]
    r = rows[c]
    print("| %s | %d | %d | %d | %d | %.3f | %.3f |" % (c, f + l, f, l, r["rows"], r["invalid"] / r["rows"], r["budget"] / r["rows"]))
F = sum(v for (c, s), v in draws.items() if s == "F")
print("fixed %d, learner %d" % (F, len(uid_cell) - F))
