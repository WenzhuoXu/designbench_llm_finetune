"""check_pool_diag2.py HELDOUT_T4.jsonl [UPDATES]: the two pool gates of diag2 on the start pool and on the run's own draws (config values from the environment).
  gate 2   no T4 start, and no T4 draw of the updates, is a problem of the held-out T4 file (only its problem ids are read)
  gate 3   no T1pub anchor entry comes from a Flash episode: `source` is base or initial, and the episode log's header names no Flash model
Prints one JSON line; exit 1 when a gate fails."""
import json
import os
import sys
from collections import Counter

from dopt_rl.pool_diag2 import ANCHORS, IMP, SCHED, T1_SOURCES, Diag2PoolDataset

held = {json.loads(x)["problem_id"] for x in open(sys.argv[1], encoding="utf-8") if x.strip()}
NU = int(sys.argv[2]) if len(sys.argv) > 2 else 40
E = os.environ
ds = Diag2PoolDataset([], None, None, {"dopt_t4_pools": E["DOPT_DIAG2_T4_POOLS"], "dopt_t4_witness": E["DOPT_DIAG2_T4_WITNESS"], "dopt_fixed_pkb1": E["DOPT_GPK_FIXED_PKB1"],
                                       "dopt_anchor_pool": E["DOPT_SGO_T2PUB_ANCHORS"], "train_batch_size": len(SCHED), "seed": 0})
flash = {}
def is_flash(e):
    p = e["log"]
    if p not in flash:
        with open(p, encoding="utf-8") as f:
            h = json.loads(f.readline())
        h.pop("problem", None)
        h.pop("witnesses_private", None)
        flash[p] = "flash" in json.dumps(h).lower()
    return flash[p] or e.get("source") not in T1_SOURCES
boards = {v["board"] for v in ds.meta.values()}
bad_pool = sum(is_flash(e) for e in ds.t1)
n = len(SCHED)
over = drawn_flash = 0
c, uniq, bd, fb = Counter(), set(), Counter(), 0
for u in range(NU):
    for i in range(n):
        x = ds[u * n + i]["extra_info"]
        if x.get("anchor"):
            c["anchor|" + x["family_id"]] += 1
            drawn_flash += x["family_id"] == "T1pub" and is_flash(x)
        else:
            m = ds.meta[x["prefix_id"]]
            over += x["problem_id"] in held
            c[x["cell"] + (f"|{m['cls']}" if x["cell"] == IMP else "")] += 1
            c[f"{x['cell']}|n{m['n']}"] += 1
            uniq.add(x["prefix_id"])
            bd[x["problem_id"]] += 1
            assert x["window"] == min(3 if x["cell"] == IMP else 2, int(x["remaining"])), x["window"]
    fb += sum(v for k, v in ds.draws.items() if "fallback" in k)
    ds.end_update()
out = {"heldout_T4": len(held), "T4_boards": len(boards), "T4_starts": len(ds.meta), "left_out_witness": ds.left_out, "pool_overlap": len(boards & held), "T1pub_entries": len(ds.t1),
       "T1pub_flash_entries": bad_pool, "updates": NU, "drawn_overlap": over, "drawn_T1pub_anchors": ANCHORS.count("T1pub") * NU, "drawn_flash": drawn_flash,
       "draws": dict(sorted(c.items())), "fallback_draws": fb, "distinct_starts_drawn": len(uniq), "boards_drawn": len(bd), "draws_per_board_min_max": [min(bd.values()), max(bd.values())]}
print(json.dumps(out))
sys.exit(1 if (boards & held) or over or bad_pool or drawn_flash or len(held) != 10 else 0)
