"""rs16_draw.py POOL N (verl python, PYTHONPATH = harness_rs1:impl_rev16, CPU): build RevPoolDataset on POOL as the config does and print
what N updates draw: slots by cell and half, reverse windows by cell and k, problems; one retirement and a state_dict round trip."""
import collections
import json
import sys

from dopt_rl.pool_rev16 import RevPoolDataset

pool, n = sys.argv[1], int(sys.argv[2])
R9 = "/project/community/wxu2/dopt_b1_9b"
cfg = {"train_batch_size": 96, "seed": 0, "dopt_reverse_pool": pool + "/pool.jsonl", "dopt_fixed_new": pool + "/fixed_new.jsonl",
       "dopt_fixed_27b": pool + "/fixed_27b.jsonl", "dopt_fixed_pkb1": R9 + "/pool_pkb1/pool.jsonl",
       "dopt_anchor_pool": R9 + "/mfr1_prep/anchor_t2pub/pool.jsonl", "dopt_t3_anchor_pool": R9 + "/pool_pkb1/pool.jsonl"}
ds = RevPoolDataset(None, config=cfg)
print(json.dumps(ds.stats(), indent=0))
C, P = collections.Counter(), collections.defaultdict(set)
for u in range(n):
    last = None
    for i in range(96):
        x = ds[i]["extra_info"]
        g = x.get("sgo") or {}
        h = g.get("half") or "anchor"
        C[f"{h} {x.get('cell') or x.get('family_id')} window {x.get('window')}" if h == "reverse" else f"{h} {x.get('cell') or x.get('family_id')}"] += 1
        P[f"{h} {x.get('cell')}"].add(x["problem_id"])
        if h == "reverse":
            assert "gpk" not in x and "targets" not in x and g["R_T"] > 0 and x["window"] <= x["remaining"], x["prefix_id"]
            last = (x["prefix_id"], x["window"])
    m = ds.end_update([last] if u == 0 else [])
    if u == 0:
        assert m["rev_pool/retired_now"] == 1.0
        s = ds.state_dict()
        d2 = RevPoolDataset(None, config=cfg)
        d2.load_state_dict(s)
        assert d2.gone == ds.gone and d2.rng.getstate() == ds.rng.getstate() and last[1] in d2.gone[last[0]]
print(json.dumps(dict(sorted(C.items())), indent=0), {k: len(v) for k, v in P.items()})
