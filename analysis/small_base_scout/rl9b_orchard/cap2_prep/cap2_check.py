"""cap2 CPU checks (Orchard login node, envs/verl python; nothing is written outside --out).
  cap2_check.py --impl IMPL_CAP2 --pool POOL_DIR --state CAP1_DATA_PT --cache CAP1_CACHE_PT --scale CAP1_ADV_SCALE --out DIR
1 pool: entries per cell with remaining >= the cell's need; T2|improve eligible entries, problems, per stratum.
2 draws: DoptPrefixDataset (impl_cap2 pool.py, configs/b1_9b.yaml data keys) on the pool with cap1's sampler state, 24
  updates of 128 draws; observe() gets every drawn group with a signal (no retirement) and no sessions (no learner
  admission), so T2|improve's learner half falls back to fixed entries every update: the upper bound of fixed draws.
3 estimator: h with gamma_cells and the re-seed on cap1's stored update rows, against a copy of cap1's adv_scale.json.
4 config: hydra compose of b1_9b.yaml (verl's ppo_trainer defaults) and the agent loop yaml keys."""
import argparse
import json
import os
import shutil
import sys
from collections import Counter, defaultdict

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--impl", required=True)
ap.add_argument("--pool", required=True)
ap.add_argument("--state", required=True)
ap.add_argument("--cache", required=True)
ap.add_argument("--scale", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--updates", type=int, default=24)
a = ap.parse_args()
sys.path.insert(0, a.impl)
os.makedirs(a.out, exist_ok=True)
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

cfg = OmegaConf.load(os.path.join(a.impl, "configs", "b1_9b.yaml"))
data = cfg.data
need = {str(k): int(v) for k, v in dict(data.dopt_cell_min_remaining).items()}
counts = {str(k): int(v) for k, v in dict(data.dopt_cell_counts).items()}
k2 = int(data.dopt_k_calls)

# ── 1 pool ──────────────────────────────────────────────────────────────────────
E = [json.loads(l) for l in open(os.path.join(a.pool, "pool.jsonl"), encoding="utf-8") if l.strip()]
print("== 1 pool", len(E), "entries")
by = defaultdict(Counter)
for e in E:
    c = f"{e['family_id']}|{e['phase']}"
    by[c]["all"] += 1
    by[c]["elig"] += int(e["remaining"] >= need.get(c, k2))
for c in sorted(by):
    print("  %-11s entries %5d  eligible (remaining >= %d) %5d%s" % (c, by[c]["all"], need.get(c, k2), by[c]["elig"],
          "" if c in counts else "   (not drawn)"))
T2 = [e for e in E if e["family_id"] == "T2" and e["phase"] == "improve" and e["remaining"] >= need["T2|improve"]]
st = Counter(e["stratum"] for e in T2)
src = Counter(e["source"] for e in T2)
probs = Counter(e["problem_id"] for e in T2)
print("  T2|improve eligible: %d entries, %d problems, per stratum %s, by source %s" % (len(T2), len(probs), dict(sorted(st.items())), dict(src)))
print("  T2|improve entries per problem: min %d median %d max %d" % (min(probs.values()), int(np.median(list(probs.values()))), max(probs.values())))
rem = Counter(min(e["remaining"], 40) // 5 * 5 for e in T2)
print("  T2|improve eligible by remaining (5-bins):", dict(sorted(rem.items())))

# ── 2 draws ─────────────────────────────────────────────────────────────────────
print("== 2 draws (cap1 sampler state %s)" % a.state)
from dopt_rl.pool import DoptPrefixDataset, FOREVER  # noqa: E402

dcfg = OmegaConf.to_container(data, resolve=False)
dcfg = {k: v for k, v in dcfg.items() if k.startswith("dopt_") or k in ("train_batch_size", "seed")}
dcfg["dopt_init_state"] = ""
ds = DoptPrefixDataset(os.path.join(a.pool, "pool.jsonl"), config=dcfg)
blob = torch.load(a.state, weights_only=False, map_location="cpu")


def find(o, depth=0):
    if isinstance(o, dict):
        if "learner" in o and isinstance(o["learner"], list):
            return o
        for v in o.values():
            r = find(v, depth + 1) if depth < 6 else None
            if r is not None:
                return r
    return None


s = find(blob)
assert s is not None, "no sampler state in " + a.state
ds.load_state_dict(s)
lc = Counter(f"{e['family_id']}|{e['phase']}" for e in ds.entries if ds._is_learner(e))
print("  loaded: sampler update %d, learner entries %d %s, target strata %d" % (ds.update, sum(lc.values()), dict(sorted(lc.items())), len(ds.target_strata)))
fixc = {k: v for k, v in sorted(ds.fix_count.items()) if k.split("|")[0] + "|" + k.split("|")[1] in counts}
print("  eligible fixed entries per drawn stratum:", fixc)
print("  drawable fixed strata (>= %d eligible):" % ds.fix_min, [k for k, v in fixc.items() if v >= ds.fix_min])
per_entry = Counter()
rows = []
item = 0
for u in range(a.updates):
    drawn = []
    for _ in range(128):
        x = ds[item]
        item += 1
        drawn.append(x["extra_info"])
    cs = Counter((f"{e['family_id']}|{e['phase']}", "L" if e.get("source") == "learner" else "F") for e in drawn)
    for e in drawn:
        if e.get("source") != "learner" and e["family_id"] == "T2" and e["phase"] == "improve":
            per_entry[e["prefix_id"]] += 1
    bad = [e for e in drawn if e["remaining"] < need.get(f"{e['family_id']}|{e['phase']}", k2)
           or f"{e['family_id']}|{e['phase']}" not in counts]
    groups = [{"prefix_id": e["prefix_id"], "stratum": e["stratum"], "value": 1.0, "signal": True} for e in drawn]
    ds.observe(groups, [])
    stt = ds.stats()
    rows.append({"update": ds.update, "cells": {f"{c}|{s_}": n for (c, s_), n in sorted(cs.items())},
                 "ineligible": len(bad), "cross_cell": stt.get("dopt_pool/cross_cell")})
    if u < 2 or u == a.updates - 1:
        print("  update %d: %s ineligible %d cross_cell %s" % (ds.update, rows[-1]["cells"], len(bad), stt.get("dopt_pool/cross_cell")))
tot_bad = sum(r["ineligible"] for r in rows)
print("  ineligible draws over %d updates: %d" % (a.updates, tot_bad))
n_el = len(T2)
v = np.array([per_entry.get(e["prefix_id"], 0) for e in T2])
print("  T2|improve fixed draws over %d updates: %d (upper bound: no T2 learner states), per eligible entry mean %.2f, "
      "median %d, max %d, entries never drawn %d of %d" % (a.updates, v.sum(), v.mean(), int(np.median(v)), v.max(), int((v == 0).sum()), n_el))
lower = 96 + 48 * (a.updates - 1)
print("  lower bound (learner half from update 22 on): %d fixed draws, %.2f per eligible entry" % (lower, lower / n_el))
json.dump(rows, open(os.path.join(a.out, "draws_sim.json"), "w"), indent=0)

# ── 3 estimator ─────────────────────────────────────────────────────────────────
print("== 3 estimator h + gamma_cells + reseed on", a.cache)
from dopt_rl.adv import (OMEGA, SCALE_MIN_ROWS_BRANCH, AdvScale, dopt_b1c_advantages, parse_key,  # noqa: E402
                         scale_divisors, scale_ref)

blob = torch.load(a.cache, weights_only=False, map_location="cpu")


def unwrap(x):
    x = getattr(x, "data", x)
    return x if isinstance(x, dict) else {}


R = []
for k, one in zip(blob["keys"], blob["rows"]):
    d = unwrap(one.get("extra_fields")).get("dopt") or {}
    uu, ss, jj = parse_key(k)
    R.append((uu, ss, int(d.get("j", jj)), int(d.get("c", 0)), float(d.get("r", 0.0)), float(d.get("u", 0.0)),
              f"{d.get('family_id')}|{d.get('phase0')}"))
cols = tuple(list(x) for x in zip(*R))
sc = os.path.join(a.out, "adv_scale_copy.json")
shutil.copy(a.scale, sc)
A = AdvScale(sc)
gc = {str(k): float(v) for k, v in dict(cfg.dopt.gamma_cells).items()}
kw = dict(gamma=float(cfg.algorithm.gamma), omega=OMEGA, gain=A.gain, branch_only=True, up_cap=None,
          min_rows=SCALE_MIN_ROWS_BRANCH, gamma_cells=gc)
print("  carried S:", {k: round(v, 4) for k, v in sorted(A.S.items())}, "S_ref %.4f" % scale_ref(A.S))
st0 = {}
dopt_b1c_advantages(*cols, {}, stats=st0, **kw)
cells = [str(c) for c in cfg.dopt.adv_reseed_cells]
new = A.reseed(int(blob.get("global_steps", 0)), {c: st0[c]["ret_vals"] for c in cells if c in st0}, kw["min_rows"])
S = A.S
adv, ranges, nn = dopt_b1c_advantages(*cols, S, stats={}, **kw)
div = scale_divisors(S)
print("  re-seeded now:", {k: round(v, 4) for k, v in sorted(new.items())}, "| pending:", [c for c in cells if c not in A.reseeded])
print("  S after:", {k: round(v, 4) for k, v in sorted(S.items())}, "S_ref %.4f" % scale_ref(S))
print("  divisors:", {k: round(v, 3) for k, v in sorted(div.items())})
j = np.array(cols[2])
print("  rows %d, j>=1 rows with A != 0: %d, j=0 rows with A != 0: %d" % (len(R), int(((j >= 1) & (np.abs(adv) > 1e-12)).sum()),
      int(((j == 0) & (np.abs(adv) > 1e-12)).sum())))
again = A.reseed(int(blob.get("global_steps", 0)), {c: st0[c]["ret_vals"] for c in cells if c in st0}, kw["min_rows"])
print("  second reseed call (replay) changes:", again)

# ── 4 config ────────────────────────────────────────────────────────────────────
print("== 4 config")
from hydra import compose, initialize_config_dir  # noqa: E402

with initialize_config_dir(config_dir=os.path.join(a.impl, "configs"), version_base=None):
    c = compose(config_name="b1_9b")
print("  composed: adv_version", c.dopt.adv_version, "gamma", c.algorithm.gamma, "gamma_cells", dict(c.dopt.gamma_cells),
      "| mini batch", c.actor_rollout_ref.actor.ppo_mini_batch_size, "n", c.actor_rollout_ref.rollout.n,
      "| total steps", c.trainer.total_training_steps, "| kl", c.actor_rollout_ref.actor.use_kl_loss,
      "| bypass", c.algorithm.rollout_correction.bypass_mode, "| loss_agg", c.actor_rollout_ref.actor.loss_agg_mode,
      "| lr", c.actor_rollout_ref.actor.optim.lr, "| train_batch", c.data.train_batch_size)
print("  data cell keys:", dict(c.data.dopt_cell_counts), dict(c.data.dopt_cell_fix_lrn), dict(c.data.dopt_cell_min_remaining))
al = OmegaConf.load(os.path.join(a.impl, "configs", "agent_loops_9b.yaml"))[0]
print("  agent loop:", al.k_calls, dict(al.cell_windows), list(al.call_weight_cells), al.presence_penalty)
try:
    from dopt_rl.harness_worker import call_weight  # noqa: E402  (imports dopt: needs the harness on sys.path)
    print("  call_weight c=1 %.4f c=20 %.4f c=40 %.4f" % (call_weight(1), call_weight(20), call_weight(40)))
except Exception as ex:  # noqa: BLE001  checked under the bundle python by the caller
    print("  harness_worker not importable here (%s); checked under DOPT_PYTHON" % type(ex).__name__)
