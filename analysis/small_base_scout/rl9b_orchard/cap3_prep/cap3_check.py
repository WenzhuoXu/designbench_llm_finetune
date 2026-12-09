"""cap3 CPU checks (envs/verl python on an Orchard CPU node; nothing is written outside --out).
  cap3_check.py --impl IMPL_CAP3 --pool POOL_DIR --bank BANK_JSONL --state CAP2_DATA_PT --scale CAP2_ADV_SCALE --out DIR
1 pool: T4|improve entries / problems by design0 sheet class (eligible = remaining >= 5), the other drawn cells.
2 draws: DoptPrefixDataset (impl_cap3 pool.py, configs/b1_9b.yaml data keys + the bank) on the pool with cap2's latest
  sampler state, the update counter set to 44 (cap2's last), 24 updates of 128 draws; observe() gets every drawn group
  with a signal (no retirement) and no sessions (no learner admission): the learner halves fall back to fixed entries,
  the upper bound of fixed draws. Per update: draws per key / cell / source, realised T4 class, anchor band and strata.
3 reward: call_reward per cell on fixed held states (T4|improve log units, the others linear / s_P).
4 scale: build_cap3_seed.sh's adv_scale edit on a copy of cap2's file -> cells pending a re-seed.
5 config: hydra compose of b1_9b.yaml (verl's ppo_trainer defaults) and the agent loop yaml keys."""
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
ap.add_argument("--bank", required=True)
ap.add_argument("--state", required=True)
ap.add_argument("--scale", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--updates", type=int, default=24)
ap.add_argument("--start-update", type=int, default=44)
a = ap.parse_args()
sys.path.insert(0, a.impl)
os.makedirs(a.out, exist_ok=True)
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from dopt_rl.pool import ANCHOR, DoptPrefixDataset, _key_cell, _sheets0_of_log  # noqa: E402

cfg = OmegaConf.load(os.path.join(a.impl, "configs", "b1_9b.yaml"))
data = cfg.data
need = {str(k): int(v) for k, v in dict(data.dopt_cell_min_remaining).items()}
counts = {str(k): int(v) for k, v in dict(data.dopt_cell_counts).items()}
cells = {_key_cell(k) for k in counts}
k2 = int(data.dopt_k_calls)

# ── 1 pool ──────────────────────────────────────────────────────────────────────
E = [json.loads(l) for l in open(os.path.join(a.pool, "pool.jsonl"), encoding="utf-8") if l.strip()]
for e in E:
    if not os.path.isabs(e["log"]):
        e["log"] = os.path.join(a.pool, e["log"])
print("== 1 pool", len(E), "entries")
by = defaultdict(Counter)
for e in E:
    c = f"{e['family_id']}|{e['phase']}"
    by[c]["all"] += 1
    by[c]["elig"] += int(e["remaining"] >= need.get(c, k2))
for c in sorted(by):
    print("  %-11s entries %5d  eligible (remaining >= %d) %5d%s" % (c, by[c]["all"], need.get(c, k2), by[c]["elig"],
          "" if c in cells else "   (not drawn)"))
s0 = {}
for e in E:
    if e["family_id"] == "T4" and e["problem_id"] not in s0:
        s0[e["problem_id"]] = _sheets0_of_log(e["log"])
print("  T4 problems in the pool by design0 sheet count:", dict(sorted(Counter(s0.values()).items(), key=lambda x: str(x[0]))))
T4i = [e for e in E if e["family_id"] == "T4" and e["phase"] == "improve"]
T4r = [e for e in E if e["family_id"] == "T4" and e["phase"] == "repair"]
for name, sel in (("improve (all)", T4i), ("improve, remaining >= 5", [e for e in T4i if e["remaining"] >= 5])):
    for cls in ("sheets", "bare"):
        es = [e for e in sel if (s0[e["problem_id"]] or 0) > 0] if cls == "sheets" else [e for e in sel if (s0[e["problem_id"]] or 0) == 0]
        st = Counter(e["stratum"] for e in es)
        print("  T4 %-24s %-6s entries %5d problems %3d per stratum %s" % (name, cls, len(es), len({e["problem_id"] for e in es}),
              dict(sorted(st.items()))))
print("  T4 repair problems: %d (sheets %d, bare %d)" % (len({e["problem_id"] for e in T4r}),
      len({e["problem_id"] for e in T4r if (s0[e["problem_id"]] or 0) > 0}), len({e["problem_id"] for e in T4r if (s0[e["problem_id"]] or 0) == 0})))
B = [json.loads(l) for l in open(a.bank, encoding="utf-8") if l.strip()]
bb = defaultdict(lambda: [0, set()])
for e in B:
    bb[e["stratum"]][0] += 1
    bb[e["stratum"]][1].add(e["problem_id"])
print("  bank:", {k: (v[0], len(v[1])) for k, v in sorted(bb.items())}, "(entries, problems); prompt_len max",
      max(e["prompt_len"] for e in B), "remaining min", min(e["remaining"] for e in B))

# ── 2 draws ─────────────────────────────────────────────────────────────────────
print("== 2 draws (cap2 sampler state %s, update counter -> %d)" % (a.state, a.start_update))
dcfg = OmegaConf.to_container(data, resolve=False)
dcfg = {k: v for k, v in dcfg.items() if k.startswith("dopt_") or k in ("train_batch_size", "seed")}
dcfg["dopt_init_state"] = ""
dcfg["dopt_anchor_bank"] = a.bank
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
print("  loaded: sampler update %d -> set to %d; learner entries %d %s" % (ds.update, a.start_update,
      sum(1 for e in ds.entries if ds._is_learner(e)),
      dict(sorted(Counter(f"{e['family_id']}|{e['phase']}" for e in ds.entries if ds._is_learner(e)).items()))))
ds.update = a.start_update
rows = []
item = 0
anc = Counter()
ancp = defaultdict(Counter)
for u in range(a.updates):
    band = ds.anchor_band()
    drawn = []
    for _ in range(128):
        x = ds[item]
        item += 1
        drawn.append(x["extra_info"])
    keyc = Counter()
    for e in drawn:
        cell = f"{e['family_id']}|{e['phase']}"
        src = "A" if e.get("source") == "anchor" else ("L" if e.get("source") == "learner" else "F")
        if cell == "T4|improve":
            cell += "#" + ds._cls_of(e)
        if cell == ANCHOR:
            cell = e["stratum"]
            anc[e["prefix_id"]] += 1
            ancp[e["stratum"]][e["problem_id"]] += 1
        keyc[f"{cell}|{src}"] += 1
    bad = [e for e in drawn if e.get("source") != "anchor" and (e["remaining"] < need.get(f"{e['family_id']}|{e['phase']}", k2)
           or f"{e['family_id']}|{e['phase']}" not in cells)]
    groups = [{"prefix_id": e["prefix_id"], "stratum": e["stratum"], "value": 1.0, "signal": True} for e in drawn]
    ds.observe(groups, [])
    stt = ds.stats()
    rows.append({"update_before": ds.update - 1, "step": ds.update, "band": band, "keys": dict(sorted(keyc.items())),
                 "ineligible": len(bad), "cross_cell": stt.get("dopt_pool/cross_cell"),
                 "draws_key": {k[len("dopt_pool/draws_key/"):]: v for k, v in stt.items() if k.startswith("dopt_pool/draws_key/")}})
    if u in (0, 8, 16, a.updates - 1):
        print("  step %d (band b%d): %s ineligible %d cross_cell %s" % (ds.update, band, rows[-1]["keys"], len(bad), stt.get("dopt_pool/cross_cell")))
print("  ineligible draws over %d updates: %d; cross-cell %s" % (a.updates, sum(r["ineligible"] for r in rows),
      sum(r["cross_cell"] or 0 for r in rows)))
for st_ in sorted(ancp):
    pv = np.array(list(ancp[st_].values()))
    ev = np.array([anc[e["prefix_id"]] for e in B if e["stratum"] == st_])
    print("  %s: draws %d over %d problems (per problem min %d max %d), per start min %d median %d max %d, starts never drawn %d of %d"
          % (st_, pv.sum(), len(pv), pv.min(), pv.max(), ev.min(), int(np.median(ev)), ev.max(), int((ev == 0).sum()), len(ev)))
json.dump(rows, open(os.path.join(a.out, "draws_sim.json"), "w"), indent=0)

# ── 3 reward ────────────────────────────────────────────────────────────────────
print("== 3 reward")
from dopt_rl.reward import HeldState, call_reward  # noqa: E402

for (b, af) in ((34.0, 3.0), (3.0, 0.3), (0.3, 0.03), (0.03, 0.0), (5.0, 5.0)):
    r, _ = call_reward(HeldState(True, b), HeldState(True, af), "ok", "min", 34.0, "improve", cell="T4|improve")
    rl, _ = call_reward(HeldState(True, b), HeldState(True, af), "ok", "min", 34.0, "improve", cell="T4|repair")
    print("  T4 cost %.2f -> %.2f: T4|improve (log) r %.4f | linear / s_P(34) r %.4f" % (b, af, r, rl))
r, _ = call_reward(HeldState(True, 1000.0), HeldState(True, 900.0), "ok", "min", 1000.0, "anchor", cell="T3|anchor")
print("  T3|anchor mass 1000 -> 900, s_P 1000: r %.4f (linear)" % r)
r, _ = call_reward(HeldState(True, 50.0), HeldState(True, 55.0), "ok", "max", 50.0, "improve", cell="T2|improve")
print("  T2|improve L/D 50 -> 55, s_P 50: r %.4f (linear)" % r)
r, u = call_reward(HeldState(True, 3.0), HeldState(True, 3.0), "refused", "min", 34.0, "improve", cell="T4|improve")
print("  T4|improve refused: r %.4f u %.2f" % (r, u))

# ── 4 scale ─────────────────────────────────────────────────────────────────────
print("== 4 adv_scale (build_cap3_seed.sh edit on a copy of %s)" % a.scale)
st = json.load(open(a.scale))
c = "T4|improve"
rec = {"S": st["S"].get(c), "reseeded": (st.get("reseeded") or {}).get(c)}
(st.get("reseeded") or {}).pop(c, None)
(st.get("reseed_buf") or {}).pop(c, None)
st["cap2_T4_improve"] = rec
sc = os.path.join(a.out, "adv_scale_cap3_copy.json")
json.dump(st, open(sc, "w"), indent=1)
from dopt_rl.adv import AdvScale, scale_divisors, scale_ref  # noqa: E402

A = AdvScale(sc)
rc = [str(x) for x in cfg.dopt.adv_reseed_cells]
print("  S carried:", {k: round(v, 4) for k, v in sorted(A.S.items())}, "S_ref %.4f" % scale_ref(A.S))
print("  reseeded:", A.reseeded, "| pending at step 45:", [x for x in rc if x not in A.reseeded])

# ── 5 config ────────────────────────────────────────────────────────────────────
print("== 5 config")
from hydra import compose, initialize_config_dir  # noqa: E402

os.environ.setdefault("DOPT_B1_ANCHOR_BANK", a.bank)
with initialize_config_dir(config_dir=os.path.join(a.impl, "configs"), version_base=None):
    c = compose(config_name="b1_9b")
print("  composed: adv_version", c.dopt.adv_version, "gamma", c.algorithm.gamma, "gamma_cells", dict(c.dopt.gamma_cells),
      "| reseed", list(c.dopt.adv_reseed_cells),
      "| mini batch", c.actor_rollout_ref.actor.ppo_mini_batch_size, "n", c.actor_rollout_ref.rollout.n,
      "| total steps", c.trainer.total_training_steps, "| kl", c.actor_rollout_ref.actor.use_kl_loss,
      "| bypass", c.algorithm.rollout_correction.bypass_mode, "| loss_agg", c.actor_rollout_ref.actor.loss_agg_mode,
      "| lr", c.actor_rollout_ref.actor.optim.lr, "| train_batch", c.data.train_batch_size)
print("  data keys:", dict(c.data.dopt_cell_counts), dict(c.data.dopt_cell_fix_lrn), dict(c.data.dopt_cell_min_remaining),
      c.data.dopt_anchor_bank, c.data.dopt_anchor_start, c.data.dopt_anchor_band_len, c.data.dopt_anchor_native_slots)
print("  sampling: T", c.actor_rollout_ref.rollout.temperature, "top_p", c.actor_rollout_ref.rollout.top_p,
      "top_k", c.actor_rollout_ref.rollout.top_k)
al = OmegaConf.load(os.path.join(a.impl, "configs", "agent_loops_9b.yaml"))[0]
print("  agent loop:", al.k_calls, dict(al.cell_windows), list(al.call_weight_cells), al.presence_penalty)
