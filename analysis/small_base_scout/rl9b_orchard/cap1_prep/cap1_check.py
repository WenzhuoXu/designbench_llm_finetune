"""cap1 preparation check (CPU, no model): config composition, the sampler's draw on pool_r3h_9b, estimator c with the
T1-T3 improve cells absent.

  PYTHONPATH=<harness>:<impl_cap1> <verl python> cap1_check.py --cap1 IMPL_CAP1 --r2 IMPL_R2 --pool POOL_DIR \
      --updates 24 --out PREFIX

1. Hydra composes impl_cap1/configs/b1_9b.yaml and impl_r2/configs/b1_9b.yaml as the trainer does; every leaf that
   differs is listed (no interpolation resolved).
2. Same draw with the cap1 keys absent: impl_cap1's pool.py and impl_r2's pool.py, both with run2's data config on the
   same pool, draw 4 updates x 128 with the same simulated feedback; the prefix-id sequences must be identical.
3. cap1 draw: DoptPrefixDataset with impl_cap1's data config on POOL, --updates updates x train_batch_size draws.
   Feedback per update: every drawn prefix reports one group with contrast (value 1, signal True), no sessions, so no
   prefix retires and no learner state is admitted. Every learner slot therefore hands over to a fixed entry: the upper
   bound on fixed draws per entry. Reported per update: draws per family | phase and source; over all updates: draws per
   entry (mean, max) per family | phase and per stratum.
4. Estimator c: dopt_b1c_advantages on synthetic sibling groups in the five cap1 cells only (T1-T3 repair, T4 repair /
   improve) with S = adv_scale_seed_9b_u1.json; then AdvScale.update on a temp copy: absent cells keep their seed S,
   S_ref = median over the eight cells before and after.
"""
import argparse
import importlib.util
import json
import os
import random
import shutil
import sys
import tempfile
from collections import Counter, defaultdict

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


def load_pool_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def composed(d):
    with initialize_config_dir(config_dir=os.path.abspath(d), version_base=None):
        return compose(config_name="b1_9b")


def leaves(c, pre=""):
    out = {}
    if isinstance(c, dict):
        for k, v in c.items():
            out.update(leaves(v, f"{pre}.{k}" if pre else str(k)))
    else:
        out[pre] = c
    return out


def sessions_of(drawn, u, rng):
    """Learner feedback: one finished session per draw; a repair start reaches feasibility (phase_end improve) with
    probability .4, so T1-T3 improve end states are offered to _admit."""
    out = []
    for k, e in enumerate(drawn):
        ph = "improve" if e["phase"] == "improve" or rng.random() < 0.4 else "repair"
        end = int(e["calls"]) + 2
        out.append({"log": f"/sim/u{u}_{k}_{e['prefix_id']}__s0.jsonl", "done": False, "B": end + 20,
                    "end_calls": end, "end_fit": {"k_used": 3, "prompt_len": 1000}, "phase_end": ph,
                    "decisions_end": 3, "family": e["family"], "family_id": e["family_id"],
                    "problem_id": e["problem_id"], "s_P": e.get("s_P", 1.0), "group_id": None})
    return out


def simulate(ds, n_updates, batch, learner=False):
    seq, per_update = [], []
    item = 0
    rng = random.Random(1)
    for u in range(n_updates):
        drawn = []
        for _ in range(batch):
            x = ds[item]
            item += 1
            drawn.append(x["extra_info"])
        seq += [e["prefix_id"] for e in drawn]
        groups = [{"prefix_id": e["prefix_id"], "stratum": e["stratum"], "value": 1.0, "signal": True} for e in drawn]
        src = Counter(("L" if e.get("source") == "learner" else "F") for e in drawn)
        cells = Counter(f"{e['family_id']}|{e['phase']}" for e in drawn)
        per_update.append({"cells": dict(cells), "src": dict(src), "drawn": drawn})
        ds.observe(groups, sessions_of(drawn, u, rng) if learner else [])
    return seq, per_update


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap1", required=True)
    ap.add_argument("--r2", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--updates", type=int, default=24)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {}
    c1, c2 = composed(os.path.join(a.cap1, "configs")), composed(os.path.join(a.r2, "configs"))
    l1 = leaves(OmegaConf.to_container(c1, resolve=False))
    l2 = leaves(OmegaConf.to_container(c2, resolve=False))
    res["config_diff"] = {k: {"cap1": l1.get(k), "run2": l2.get(k)} for k in sorted(set(l1) | set(l2))
                          if l1.get(k) != l2.get(k)}
    act = c1.actor_rollout_ref.actor
    res["config_cap1"] = {"ppo_mini_batch_size": act.ppo_mini_batch_size, "n": c1.actor_rollout_ref.rollout.n,
                          "lr": act.optim.lr, "lora_rank": c1.actor_rollout_ref.model.lora_rank,
                          "lora_alpha": c1.actor_rollout_ref.model.lora_alpha, "loss": act.policy_loss.loss_mode,
                          "use_kl_loss": act.use_kl_loss, "gamma": c1.algorithm.gamma, "adv_version": c1.dopt.adv_version,
                          "train_batch_size": c1.data.train_batch_size, "k_calls": c1.data.dopt_k_calls,
                          "save_freq": c1.trainer.save_freq,
                          "bypass_mode": c1.algorithm.rollout_correction.bypass_mode,
                          "total_training_steps": c1.trainer.total_training_steps,
                          "calculate_entropy": act.calculate_entropy}
    pool_file = os.path.join(a.pool, "pool.jsonl")
    m_cap1 = load_pool_module(os.path.join(a.cap1, "dopt_rl", "pool.py"), "pool_cap1")
    m_r2 = load_pool_module(os.path.join(a.r2, "dopt_rl", "pool.py"), "pool_r2")
    # 2. identity with the cap1 keys absent
    d2 = c2.data
    s_cap1, _ = simulate(m_cap1.DoptPrefixDataset(pool_file, config=d2), 4, int(d2.train_batch_size))
    s_r2, _ = simulate(m_r2.DoptPrefixDataset(pool_file, config=d2), 4, int(d2.train_batch_size))
    res["identity_keys_absent"] = {"draws": len(s_cap1), "identical": s_cap1 == s_r2,
                                   "first_difference": next((i for i, (x, y) in enumerate(zip(s_cap1, s_r2)) if x != y), None)}
    s_cap1, _ = simulate(m_cap1.DoptPrefixDataset(pool_file, config=d2), 6, int(d2.train_batch_size), learner=True)
    s_r2, _ = simulate(m_r2.DoptPrefixDataset(pool_file, config=d2), 6, int(d2.train_batch_size), learner=True)
    res["identity_keys_absent_with_learner"] = {"draws": len(s_cap1), "identical": s_cap1 == s_r2}
    # 3b. cap1 draw with simulated learner feedback (repair starts reach feasibility with probability .4)
    d1 = c1.data
    dsl = m_cap1.DoptPrefixDataset(pool_file, config=d1)
    _, perl = simulate(dsl, a.updates, int(d1.train_batch_size), learner=True)
    res["learner_per_update"] = [{"update": i + 1, "cells": p["cells"], "src": p["src"]} for i, p in enumerate(perl)]
    lc = Counter(f"{e['family_id']}|{e['phase']}" for e in dsl.entries if e.get("source") == "learner")
    res["learner_entries_end"] = dict(sorted(lc.items()))
    res["t13_improve_drawn"] = sum(p["cells"].get(f"T{k}|improve", 0) for p in perl for k in (1, 2, 3))
    # 3. cap1 draw
    ds = m_cap1.DoptPrefixDataset(pool_file, config=d1)
    res["schedule_first_32"] = ds.sched[:32]
    res["schedule_counts"] = dict(Counter(ds.sched))
    seq, per = simulate(ds, a.updates, int(d1.train_batch_size))
    res["per_update"] = [{"update": i + 1, "cells": p["cells"], "src": p["src"]} for i, p in enumerate(per)]
    tot = Counter()
    for p in per:
        tot.update(p["cells"])
    res["cells_mean_per_update"] = {k: v / a.updates for k, v in sorted(tot.items())}
    draws = Counter(seq)
    ent = {e["prefix_id"]: e for e in ds.entries}
    by_cell, by_st = defaultdict(list), defaultdict(list)
    pool_by_cell, pool_by_st = Counter(), Counter()
    for e in ds.entries:
        pool_by_cell[f"{e['family_id']}|{e['phase']}"] += 1
        pool_by_st[e["stratum"]] += 1
    for pid, n in draws.items():
        e = ent[pid]
        by_cell[f"{e['family_id']}|{e['phase']}"].append(n)
        by_st[e["stratum"]].append(n)
    res["entry_draws_by_cell"] = {k: {"pool_entries": pool_by_cell[k], "draws": sum(v), "entries_drawn": len(v),
                                      "draws_per_pool_entry": sum(v) / max(1, pool_by_cell[k]), "max": max(v)}
                                  for k, v in sorted(by_cell.items())}
    res["entry_draws_by_stratum"] = {k: {"pool_entries": pool_by_st[k], "draws": sum(v), "entries_drawn": len(v),
                                         "draws_per_pool_entry": sum(v) / max(1, pool_by_st[k]), "max": max(v)}
                                     for k, v in sorted(by_st.items())}
    probs = defaultdict(Counter)
    for pid, n in draws.items():
        e = ent[pid]
        probs[f"{e['family_id']}|{e['phase']}"][e["problem_id"]] += n
    res["problem_draws_by_cell"] = {k: {"problems": len(v), "max": max(v.values()),
                                        "mean": sum(v.values()) / len(v)} for k, v in sorted(probs.items())}
    res["stats_after"] = ds.stats()
    st = ds.state_dict()
    ds2 = m_cap1.DoptPrefixDataset(pool_file, config=d1)
    ds2.load_state_dict(st)
    res["state_roundtrip"] = {"draw_cell": ds2.prev_draw_cell == ds.prev_draw_cell, "update": ds2.update}
    # 4. estimator c with absent cells
    sys.path.insert(0, a.cap1)
    from dopt_rl.adv import AdvScale, dopt_b1c_advantages, scale_divisors, scale_ref
    seed = os.path.join(a.cap1, "configs", "adv_scale_seed_9b_u1.json")
    S = json.load(open(seed))["S"]
    rng = random.Random(0)
    uid, sess, j, c, r, u, cell = [], [], [], [], [], [], []
    cells5 = ["T1|repair", "T2|repair", "T3|repair", "T4|repair", "T4|improve"]
    for g in range(160):
        cl = cells5[g % 5]
        for s in range(4):
            for jj in range(2):
                uid.append(f"g{g}")
                sess.append(s)
                j.append(jj)
                c.append(jj)
                r.append(rng.random() * (1.0 if "repair" in cl else 0.05))
                u.append(-0.1 if rng.random() < 0.05 else 0.0)
                cell.append(cl)
    adv, ranges, counts = dopt_b1c_advantages(uid, sess, j, c, r, u, cell, S, gamma=0.95, gain=1.0)
    tmp = tempfile.mkdtemp()
    shutil.copy(seed, os.path.join(tmp, "adv_scale.json"))
    sc = AdvScale(os.path.join(tmp, "adv_scale.json"))
    before = sc.S
    sc.update(1, ranges)
    after = sc.S
    res["estimator_c"] = {"rows": len(uid), "ranges_cells": sorted(ranges), "counts": counts,
                          "S_ref_before": scale_ref(before), "S_ref_after": scale_ref(after),
                          "absent_cells_unchanged": {k: before[k] == after[k] for k in
                                                     ("T1|improve", "T2|improve", "T3|improve")},
                          "divisors_after": scale_divisors(after), "adv_finite": bool(all(abs(x) < 1e9 for x in adv)),
                          "mean_abs_adv": float(sum(abs(x) for x in adv) / len(adv))}
    shutil.rmtree(tmp)
    with open(a.out + ".json", "w") as f:
        json.dump(res, f, indent=1, default=str)
    print(json.dumps({k: res[k] for k in ("config_diff", "config_cap1", "identity_keys_absent", "identity_keys_absent_with_learner",
                                           "learner_entries_end", "t13_improve_drawn", "schedule_counts",
                                           "cells_mean_per_update", "entry_draws_by_cell", "problem_draws_by_cell",
                                           "state_roundtrip", "estimator_c")}, indent=1, default=str))
    print("per-update cells:")
    for p in res["per_update"]:
        print(p["update"], json.dumps(p["cells"], sort_keys=True), json.dumps(p["src"]))
    print("per-update cells, simulated learner feedback:")
    for p in res["learner_per_update"]:
        print(p["update"], json.dumps(p["cells"], sort_keys=True), json.dumps(p["src"]))
    print("strata:")
    for k, v in res["entry_draws_by_stratum"].items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
