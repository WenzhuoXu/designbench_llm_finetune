"""cap4v dry build (stage 64; coordinator 12-09 build order: "Dry build against cap2's step-44 checkpoint as you did for cap4").
verl python, CPU node; nothing of the start run is written.

  draw    python scripts/dry_build_cap4v.py draw --config configs/b1_9b_cap4v.yaml --state <run>/ckpt_gpg/global_step_N/data.pt
              --out <dir>
          dopt_rl/pool.py DoptPrefixDataset from the config's data section over pool_r3h_9b, the start checkpoint's sampler /
          learner-pool state restored, one update's train_batch_size starts drawn (family round robin, dopt_fam_fix_lrn,
          dopt_fix_per_stratum): per family fixed / learner, phase, call bins of the fixed starts, reserved strata.
  credit  python scripts/dry_build_cap4v.py credit --config configs/b1_9b_cap4v.yaml --run <run> --step N --out <dir>
          the stored update N of <run> (rollout_cache/gpg_stepN.pt rows, rollouts_gpg/stepN session logs) through the trainer's
          own cap4v code (DoptTrainerSync._g_init / _g_prepare / _g_advantages / _g_refresh, bound to a stand-in object):
          prover hook (servers on this node; START.json `since` 0, so the generation-phase server takes the stored logs at
          once; no companions), extractor against the archive, V_F v4 scores, estimator g with update-1 self-seeding, the
          background refresh; wall time of each part, the update's metrics, row / log alignment.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import torch
from omegaconf import OmegaConf

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)


def _find(d, want):
    if isinstance(d, dict):
        if all(k in d for k in want):
            return d
        for v in d.values():
            r = _find(v, want)
            if r is not None:
                return r
    return None


def draw(a):
    from dopt_rl.pool import FAMILIES, DoptPrefixDataset
    cfg = OmegaConf.load(a.config)
    data = cfg.data
    ds = DoptPrefixDataset(a.pool, config=data)
    raw = torch.load(a.state, weights_only=False)
    st = _find(raw, ("learner", "target_strata", "update"))
    assert st is not None, f"no dataset state in {a.state}"
    ds.load_state_dict(st)
    tb = int(data.train_batch_size)
    rows = []
    for item in range(tb):
        fam = FAMILIES[item % len(FAMILIES)]
        e = ds[item]["extra_info"]
        rows.append({"family": fam, "cell": f"{e['family_id']}|{e['phase']}", "src": "L" if e.get("source") == "learner" else "F",
                     "stratum": e["stratum"], "problem": e["problem_id"], "remaining": e.get("remaining")})
    by = defaultdict(Counter)
    for r in rows:
        by[r["family"]][r["src"]] += 1
        by[r["family"]]["cell=" + r["cell"]] += 1
        if r["src"] == "F":
            by[r["family"]]["bin=" + r["stratum"].split("|", 1)[1]] += 1
    eligible = {f: [s for s in ds.target_strata if s.startswith(f + "|") and ds._arm_ok(s, "F")] for f in FAMILIES}
    lines = [f"# cap4v dry build: one update's starts ({os.path.basename(a.config)})", "",
             f"State {a.state} (sampler update {st['update']}, {len(st.get('learner', []))} learner entries); pool {a.pool}; "
             f"{tb} starts drawn, nothing written back. dopt_fam_fix_lrn {dict(data.dopt_fam_fix_lrn)}, "
             f"dopt_fix_per_stratum {ds.fix_per_stratum}, dopt_fix_min_entries {ds.fix_min}.", "",
             "| family | drawn | fixed | learner | cells | fixed starts by phase-call bin | eligible fixed strata | problems |",
             "|---|---|---|---|---|---|---|---|"]
    for f in FAMILIES:
        c = by[f]
        cells = ", ".join(f"{k[5:]} {v}" for k, v in sorted(c.items()) if k.startswith("cell="))
        bins = " ".join(f"{k[4:]}:{v}" for k, v in sorted(c.items()) if k.startswith("bin="))
        probs = len({r["problem"] for r in rows if r["family"] == f})
        lines.append(f"| {f} | {c['F'] + c['L']} | {c['F']} | {c['L']} | {cells} | {bins or '-'} | "
                     f"{len(eligible[f])} ({' '.join(s.split('|', 1)[1] for s in eligible[f])}) | {probs} |")
    tot = Counter(r["src"] for r in rows)
    lines += ["", f"Total {len(rows)}: fixed {tot['F']}, learner {tot['L']}.", ""]
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "draw.md"), "w").write("\n".join(lines) + "\n")
    with open(os.path.join(a.out, "draw.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("\n".join(lines), flush=True)


def credit(a):
    from dopt_rl import trainer as TR
    from dopt_rl.adv import AdvScale
    cfg = OmegaConf.load(a.config)
    d = OmegaConf.to_container(cfg.dopt, resolve=True)
    d["prover_companions"] = 0                          # dry build: this node only
    d["prover_procs_gen"] = d["prover_procs_tail"] = 8  # dry build on 32 cores: prover path only (its tail is from the
                                                        # simulation); the extractor and refresh keep their own processes
    os.makedirs(a.out, exist_ok=True)

    class Stand:                                        # the trainer's cap4v methods on a stand-in object
        pass
    for nm in ("_g_init", "_vf_env", "_vf_models", "_g_prepare", "_g_refresh", "_g_delta", "_g_advantages"):
        setattr(Stand, nm, getattr(TR.DoptTrainerSync, nm))
    T = Stand()
    T.dopt_run = a.out
    T.global_steps = int(a.step)
    T._adv_scale = AdvScale(os.path.join(a.out, "adv_scale.json"))      # absent: update 1 self-seeds
    t0 = time.time()
    T._g_init(d)
    t_init = time.time() - t0
    blob = torch.load(os.path.join(a.run, "rollout_cache", f"gpg_step{int(a.step)}.pt"), weights_only=False)
    keys = list(blob["keys"])
    efs = [TR._unwrap(r.get("extra_fields")) for r in blob["rows"]]
    rows = TR._row_table(keys, efs)
    rows = [r for r in rows if not str(r["uid"]).startswith("pad")]
    for r in rows:                                      # the stored session logs (rollouts_gpg) of this run
        s = r.get("session") or {}
        if s.get("log") and not os.path.isabs(s["log"]):
            s["log"] = os.path.join(T.rollout_root, f"step{int(a.step):05d}", s["log"])
    n_sess = len({(r["uid"], r["sess"]) for r in rows})
    print(f"[dry] {len(rows)} rows, {n_sess} sessions of {a.run} update {a.step}; init {t_init:.1f}s", flush=True)
    metrics: dict = {}
    timing = {"init_s": t_init}
    if T.prover is not None:
        t0 = time.time()
        T.prover.start(int(a.step))
        stp = os.path.join(T.prover.root, f"step{int(a.step):05d}", "ctl", "START.json")
        sj = json.load(open(stp))
        sj["since"] = 0.0                               # the stored logs count as finished at the start
        json.dump(sj, open(stp + ".tmp", "w"))
        os.replace(stp + ".tmp", stp)
        if a.gen_s > 0:
            time.sleep(a.gen_s)                         # generation phase: the nice-10 server alone
        timing["prover_gen_phase_s"] = time.time() - t0
    t0 = time.time()
    T._g_prepare(rows, metrics)
    timing["prepare_s"] = time.time() - t0
    t0 = time.time()
    adv = T._g_advantages(rows, metrics)
    timing["advantages_s"] = time.time() - t0
    t0 = time.time()
    T._g_refresh(metrics)
    p = T._vf_refresh_p
    rc = p.wait() if p is not None else None
    timing["refresh_s"] = time.time() - t0
    timing["refresh_rc"] = rc
    # alignment: every trainer session against the extractor's records
    vals = (T._g or {}).get("vals") or {}
    by = defaultdict(list)
    for r in rows:
        by[(r["uid"], r["sess"])].append(r)
    al = Counter()
    for k, rs in by.items():
        last = [r for r in rs if r.get("session")]
        b = os.path.basename(last[0]["session"]["log"]) if last and last[0]["session"].get("log") else None
        dv = vals.get(b) if b else None
        js = sorted(int(r["j"]) for r in rs)
        if dv is None:
            al["no_extractor_record"] += 1
        elif sorted(dv["V"]) != js:
            al["decision_index_mismatch"] += 1
        else:
            al["aligned"] += 1
    tr = [abs(float(x)) for x in adv if abs(float(x)) > 1e-12]
    res = {"run": a.run, "step": int(a.step), "rows": len(rows), "sessions": n_sess, "timing": timing,
           "alignment": dict(al), "rows_trained": len(tr), "adv_abs_mean": float(np.mean(tr)) if tr else 0.0,
           "metrics": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in sorted(metrics.items())}}
    json.dump(res, open(os.path.join(a.out, "credit.json"), "w"), indent=1)
    print(json.dumps(res, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("draw", "credit"))
    ap.add_argument("--config", required=True)
    ap.add_argument("--state", default="")
    ap.add_argument("--pool", default="/project/community/wxu2/dopt_b1_9b/pool_r3h_9b/pool.jsonl")
    ap.add_argument("--run", default="")
    ap.add_argument("--step", default="0")
    ap.add_argument("--gen-s", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    draw(a) if a.part == "draw" else credit(a)


if __name__ == "__main__":
    main()
