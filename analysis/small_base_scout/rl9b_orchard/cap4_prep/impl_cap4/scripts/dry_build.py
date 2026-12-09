"""cap4: the start list of one update as the stage would draw it, without a model (coordinator 12-09 report item 2).

  python scripts/dry_build.py --config configs/b1_9b_cap4nr.yaml --state <run>/ckpt_gpg/global_step_N/data.pt --out <file.md>

Builds dopt_rl/pool.py DoptPrefixDataset from the branch config's data section over pool_r3h_9b, restores the sampler /
learner-pool state from the start checkpoint's data.pt (the dataset part veRL's StatefulDataLoader saved), and draws one
update's train_batch_size starts from the restored dataloader position. Nothing is written back; the state is read only.
Reports per draw key: starts, fixed / learner, the realised cell (a same-cell or cross-cell fallback shows here), and the
call-bin strata of the fixed starts.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import torch
from omegaconf import OmegaConf

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from dopt_rl.pool import DoptPrefixDataset, _key_cell  # noqa: E402


def _find(d, want):
    """First dict inside d (depth first) holding all keys of `want`."""
    if isinstance(d, dict):
        if all(k in d for k in want):
            return d
        for v in d.values():
            r = _find(v, want)
            if r is not None:
                return r
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--pool", default="/project/community/wxu2/dopt_b1_9b/pool_r3h_9b/pool.jsonl")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = OmegaConf.load(a.config)
    data = cfg.data
    ds = DoptPrefixDataset(a.pool, config=data)
    raw = torch.load(a.state, weights_only=False)
    st = _find(raw, ("learner", "target_strata", "update"))
    assert st is not None, f"no dataset state in {a.state}"
    ds.load_state_dict(st)
    yielded = _find(raw, ("_num_yielded",))
    n_batches = int(yielded["_num_yielded"]) if yielded else 0
    tb = int(data.train_batch_size)
    sched = ds.sched
    # the sampler continues at sample n_batches x (old batch size); the schedule index is item % len(sched), and every
    # run of len(sched) consecutive items covers each key exactly its count, so the start offset only rotates the order
    start = 0
    rows = []
    for k in range(tb):
        item = start + k
        key = sched[item % len(sched)]
        out = ds[item]
        e = out["extra_info"]
        src = "L" if e.get("source") == "learner" else "F"
        rows.append({"key": key, "cell": f"{e['family_id']}|{e['phase']}", "src": src, "stratum": e["stratum"],
                     "problem": e["problem_id"], "remaining": e.get("remaining")})
    by_key = defaultdict(Counter)
    strata = defaultdict(Counter)
    probs = defaultdict(set)
    for r in rows:
        by_key[r["key"]][r["src"]] += 1
        by_key[r["key"]]["cell=" + r["cell"]] += 1
        if r["src"] == "F":
            strata[r["key"]][r["stratum"].rsplit("|", 1)[-1]] += 1
        probs[r["key"]].add(r["problem"])
    counts = {str(k): int(v) for k, v in dict(data.dopt_cell_counts).items()}
    fl = {str(k): list(v) for k, v in dict(data.dopt_cell_fix_lrn).items()}
    lines = [f"# cap4 dry build: one update's starts, {os.path.basename(a.config)}", "",
             f"State: {a.state} (sampler update {st['update']}, {len(st.get('learner', []))} learner entries, "
             f"dataloader batches yielded {n_batches}). Pool {a.pool}. {tb} starts drawn; nothing written back.", "",
             "| draw key | planned [fixed, learner] | drawn | fixed | learner | realised cell(s) | fixed call bins | problems |",
             "|---|---|---|---|---|---|---|---|"]
    for key in sorted(counts):
        c = by_key[key]
        cells = ", ".join(f"{k[5:]} {v}" for k, v in sorted(c.items()) if k.startswith("cell="))
        bins = " ".join(f"{b}:{n}" for b, n in sorted(strata[key].items()))
        lines.append(f"| {key} | {counts[key]} {fl.get(key)} | {c['F'] + c['L']} | {c['F']} | {c['L']} | {cells} | "
                     f"{bins or '-'} | {len(probs[key])} |")
    tot = Counter(r["src"] for r in rows)
    lines += ["", f"Total {len(rows)}: fixed {tot['F']}, learner {tot['L']}; cross-cell fallbacks {ds.cross_cell}; "
              f"draw-key fallbacks {json.dumps({k: v for k, v in ds.draw_key.items() if '->' in k})}.", ""]
    with open(a.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.splitext(a.out)[0] + ".jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
