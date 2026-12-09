"""Per-update refresh of V_F (PLAN_value_model_20261209.md decision 3; P2 "Kept current"). verl python.

After an RL update:
  1. bundle python:  python -m dopt_vm.extract --rl-dir <run>/rollouts_gpg/stepN --out <dir>    (that update's sessions)
  2. torch python:   python -m dopt_vm.refresh --model V_T2.pt --new <dir>/T2.npz --replay <ext>/T2.npz --out V_T2.pt
V_F v4 (P7 refresh.py): step 1 with --archive <archive dir> featurizes the update's rows against the archive as it stood
before the update and writes the archive with the update's designs added (<dir>/arch_T*.pkl, the next update's
--archive); step 2 runs once per instance, V_T2_repair.pt and V_T2_improve.pt separately, each on its own phase's rows.
The refresh takes `--steps` training steps of the same loss as the fit (model.Learner.train, the optimizer state and the
EMA target carried in the checkpoint), each batch half the update's rows (n-step TD to the session end, bootstrapping
from the target copy) and half replay of complete rows of the stored train episodes (Monte Carlo). S_fit, alpha and the
problem index are those of the checkpoint; scoring uses source = rl.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch

from dopt_vm.model import Learner, Data
from dopt_vm.spec import SOURCES

STATE_KEYS = ("vh", "vk", "vf", "ch", "cf", "g", "s_phase", "s_pidx", "s_src")


def _pad(a, w):
    if a.shape[1] >= w:
        return a
    pad = [(0, 0), (0, w - a.shape[1])] + [(0, 0)] * (a.ndim - 2)
    return np.pad(a, pad)


def concat(z1: dict, z2: dict) -> dict:
    """States and rows of two extract.py npz dicts as one (z2's state indices offset by z1's state count)."""
    V = max(z1["vh"].shape[1], z2["vh"].shape[1])
    C = max(z1["ch"].shape[1], z2["ch"].shape[1])
    n1 = len(z1["g"])
    out = {}
    for k in STATE_KEYS:
        a, b = z1[k], z2[k]
        if k in ("vh", "vk", "vf"):
            a, b = _pad(a, V), _pad(b, V)
        elif k in ("ch", "cf"):
            a, b = _pad(a, C), _pad(b, C)
        out[k] = np.concatenate([a, b])
    for k in z1:
        if k.startswith("r_"):
            b = z2[k]
            if k == "r_state":
                b = b + n1
            elif k == "r_boot":
                b = np.where(b >= 0, b + n1, -1)
            out[k] = np.concatenate([z1[k], b])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--replay", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=200)
    a = ap.parse_args()
    dev = torch.device("cuda")
    t0 = time.time()
    ln = Learner.load(a.model, dev)
    phase = ln.meta.get("phase")                     # v4: one instance per phase
    if phase is not None:
        sp = float(ln.meta["S_fit"][phase])
        S = {0: sp, 1: sp}
    else:
        S = {0: float(ln.meta["S_fit"]["repair"]), 1: float(ln.meta["S_fit"]["improve"])}
    zr = dict(np.load(a.replay, allow_pickle=False))
    zn = dict(np.load(a.new, allow_pickle=False))
    nr = len(zr["r_G"])
    z = concat(zr, zn)
    data = Data(z, S, dev, family=ln.meta.get("family", ""), rel_scale=bool(ln.hp.get("rel_scale", False)))
    idx = np.arange(len(z["r_G"]))
    keep = np.ones(len(idx), bool) if phase is None else (z["r_phase"] == (1 if phase == "improve" else 0))
    new_rows = torch.as_tensor(idx[(idx >= nr) & keep], device=dev)
    rep = (idx < nr) & keep & z["r_complete"] & (z["r_src"] != SOURCES.index("rl"))
    rep_rows = torch.as_tensor(idx[rep], device=dev)
    if len(new_rows) == 0:
        print("[vm refresh] no rows in the update; model unchanged", flush=True)
        return
    h = ln.train(data, new_rows, a.steps, ln.hp["lr2"], log_every=0, tag="refresh", rows2=rep_rows)
    tmp = a.out + ".tmp"
    ln.save(tmp, {k: v for k, v in ln.meta.items() if k not in ("hp", "steps")})
    os.replace(tmp, a.out)
    print(f"[vm refresh] {len(new_rows)} new rows, {len(rep_rows)} replay rows, {a.steps} steps, "
          f"loss {np.mean(h[-50:]):.5f}, {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
