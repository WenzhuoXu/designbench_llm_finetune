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


def _refresh(ln, z, nr, dev, steps):
    """One instance: `steps` training steps, half the update's rows of the instance's phase (n-step TD / complete), half
    replay of complete non-rl rows of the stored data. Returns (new rows, replay rows, loss tail) or None without new rows."""
    phase = ln.meta.get("phase")                     # v4: one instance per phase
    if phase is not None:
        sp = float(ln.meta["S_fit"][phase])
        S = {0: sp, 1: sp}
    else:
        S = {0: float(ln.meta["S_fit"]["repair"]), 1: float(ln.meta["S_fit"]["improve"])}
    data = Data(z, S, dev, family=ln.meta.get("family", ""), rel_scale=bool(ln.hp.get("rel_scale", False)))
    idx = np.arange(len(z["r_G"]))
    keep = np.ones(len(idx), bool) if phase is None else (z["r_phase"] == (1 if phase == "improve" else 0))
    new_rows = torch.as_tensor(idx[(idx >= nr) & keep], device=dev)
    rep = (idx < nr) & keep & z["r_complete"] & (z["r_src"] != SOURCES.index("rl"))
    rep_rows = torch.as_tensor(idx[rep], device=dev)
    if len(new_rows) == 0:
        return None
    h = ln.train(data, new_rows, steps, ln.hp["lr2"], log_every=0, tag="refresh", rows2=rep_rows)
    return len(new_rows), len(rep_rows), float(np.mean(h[-50:]))


def _save(ln, out):
    tmp = out + ".tmp"
    ln.save(tmp, {k: v for k, v in ln.meta.items() if k not in ("hp", "steps")})
    os.replace(tmp, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="", help="one instance (V_T2_improve.pt)")
    ap.add_argument("--out", default="")
    ap.add_argument("--family", default="", help="cap4v: both instances V_<F>_repair / V_<F>_improve of --model-dir")
    ap.add_argument("--model-dir", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--new", required=True)
    ap.add_argument("--replay", required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--device", default="cuda", help="cap4v: cpu on the trainer node (runs beside the actor update)")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device(a.device)
    if a.threads:
        torch.set_num_threads(a.threads)
    t0 = time.time()
    pairs = ([(a.model, a.out)] if a.model else
             [(os.path.join(a.model_dir, f"V_{a.family}_{ph}.pt"), os.path.join(a.out_dir, f"V_{a.family}_{ph}.pt"))
              for ph in ("repair", "improve")])
    if not os.path.exists(a.new):                    # cap4v: no session of this family in the update
        for src, out in pairs:
            _save(Learner.load(src, dev), out)
        print(f"[vm refresh] {a.family or a.model}: no new file {a.new}; models unchanged", flush=True)
        return
    zr = dict(np.load(a.replay, allow_pickle=False))
    zn = dict(np.load(a.new, allow_pickle=False))
    nr = len(zr["r_G"])
    z = concat(zr, zn)
    for src, out in pairs:
        ln = Learner.load(src, dev)
        res = _refresh(ln, z, nr, dev, a.steps)
        _save(ln, out)
        if res is None:
            print(f"[vm refresh] {os.path.basename(out)}: no rows of its phase in the update; model unchanged", flush=True)
        else:
            print(f"[vm refresh] {os.path.basename(out)}: {res[0]} new rows, {res[1]} replay rows, {a.steps} steps, "
                  f"loss {res[2]:.5f}, {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
