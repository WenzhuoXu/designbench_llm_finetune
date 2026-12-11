"""Stage 64 cap4v (coordinator 12-09 build order; roundtable 20261209-152850-77db P3 (B) with the order's edits 1-3): the
value side of the per-update credit, in the trainer process (verl python, CPU; training-only, the actor never sees it).

Per update N (dopt_rl/trainer.py adv_version g):
  1. extract   bundle-python subprocess  python -m dopt_vm.extract --rl-dir <run>/rollouts_gpg/stepN --archive <A> --out
               <vf>/stepN: every decision state of the update's sessions, featurized against the per-problem archive as it
               stood before the update (A = the newest earlier vf/stepM, else the seed archive); the update's designs join
               the archive written to <vf>/stepN/arch_T*.pkl (the next update's A).
  2. score     ValueSet.score: V_F v4 (the eight instances V_<F>_<phase>.pt; S_fit and alpha in their meta) of the state
               before each decision and of the session's end state, in S_fit units of the instance; V = 0 at a terminal
               state of the episode (budget used, decision cap, stop) or of the repair level (first feasible design), i.e.
               where the extractor's last row of the session is complete.
  3. refresh   background subprocess after the advantages are formed (runs beside the actor update): python -m
               dopt_vm.refresh --family F --model-dir <models used at N> --out-dir <vf>/models/stepN --new <vf>/stepN/F.npz
               --replay <ext_v4>/F.npz --device cpu (200 steps, half the update's rows, half replay); update N + 1 scores
               with the newest complete models/stepM, M <= N.
Row identity: extractor rows carry the session log's basename (r_log = "<uid>__s<sess>.jsonl") and j = t - at, the trainer's
decision index (agent_loop.py: one decision record per reply).
"""

from __future__ import annotations

import glob
import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from dopt_vm.model import Data, Learner

FAMS = ("T1", "T2", "T3", "T4")
PHASES = ("repair", "improve")


def newest_complete(root: str, prefix: str, before: int, need: str) -> Optional[str]:
    """Newest <root>/<prefix>NNNNN directory with NNNNN < before that holds the file `need`."""
    best, best_s = None, -1
    for d in glob.glob(os.path.join(root, prefix + "[0-9]" * 5)):
        try:
            s = int(os.path.basename(d)[len(prefix):])
        except ValueError:
            continue
        if s < before and s > best_s and os.path.exists(os.path.join(d, need)):
            best, best_s = d, s
    return best


class ValueSet:
    def __init__(self, model_dir: str, device: str = "cpu"):
        self.dir = model_dir
        self.dev = torch.device(device)
        self.ln: Dict[Tuple[str, str], Learner] = {}
        self.S_fit: Dict[str, float] = {}
        self.alpha: Dict[str, float] = {}
        for fam in FAMS:
            for ph in PHASES:
                ln = Learner.load(os.path.join(model_dir, f"V_{fam}_{ph}.pt"), self.dev)
                assert ln.meta.get("phase") == ph and ln.meta.get("family", fam) == fam, (model_dir, fam, ph, ln.meta.get("phase"))
                self.ln[(fam, ph)] = ln
                self.S_fit[f"{fam}|{ph}"] = float(ln.meta["S_fit"][ph])
                self.alpha[f"{fam}|{ph}"] = float(ln.meta["alpha"][ph])

    def score(self, npz_dir: str) -> Tuple[Dict[str, dict], dict]:
        """Per session log basename: {"V": {j: V(s_j)}, "phase": {j: phase of s_j}, "V_end": V(s_T) (0 when complete),
        "complete": bool, "family"}. V in S_fit units of the instance of the state's phase."""
        out: Dict[str, dict] = {}
        info = {"rows": 0, "logs": 0}
        for fam in FAMS:
            p = os.path.join(npz_dir, f"{fam}.npz")
            if not os.path.exists(p):
                continue
            z = dict(np.load(p, allow_pickle=False))
            n = len(z["r_G"])
            if n == 0:
                continue
            logs, js = z["r_log"], z["r_j"].astype(np.int64)
            ph_row = z["r_phase"].astype(np.int64)
            st, boot, comp = z["r_state"], z["r_boot"], z["r_complete"].astype(bool)
            v_row = np.full(n, np.nan)
            v_boot = np.full(n, np.nan)
            for pi, ph in enumerate(PHASES):
                sel = np.nonzero(ph_row == pi)[0]
                if len(sel) == 0:
                    continue
                ln = self.ln[(fam, ph)]
                S = float(ln.meta["S_fit"][ph])
                data = Data(z, {0: S, 1: S}, self.dev, family=fam, rel_scale=bool(ln.hp.get("rel_scale", False)))
                phs = torch.full((len(sel),), pi, dtype=torch.long)
                v_row[sel] = ln.predict_states(data, torch.as_tensor(st[sel], dtype=torch.long), phs)
                bs = sel[boot[sel] >= 0]
                if len(bs):
                    v_boot[bs] = ln.predict_states(data, torch.as_tensor(boot[bs], dtype=torch.long),
                                                   torch.full((len(bs),), pi, dtype=torch.long))
            for i in range(n):
                b = str(logs[i])
                d = out.setdefault(b, {"V": {}, "phase": {}, "V_end": 0.0, "complete": True, "family": fam, "_jmax": -1})
                j = int(js[i])
                d["V"][j] = float(v_row[i])
                d["phase"][j] = PHASES[int(ph_row[i])]
                if j > d["_jmax"]:
                    d["_jmax"] = j
                    d["complete"] = bool(comp[i])
                    d["V_end"] = 0.0 if comp[i] else float(v_boot[i])
            info["rows"] += n
        for d in out.values():
            d.pop("_jmax", None)
        info["logs"] = len(out)
        return out, info
