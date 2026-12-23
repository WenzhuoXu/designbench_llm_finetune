"""sgo1 (path stage 13, 12-22; STAGE13_GEMINI_v2.md 3.6 with the coordinator gate, amendment 4): the draw of one update.

data.custom_cls for veRL (constructor of verl/trainer/ppo/utils.py create_rl_dataset). Scope: method and data only.
Per update (train_batch_size 80 = len(SCHED); veRL's SequentialSampler hands item indices in order, so item % 80 is the
slot of the update):
  T4|improve 10 fixed + 10 retirable, T4|repair 6 + 6, T1pub|repair 6 + 6, T1pub|improve 2 + 2   (48 target starts)
  T2pub anchor 16 (data.dopt_anchor_pool, the least recently drawn airfoils, one stored start uniformly)
  T3 anchor 16 = 12 improve + 4 repair (data.dopt_t3_anchor_pool = pool_pkb1, T3 entries; least recently drawn frames)
Target starts come from pool_sgo/pool.jsonl (sgo1_prep/build_sgo_pools.py): each entry is in one half, fixed or
retirable. A draw is uniform over the problems of the cell and half that hold a live state and were not yet drawn in this
update (all problems of the cell and half once each was drawn), then uniform over that problem's live states (amendment
4). Fixed states never retire; the trainer retires a retirable state when all four siblings reached R_i >= R_T (retire()).
A half with no live state hands its slot to the other half of the cell.
Stamped on every draw: window H (T1pub|repair 6, else 4, capped by the calls left), value_fn "sgo1", the reward function of
the cell (harness step bookkeeping only; sgo1 values a window with sgo_value), and info["sgo"] = {cell, half, R_T, D_T, sv}.
Anchors carry {"anchor": True} (agent_loop.py: one reply, session 0 only).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from collections import defaultdict
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset

CELLS = ("T4|improve", "T4|repair", "T1pub|repair", "T1pub|improve")
H_CELL = {"T4|improve": 4, "T4|repair": 4, "T1pub|improve": 4, "T1pub|repair": 6}
REWARD_CELL = {"T4|improve": "log_ratio", "T4|repair": "rs1k", "T1pub|repair": "fcr1x", "T1pub|improve": "log_ratio"}
COUNTS = {"T4|improve": (10, 10), "T4|repair": (6, 6), "T1pub|repair": (6, 6), "T1pub|improve": (2, 2)}
A_T2, A_T3I, A_T3R = 16, 12, 4


def _sched() -> List[str]:
    s = []
    for c in CELLS:
        f, r = COUNTS[c]
        s += [f"{c}#fixed"] * f + [f"{c}#retirable"] * r
    s += ["anchor#T2pub"] * A_T2 + ["anchor#T3|improve"] * A_T3I + ["anchor#T3|repair"] * A_T3R
    return s


SCHED = _sched()


def _cfg_get(cfg, key, default):
    try:
        v = cfg.get(key, default) if hasattr(cfg, "get") else default
    except Exception:                                       # noqa: BLE001
        v = default
    return default if v is None else v


def _read(path: str) -> List[dict]:
    root = os.path.dirname(os.path.abspath(path))
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                e = json.loads(line)
                if not os.path.isabs(e["log"]):
                    e["log"] = os.path.join(root, e["log"])
                out.append(e)
    return out


class SgoPoolDataset(Dataset):
    def __init__(self, data_files, tokenizer=None, processor=None, config=None, max_samples: int = -1):
        files = [data_files] if isinstance(data_files, str) else [str(f) for f in data_files]
        cfg = config if config is not None else {}
        self.entries: List[dict] = []
        for fp in files:
            self.entries += _read(fp)
        self.n_items = int(_cfg_get(cfg, "dopt_virtual_len", 10 ** 7))
        self.rng = random.Random(int(_cfg_get(cfg, "seed", 0)))
        tb = int(_cfg_get(cfg, "train_batch_size", 0))
        assert tb in (0, len(SCHED)), f"train_batch_size {tb} != the sgo1 draw {len(SCHED)}"
        self.by_id = {e["prefix_id"]: i for i, e in enumerate(self.entries)}
        self.by: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))   # "cell#half" -> pid -> idx
        for i, e in enumerate(self.entries):
            assert e["cell"] in CELLS and e["half"] in ("fixed", "retirable"), (e["cell"], e.get("half"))
            self.by[f"{e['cell']}#{e['half']}"][e["problem_id"]].append(i)
        miss = [c for c in CELLS if not (self.by[f"{c}#fixed"] or self.by[f"{c}#retirable"])]
        assert not miss, f"pool holds no state of {miss}"
        self.anc: Dict[str, Dict[str, List[dict]]] = {"T2pub": defaultdict(list), "T3|improve": defaultdict(list),
                                                      "T3|repair": defaultdict(list)}
        ap = str(_cfg_get(cfg, "dopt_anchor_pool", "") or "")
        tp = str(_cfg_get(cfg, "dopt_t3_anchor_pool", "") or "")
        assert ap and os.path.exists(ap) and tp and os.path.exists(tp), (ap, tp)
        for e in _read(ap):
            if (e.get("family_id") or "T2pub") == "T2pub":
                self.anc["T2pub"][e["problem_id"]].append(e)
        for e in _read(tp):
            if e.get("family_id") == "T3" and e.get("source") != "learner" and e.get("phase") in ("improve", "repair"):
                self.anc[f"T3|{e['phase']}"][e["problem_id"]].append(e)
        for k, d in self.anc.items():
            assert d, f"no anchor start of {k}"
        self.update = 0
        self.retired: set = set()
        self.used: Dict[str, set] = defaultdict(set)          # "cell#half" -> problems drawn in this update
        self.anc_last: Dict[str, int] = {}                    # "<key>|<problem>" -> update of its last draw
        self.draws: Dict[str, int] = defaultdict(int)
        self.prev_draws: Dict[str, int] = {}

    def __len__(self):
        return self.n_items

    # ── draws ─────────────────────────────────────────────────────────────────────────────────────────────────────
    def _live(self, key: str) -> Dict[str, List[int]]:
        return {p: [i for i in ix if self.entries[i]["prefix_id"] not in self.retired] for p, ix in self.by[key].items()}

    def _draw_target(self, cell: str, half: str) -> dict:
        for h in (half, "retirable" if half == "fixed" else "fixed"):
            key = f"{cell}#{h}"
            live = {p: ix for p, ix in self._live(key).items() if ix}
            if not live:
                continue
            fresh = sorted(p for p in live if p not in self.used[key])
            if not fresh:
                self.used[key] = set()
                fresh = sorted(live)
            p = self.rng.choice(fresh)
            self.used[key].add(p)
            e = self.entries[self.rng.choice(live[p])]
            self.draws[f"{cell}#{h}"] += 1
            return self._item(e, cell, h)
        raise RuntimeError(f"sgo1: no live state left in {cell}")

    def _draw_anchor(self, key: str) -> dict:
        d = self.anc[key]
        pids = sorted(d, key=lambda p: (self.anc_last.get(f"{key}|{p}", -1), self.rng.random()))
        p = pids[0]
        self.anc_last[f"{key}|{p}"] = self.update
        e = dict(self.rng.choice(d[p]))
        self.draws[f"anchor#{key}"] += 1
        info = dict(e)
        info.update({"anchor": True, "window": 1, "reward_fn": "log_ratio", "anchor_key": key})
        info.pop("tree", None)
        info.pop("value_fn", None)
        return self._wrap(e, info)

    def _item(self, e: dict, cell: str, half: str) -> dict:
        info = dict(e)
        info.update({"window": max(1, min(H_CELL[cell], int(e["remaining"]))), "reward_fn": REWARD_CELL[cell],
                     "value_fn": "sgo1",
                     "sgo": {"cell": cell, "half": half, "R_T": float(e["R_T"]), "D_T": float(e["D_T"]),
                             "sv": e.get("sv"), "tree_src": e.get("tree_src")}})
        return self._wrap(e, info)

    def _wrap(self, e: dict, info: dict) -> dict:
        return {   # the fields of RLHFDataset.__getitem__ (verl/utils/dataset/rl_dataset.py:386-412)
            "raw_prompt": [{"role": "user", "content": f"dopt prefix {e['prefix_id']}"}],   # placeholder
            "dummy_tensor": torch.tensor([0], dtype=torch.uint8),
            "index": int(self.by_id.get(e["prefix_id"], 0)),
            "data_source": e["family"],
            "agent_name": "dopt_b1",
            "extra_info": info,
            "tools_kwargs": {},
            "interaction_kwargs": {},
        }

    def __getitem__(self, item):
        slot = SCHED[int(item) % len(SCHED)]
        a, b = slot.split("#", 1)
        if a == "anchor":
            return self._draw_anchor(b)
        return self._draw_target(a, b)

    # ── feedback from the trainer ─────────────────────────────────────────────────────────────────────────────────
    def end_update(self, retire: List[str]) -> Dict[str, float]:
        """Called once per update after the rollout: retire the given retirable states, start the next draw."""
        n = 0
        for pid in retire:
            i = self.by_id.get(pid)
            if i is not None and self.entries[i]["half"] == "retirable" and pid not in self.retired:
                self.retired.add(pid)
                n += 1
        self.update += 1
        self.used = defaultdict(set)
        self.prev_draws, self.draws = dict(self.draws), defaultdict(int)
        return {"sgo_pool/retired_now": float(n), "sgo_pool/retired": float(len(self.retired))}

    def stats(self) -> dict:
        out = {"sgo_pool/entries": float(len(self.entries)), "sgo_pool/retired": float(len(self.retired))}
        for c in CELLS:
            for h in ("fixed", "retirable"):
                live = self._live(f"{c}#{h}")
                out[f"sgo_pool/live/{c}#{h}"] = float(sum(len(v) for v in live.values()))
        out.update({f"sgo_pool/draws/{k}": float(v) for k, v in sorted(self.prev_draws.items())})
        return out

    # ── torchdata Stateful: saved in data.pt with the dataloader ────────────────────────────────────────────────
    def state_dict(self) -> dict:
        return {"update": self.update, "retired": sorted(self.retired), "used": {k: sorted(v) for k, v in self.used.items()},
                "anc_last": dict(self.anc_last), "rng": self.rng.getstate(), "draws": dict(self.draws),
                "prev_draws": dict(self.prev_draws),
                "pool_md5": hashlib.md5("".join(sorted(self.by_id)).encode()).hexdigest()}

    def load_state_dict(self, state: dict) -> None:
        self.update = int(state["update"])
        self.retired = set(state.get("retired", []))
        self.used = defaultdict(set, {k: set(v) for k, v in dict(state.get("used", {})).items()})
        self.anc_last = dict(state.get("anc_last", {}))
        rs = state["rng"]                                   # (version, internal state, gauss); a JSON copy holds lists
        self.rng.setstate((int(rs[0]), tuple(int(x) for x in rs[1]), rs[2]))
        self.draws = defaultdict(int, dict(state.get("draws", {})))
        self.prev_draws = dict(state.get("prev_draws", {}))
