"""gpk1i (12-23, STAGE14_T4I_GEMINI.md with its gate): the T4|improve bridge states are the entries of the 9B-written chains
(pool_gpk1i, gpk1_prep/chain/chain_pool.py; "chain": the stored trajectories, one drawn per visit, info["gpk"]["chain"]); the T4 bridge
slots are data.dopt_t4_split "improve,repair" (gate amendment 4, set at every job start by gpk1_s11/t4_split.py; the sum stays 20).
gpk1f (12-23): the slot order of an update interleaves the cells over the agent-loop workers (_sched); the draws, the
cells' counts and each cell's slot order are unchanged.
gpk1 (path stage 14, 12-23; STAGE14_GEMINI.md 3.2 C and 3.5 with the coordinator gate, amendments 1, 5): the draw of
one update. data.custom_cls for veRL (verl/trainer/ppo/utils.py create_rl_dataset). Scope: method and data only.

Per update (train_batch_size 96 = len(SCHED); veRL's SequentialSampler hands item indices in order, item % 96 = the slot):
  T4|improve 12 fixed + 12 bridge, T4|repair 8 + 8, T1pub|repair 8 + 8, T1pub|improve 4 + 4   (64 target starts)
  T2pub anchor 16 (data.dopt_anchor_pool, the least recently drawn airfoils), T3 anchor 16 = 12 improve + 4 repair
  (data.dopt_t3_anchor_pool = pool_pkb1, T3 entries), one reply each.
Fixed starts (never retired, 8 unguided sessions, the progress rule's only input): two sources per cell, alternating
slot by slot (first slot of an update from the source the previous update used second): pool_pkb1 (data.dopt_fixed_pkb1,
the cell's family | phase entries) and the 20 % of the cell's admitted 27B-tree states held aside from the bridges
(data.dopt_fixed_27b = gpk1_build/bridge/fixed_27b.jsonl). A source with no state of the cell hands its slot to the other.
Bridge starts (data.dopt_bridge_pool = gpk1_build/bridge/bridges.jsonl): uniform over the cell's problems holding an
unretired state not yet drawn in this update, then uniform over that problem's unretired states; 8 sessions, 6 unguided
and 2 guided (agent_loop._gpk_slot reads info["gpk"]["guided"]). A cell with no unretired bridge state gives the slot to
its fixed half (amendment 5). The trainer retires a bridge state (retire()) after n_match >= 2.
Stamped on every target draw: window H (T1pub|repair 6, else 4, capped by the calls left), value_fn "sgo1" (the window
value of impl_sgo1b, dopt_rl/sgo_value.py), the cell's reward function (harness step bookkeeping only) and
info["sgo"] = {cell, half (fixed | bridge), R_T (None for pool_pkb1 states), D_T, sv (None: sgo_value computes it from
the start tree), source}.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from collections import defaultdict
from typing import Dict, List

import torch
from torch.utils.data import Dataset

CELLS = ("T4|improve", "T4|repair", "T1pub|repair", "T1pub|improve")
H_CELL = {"T4|improve": 4, "T4|repair": 4, "T1pub|improve": 4, "T1pub|repair": 6}
REWARD_CELL = {"T4|improve": "log_ratio", "T4|repair": "rs1k", "T1pub|repair": "fcr1x", "T1pub|improve": "log_ratio"}
COUNTS = {"T4|improve": (12, 12), "T4|repair": (8, 8), "T1pub|repair": (8, 8), "T1pub|improve": (4, 4)}
A_T2, A_T3I, A_T3R = 16, 12, 4
FIXED_SOURCES = ("pkb1", "27b")


def _counts(split: str = "") -> Dict[str, tuple]:
    """COUNTS with the T4 bridge slots of `split` ("improve,repair")."""
    out = dict(COUNTS)
    if split:
        a, b = (int(x) for x in str(split).split(","))
        assert a >= 0 and b >= 0 and a + b == COUNTS["T4|improve"][1] + COUNTS["T4|repair"][1], split
        out["T4|improve"], out["T4|repair"] = (COUNTS["T4|improve"][0], a), (COUNTS["T4|repair"][0], b)
    return out


def _sched_cells(split: str = "") -> List[str]:
    s = []
    counts = _counts(split)
    for c in CELLS:
        f, b = counts[c]
        s += [f"{c}#fixed"] * f + [f"{c}#bridge"] * b
    s += ["anchor#T2pub"] * A_T2 + ["anchor#T3|improve"] * A_T3I + ["anchor#T3|repair"] * A_T3R
    return s


N_BLOCKS = 16   # gpk1f: agent.num_workers; veRL hands worker k the k-th contiguous 96/16 = 6 items (agent_loop_tq.py chunk)


def _sched(split: str = "") -> List[str]:
    """gpk1f (coordinator 12-23, update-2 tail): the same 96 slots, each cell's slots in the same order as _sched_cells, laid
    out so that each of the N_BLOCKS contiguous blocks (one agent-loop worker with its 3 harness processes) holds one
    T1pub|repair start, every second block one T1pub|improve start, then 2 or 3 T4 starts and 2 anchors; the longest starts
    (T1pub, H 6 then 4) first in each block. Update 2 in cell order put the 24 T1pub starts (192 sessions, about 22 s per
    simulator call) on 5 of the 16 workers, about 15 of the 48 harness processes."""
    base = _sched_cells(split)
    t1r = [x for x in base if x.startswith("T1pub|repair#")]
    t1i = [x for x in base if x.startswith("T1pub|improve#")]
    t4 = [x for x in base if x.startswith("T4|")]
    anc = [x for x in base if x.startswith("anchor#")]
    nb = N_BLOCKS
    assert len(t1r) == nb and len(t1i) == nb // 2 and len(anc) == 2 * nb and len(t4) == 5 * nb // 2, \
        (len(t1r), len(t1i), len(t4), len(anc))
    s: List[str] = []
    for k in range(nb):
        blk = [t1r.pop(0)]
        if k % 2 == 0:
            blk.append(t1i.pop(0))
        blk += [t4.pop(0) for _ in range(2 if k % 2 == 0 else 3)]
        blk += [anc.pop(0), anc.pop(0)]
        s += blk
    assert sorted(s) == sorted(base) and len(s) == len(base)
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


def _cell_of(e: dict) -> str:
    return e.get("cell") or f"{e['family_id']}|{e['phase']}"


class GpkPoolDataset(Dataset):
    def __init__(self, data_files, tokenizer=None, processor=None, config=None, max_samples: int = -1):
        cfg = config if config is not None else {}
        self.n_items = int(_cfg_get(cfg, "dopt_virtual_len", 10 ** 7))
        self.rng = random.Random(int(_cfg_get(cfg, "seed", 0)))
        tb = int(_cfg_get(cfg, "train_batch_size", 0))
        assert tb in (0, len(SCHED)), f"train_batch_size {tb} != the gpk1 draw {len(SCHED)}"
        bp = str(_cfg_get(cfg, "dopt_bridge_pool", ""))
        fp = str(_cfg_get(cfg, "dopt_fixed_pkb1", ""))
        f27 = str(_cfg_get(cfg, "dopt_fixed_27b", ""))
        assert all(p and os.path.exists(p) for p in (bp, fp, f27)), (bp, fp, f27)
        self.sched = _sched(str(_cfg_get(cfg, "dopt_t4_split", "") or ""))      # gpk1i
        self.entries: List[dict] = []
        self.by: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))   # "cell#src" -> pid -> idx
        for src, path in (("bridge", bp), ("pkb1", fp), ("27b", f27)):
            for e in _read(path):
                c = _cell_of(e)
                if c not in CELLS or e.get("split", "train") != "train":
                    continue
                if src == "bridge" and not (e.get("guided") or e.get("chain")):
                    continue
                e = dict(e, _src=src, _cell=c)
                if e.get("chain"):                      # gpk1i: chain files relative to the pool
                    e["chain"] = [dict(g, file=os.path.join(os.path.dirname(os.path.abspath(path)), g["file"])) for g in e["chain"]]
                self.by[f"{c}#{src}"][e["problem_id"]].append(len(self.entries))
                self.entries.append(e)
        self.by_id = {}
        for i, e in enumerate(self.entries):
            self.by_id.setdefault(f"{e['_src']}:{e['prefix_id']}", i)
        miss = [c for c in CELLS if not (self.by[f"{c}#pkb1"] or self.by[f"{c}#27b"])]
        assert not miss, f"no fixed state of {miss}"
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
        self.retired: set = set()                             # prefix ids of retired bridge states
        self.used: Dict[str, set] = defaultdict(set)          # "cell#src" -> problems drawn in this update
        self.anc_last: Dict[str, int] = {}
        self.fixed_turn: Dict[str, int] = defaultdict(int)    # cell -> fixed slots handed out (source alternation)
        self.draws: Dict[str, int] = defaultdict(int)
        self.prev_draws: Dict[str, int] = {}

    def __len__(self):
        return self.n_items

    # ── draws ─────────────────────────────────────────────────────────────────────────────────────────────────────
    def _live(self, key: str) -> Dict[str, List[int]]:
        if key.endswith("#bridge"):
            return {p: [i for i in ix if self.entries[i]["prefix_id"] not in self.retired] for p, ix in self.by[key].items()}
        return dict(self.by[key])

    def _pick(self, key: str):
        live = {p: ix for p, ix in self._live(key).items() if ix}
        if not live:
            return None
        fresh = sorted(p for p in live if p not in self.used[key])
        if not fresh:
            self.used[key] = set()
            fresh = sorted(live)
        p = self.rng.choice(fresh)
        self.used[key].add(p)
        return self.entries[self.rng.choice(live[p])]

    def _draw_target(self, cell: str, half: str) -> dict:
        if half == "bridge":
            e = self._pick(f"{cell}#bridge")
            if e is not None:
                self.draws[f"{cell}#bridge"] += 1
                return self._item(e, cell, "bridge")
            self.draws[f"{cell}#bridge_to_fixed"] += 1        # amendment 5
        t = self.fixed_turn[cell]
        self.fixed_turn[cell] += 1
        order = FIXED_SOURCES if t % 2 == 0 else FIXED_SOURCES[::-1]
        for src in order:
            e = self._pick(f"{cell}#{src}")
            if e is not None:
                self.draws[f"{cell}#fixed_{src}"] += 1
                return self._item(e, cell, "fixed")
        raise RuntimeError(f"gpk1: no fixed state left in {cell}")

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
        info = {k: v for k, v in e.items() if not k.startswith("_") and k not in ("guided", "chain")}
        rt = e.get("R_T")
        info.update({"window": max(1, min(H_CELL[cell], int(e["remaining"]))), "reward_fn": REWARD_CELL[cell],
                     "value_fn": "sgo1", "cell": cell,
                     "sgo": {"cell": cell, "half": half, "R_T": None if rt is None else float(rt),
                             "D_T": None if e.get("D_T") is None else float(e["D_T"]), "sv": e.get("sv"),
                             "tree_src": e.get("tree_src"), "source": e["_src"]}})
        if half == "bridge" and e.get("chain"):      # gpk1i: one stored trajectory per visit, no live guided session
            g = self.rng.choice(e["chain"])
            info["gpk"] = {"chain": {k: g[k] for k in ("gid", "file", "L", "G", "R")}}
        elif half == "bridge":
            # guided replies v3 (STAGE14 change of 12-23 08:10, item 5): all passing replies are stored; each draw takes 2 at
            # random without replacement (1 when only one is stored)
            pick = self.rng.sample(e["guided"], min(2, len(e["guided"])))
            info["gpk"] = {"guided": [{"z": g["z"], "answer": g["answer"], "gid": g["gid"]} for g in pick]}   # final form: gid keys the stored log pi_ref
        return self._wrap(e, info)

    def _wrap(self, e: dict, info: dict) -> dict:
        return {   # the fields of RLHFDataset.__getitem__ (verl/utils/dataset/rl_dataset.py:386-412)
            "raw_prompt": [{"role": "user", "content": f"dopt prefix {e['prefix_id']}"}],   # placeholder
            "dummy_tensor": torch.tensor([0], dtype=torch.uint8),
            "index": int(self.by_id.get(f"{e.get('_src')}:{e['prefix_id']}", 0)),
            "data_source": e["family"],
            "agent_name": "dopt_b1",
            "extra_info": info,
            "tools_kwargs": {},
            "interaction_kwargs": {},
        }

    def __getitem__(self, item):
        slot = self.sched[int(item) % len(self.sched)]
        a, b = slot.split("#", 1)
        if a == "anchor":
            return self._draw_anchor(b)
        return self._draw_target(a, b)

    # ── feedback from the trainer ─────────────────────────────────────────────────────────────────────────────────
    def end_update(self, retire: List[str]) -> Dict[str, float]:
        """Called once per update after the rollout: retire the given bridge states, start the next draw."""
        n = 0
        bridge_ids = {e["prefix_id"] for e in self.entries if e["_src"] == "bridge"}
        for pid in retire:
            if pid in bridge_ids and pid not in self.retired:
                self.retired.add(pid)
                n += 1
        self.update += 1
        self.used = defaultdict(set)
        self.prev_draws, self.draws = dict(self.draws), defaultdict(int)
        return {"gpk_pool/retired_now": float(n), "gpk_pool/retired": float(len(self.retired))}

    def stats(self) -> dict:
        out = {"gpk_pool/entries": float(len(self.entries)), "gpk_pool/retired": float(len(self.retired))}
        for c in CELLS:
            for s in ("bridge", "pkb1", "27b"):
                live = self._live(f"{c}#{s}")
                out[f"gpk_pool/live/{c}#{s}"] = float(sum(len(v) for v in live.values()))
        out.update({f"gpk_pool/draws/{k}": float(v) for k, v in sorted(self.prev_draws.items())})
        return out

    # ── torchdata Stateful: saved in data.pt with the dataloader ────────────────────────────────────────────────
    def state_dict(self) -> dict:
        return {"update": self.update, "retired": sorted(self.retired), "used": {k: sorted(v) for k, v in self.used.items()},
                "anc_last": dict(self.anc_last), "rng": self.rng.getstate(), "draws": dict(self.draws),
                "prev_draws": dict(self.prev_draws), "fixed_turn": dict(self.fixed_turn),
                "pool_md5": hashlib.md5("".join(sorted(self.by_id)).encode()).hexdigest()}

    def load_state_dict(self, state: dict) -> None:
        self.update = int(state["update"])
        self.retired = set(state.get("retired", []))
        self.used = defaultdict(set, {k: set(v) for k, v in dict(state.get("used", {})).items()})
        self.anc_last = dict(state.get("anc_last", {}))
        rs = state["rng"]
        self.rng.setstate((int(rs[0]), tuple(int(x) for x in rs[1]), rs[2]))
        self.draws = defaultdict(int, dict(state.get("draws", {})))
        self.prev_draws = dict(state.get("prev_draws", {}))
        self.fixed_turn = defaultdict(int, dict(state.get("fixed_turn", {})))
