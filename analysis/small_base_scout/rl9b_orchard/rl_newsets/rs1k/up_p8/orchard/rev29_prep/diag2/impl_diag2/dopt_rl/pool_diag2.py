"""diag2 (review 12-29, JOB1_SPEC_final.md 4.2, Round 8a): the start draw of the T4 stage, stored states only.

  56 paid starts     45 T4|improve + 11 T4|repair, spread evenly over the update; 8 sibling sessions each
    improve          component count n = 4, 5, 6, 7 in rotation; class bare, sheets, bare, sheets, post in rotation (45 draws = 18 / 18 / 9); the n rotation
                     runs on over updates, so 4 updates hold every (class, n) pair in exact proportion. Within (class, n) the least recently drawn board (ties at
                     random), then uniform over that board's entries of the class. An empty (class, n) takes the other classes of the same n, then any improve
                     entry
    repair           n in rotation, the least recently drawn board of n (ties at random), uniform over its repair states
    window, reward   improve 3 counted calls, pkval.session_value; repair 2 calls, the summed rs1k reward (agent_loop.py's installed path without a value_fn)
  64 anchor starts   one reply each: 22 T2pub (least recently drawn airfoil), 21 T3 (16 improve, 5 repair), 21 T1pub uniform over the T1pub entries whose source
                     is base or initial (repair and improve)
  data.dopt_t4_pools         colon-separated pool files of the T4 entries; an entry's `split` is train or absent, its `source` is not learner
  data.dopt_t4_witness       false: entries with from_private_witness are left out
State (state_dict): counters, last draws, rng; carried by veRL's data.pt and by the rollout cache (trainer_diag2.py).
"""
from __future__ import annotations

import hashlib
import os
import random
import re
from collections import defaultdict
from typing import Dict, List

from torch.utils.data import Dataset

from dopt_rl.pool_mpr1 import MprPoolDataset, _cfg_get, _read

IMP, REP = "T4|improve", "T4|repair"
N_IMP, N_REP = 45, 11
N_PAID = N_IMP + N_REP
NS = (4, 5, 6, 7)
CLASSES = ("bare", "sheets", "post")
CLS_CYCLE = ("bare", "sheets", "bare", "sheets", "post")
WINDOW = {IMP: 3, REP: 2}
N_BLOCKS = 16                                               # agent.num_workers
ANCHORS = ["T2pub"] * 22 + ["T3|improve"] * 16 + ["T3|repair"] * 5 + ["T1pub"] * 21
T1_SOURCES = ("base", "initial")


def paid_cells() -> List[str]:
    """The cell of paid position p = 0..55: the 11 repair starts evenly spaced among the improve starts."""
    out = [REP if ((p + 1) * N_REP) // N_PAID > (p * N_REP) // N_PAID else IMP for p in range(N_PAID)]
    assert out.count(REP) == N_REP and out.count(IMP) == N_IMP
    return out


def _sched():
    """Contiguous blocks, one per agent-loop worker: 3 or 4 paid starts and 4 anchors."""
    cells, out, blocks, p = paid_cells(), [], [], 0
    for k in range(N_BLOCKS):
        n = 4 if k % 2 == 0 else 3
        b = [f"paid#{c}" for c in cells[p:p + n]] + [f"anchor#{ANCHORS[k + N_BLOCKS * f]}" for f in range(4)]
        p += n
        out += b
        blocks.append(len(b))
    assert p == N_PAID and sorted(x for x in out if x.startswith("anchor#")) == sorted(f"anchor#{a}" for a in ANCHORS)
    return out, blocks


SCHED, BLOCKS = _sched()


def n_of(e: dict) -> int:
    m = re.search(r"/n(\d+)$", str(e.get("group_id") or ""))
    if m is None:
        raise ValueError(f"{e.get('prefix_id')}: no component count in group_id {e.get('group_id')!r}")
    return int(m.group(1))


class Diag2PoolDataset(MprPoolDataset):
    mix_version = 1                                         # the rollout cache stores this data set's state (trainer_mpr1.py _save_rollout_cache)

    def __init__(self, data_files, tokenizer=None, processor=None, config=None, max_samples: int = -1):
        Dataset.__init__(self)
        cfg = config if config is not None else {}
        self.n_items = int(_cfg_get(cfg, "dopt_virtual_len", 10 ** 7))
        self.rng = random.Random(int(_cfg_get(cfg, "seed", 0) or 0))
        tb = int(_cfg_get(cfg, "train_batch_size", 0))
        assert tb in (0, len(SCHED)), f"train_batch_size {tb} != the draw {len(SCHED)}"
        t4 = [p for p in str(_cfg_get(cfg, "dopt_t4_pools", "") or "").split(":") if p]
        fp, ap = (str(_cfg_get(cfg, k, "") or "") for k in ("dopt_fixed_pkb1", "dopt_anchor_pool"))
        assert t4 and all(p and os.path.exists(p) for p in t4 + [fp, ap]), (t4, fp, ap)
        witness = str(_cfg_get(cfg, "dopt_t4_witness", "false")).lower() == "true"
        self.sched = SCHED
        self.imp: Dict[str, Dict[str, List[dict]]] = defaultdict(lambda: defaultdict(list))      # "cls|n" -> board -> entries
        self.rep: Dict[int, Dict[str, List[dict]]] = defaultdict(lambda: defaultdict(list))      # n -> board -> entries
        self.by_id: Dict[str, int] = {}
        self.left_out = 0
        self.meta: Dict[str, dict] = {}                     # prefix id -> {n, cls, board, source}: read by the trainer's records
        for path in t4:
            for e in _read(path):
                if e.get("family_id") != "T4" or e.get("split", "train") != "train" or e.get("source") == "learner" or e.get("phase") not in ("improve", "repair"):
                    continue
                if e.get("from_private_witness") and not witness:
                    self.left_out += 1
                    continue
                if e["prefix_id"] in self.by_id:
                    raise ValueError(f"diag2: {e['prefix_id']} twice in the T4 pools")
                if int(e["remaining"]) < 1:
                    raise ValueError(f"diag2: {e['prefix_id']} has no call left")
                self.by_id[e["prefix_id"]] = len(self.by_id)
                self.meta[e["prefix_id"]] = {"n": n_of(e), "cls": e.get("cls"), "board": e["problem_id"], "source": e.get("source")}
                if e["phase"] == "repair":
                    self.rep[n_of(e)][e["problem_id"]].append(e)
                else:
                    if e.get("cls") not in CLASSES:         # derived when the pool is prepared (prep_pool_diag2.py), never here
                        raise ValueError(f"diag2: {e['prefix_id']} has class {e.get('cls')!r}")
                    self.imp[f"{e['cls']}|{n_of(e)}"][e["problem_id"]].append(e)
        assert self.imp and all(self.rep.get(n) for n in NS), {n: len(self.rep.get(n) or {}) for n in NS}
        self.anc: Dict[str, Dict[str, List[dict]]] = {"T2pub": defaultdict(list), "T3|improve": defaultdict(list), "T3|repair": defaultdict(list)}
        self.t1: List[dict] = []
        for e in _read(fp):
            if e.get("split", "train") != "train" or e.get("source") == "learner":
                continue
            if e.get("family_id") == "T3" and e.get("phase") in ("improve", "repair"):
                self.anc[f"T3|{e['phase']}"][e["problem_id"]].append(e)
            elif e.get("family_id") == "T1pub" and e.get("source") in T1_SOURCES:
                self.t1.append(e)
        for e in _read(ap):
            if (e.get("family_id") or "T2pub") == "T2pub":
                self.anc["T2pub"][e["problem_id"]].append(e)
        assert self.t1 and all(self.anc.values()), (len(self.t1), {k: len(v) for k, v in self.anc.items()})
        self.update = 0
        self.c_imp = 0                                      # improve / repair starts drawn so far: the rotations' positions
        self.c_rep = 0
        self.t = 0                                          # draw clock of `last`
        self.last: Dict[str, int] = {}                      # "cls|n|board" / "repair|n|board" -> clock of its last draw
        self.anc_last: Dict[str, int] = {}
        self.draws: Dict[str, int] = defaultdict(int)
        self.prev_draws: Dict[str, int] = {}

    # ── paid starts ───────────────────────────────────────────────────────────────────────────────────────────────
    def _board(self, tag: str, boards: Dict[str, List[dict]]) -> dict:
        p = min(sorted(boards), key=lambda q: (self.last.get(f"{tag}|{q}", -1), self.rng.random()))
        self.t += 1
        self.last[f"{tag}|{p}"] = self.t
        return self.rng.choice(boards[p])

    def _improve(self) -> dict:
        n, c = NS[self.c_imp % len(NS)], CLS_CYCLE[self.c_imp % len(CLS_CYCLE)]
        self.c_imp += 1
        for k in [c] + [x for x in CLASSES if x != c]:
            if self.imp.get(f"{k}|{n}"):
                self.draws[f"{IMP}#{k}|n{n}"] += 1
                if k != c:
                    self.draws[f"{IMP}#fallback"] += 1
                return self._paid(self._board(f"{k}|{n}", self.imp[f"{k}|{n}"]), IMP)
        self.draws[f"{IMP}#fallback_any"] += 1
        k = self.rng.choice(sorted(k for k, v in self.imp.items() if v))
        return self._paid(self._board(k, self.imp[k]), IMP)

    def _repair(self) -> dict:
        n = NS[self.c_rep % len(NS)]
        self.c_rep += 1
        self.draws[f"{REP}#n{n}"] += 1
        return self._paid(self._board(f"repair|{n}", self.rep[n]), REP)

    def _paid(self, e: dict, cell: str) -> dict:
        info = {k: v for k, v in e.items() if k not in ("tree", "value_fn", "chain", "guided", "split")}
        info.update({"window": max(1, min(WINDOW[cell], int(e["remaining"]))), "reward_fn": "rs1k", "cell": cell})
        return self._wrap(e, info)

    # ── anchors ───────────────────────────────────────────────────────────────────────────────────────────────────
    def _t1_anchor(self) -> dict:
        e = dict(self.rng.choice(self.t1))
        self.draws["anchor#T1pub"] += 1
        info = dict(e)
        info.update({"anchor": True, "window": 1, "reward_fn": "log_ratio", "anchor_key": "T1pub"})
        info.pop("tree", None)
        info.pop("value_fn", None)
        return self._wrap(e, info)

    def _wrap(self, e: dict, info: dict) -> dict:
        return dict(MprPoolDataset._wrap(self, e, info), index=int(self.by_id.get(e["prefix_id"], 0)))

    def __getitem__(self, item):
        a, b = self.sched[int(item) % len(self.sched)].split("#", 1)
        if a == "paid":
            return self._improve() if b == IMP else self._repair()
        return self._t1_anchor() if b == "T1pub" else self._draw_anchor(b)

    # ── after an update ───────────────────────────────────────────────────────────────────────────────────────────
    def end_update(self, _retire=None) -> Dict[str, float]:
        self.update += 1
        self.prev_draws, self.draws = dict(self.draws), defaultdict(int)
        return {}

    def stats(self) -> dict:
        return {f"diag2_pool/draws/{k}": float(v) for k, v in sorted(self.prev_draws.items())}

    def _md5(self) -> str:
        return hashlib.md5("".join(sorted(self.by_id)).encode()).hexdigest()

    def state_dict(self) -> dict:
        rs = self.rng.getstate()
        return {"class": "diag2", "update": self.update, "c_imp": self.c_imp, "c_rep": self.c_rep, "t": self.t, "last": dict(self.last),
                "anc_last": dict(self.anc_last), "rng": [rs[0], list(rs[1]), rs[2]], "draws": dict(self.draws), "prev_draws": dict(self.prev_draws),
                "pool_md5": self._md5()}

    def load_state_dict(self, state: dict) -> None:
        if state.get("class") != "diag2" or state.get("pool_md5") != self._md5():
            raise RuntimeError("diag2: the checkpoint's sampler state is another stage's or another pool's")
        self.update, self.c_imp, self.c_rep, self.t = (int(state[k]) for k in ("update", "c_imp", "c_rep", "t"))
        self.last = {str(k): int(v) for k, v in state["last"].items()}
        self.anc_last = dict(state["anc_last"])
        rs = state["rng"]
        self.rng.setstate((int(rs[0]), tuple(int(x) for x in rs[1]), rs[2]))
        self.draws = defaultdict(int, dict(state["draws"]))
        self.prev_draws = dict(state["prev_draws"])
