"""diag1 (review 12-29, Job 1): pool_tlc17.py's slot table (48 T1pub design-0 slots, 8 T1s slots) with the anchor list from the config.

  data.dopt_diag_anchors   nontarget: 22 T2pub, 21 T3 (16 improve, 5 repair), 21 T4        lineage: 16 T1pub|improve, 16 T2pub, 16 T3 (12, 4), 16 T4
  T1s                      the pool's starts state 8 calls (pool_t1s8v); remaining = 8 - calls; at most 24 decisions (dopt/episode.py: 3 B)
Four anchors a worker block in both lists, so BLOCKS and the batch of 120 are pool_tlc17.py's. State, resume, the applied reply: pool_tlc17.py.
"""
from __future__ import annotations

import os

from dopt_rl import pool_tlc17 as P17
from dopt_rl.pool_mpr1 import _cfg_get
from dopt_rl.pool_tlc17 import BLOCKS, CALLS, N_BLOCKS, T1, T1S, TlcPoolDataset, _atomic    # noqa: F401  BLOCKS: trainer_diag1.py

LISTS = {"lineage": P17.ANCHORS,
         "nontarget": ["T2pub"] * 22 + ["T3|improve"] * 16 + ["T3|repair"] * 5 + ["T4"] * 21}


def sched(anchors):
    """pool_tlc17.py _sched with this anchor list: position f of block k holds anchor k + 16 f."""
    assert len(anchors) == 4 * N_BLOCKS
    base, k, f, out = P17.SCHED, 0, 0, []
    for x in base:
        if x.startswith("slot#"):
            out.append(x)
            continue
        out.append(f"anchor#{anchors[k + N_BLOCKS * f]}")
        f += 1
        if f == 4:
            k, f = k + 1, 0
    assert k == N_BLOCKS and sorted(x for x in out if x.startswith("anchor#")) == sorted(f"anchor#{a}" for a in anchors)
    return out


class DiagPoolDataset(TlcPoolDataset):

    def __init__(self, data_files, tokenizer=None, processor=None, config=None, max_samples: int = -1):
        self.sched = sched(LISTS[str(_cfg_get(config if config is not None else {}, "dopt_diag_anchors", ""))])
        super().__init__(data_files, tokenizer, processor, config, max_samples)

    def _slot_item(self, i: int) -> dict:
        it = super()._slot_item(i)
        info, s = it["extra_info"], self.slots[i]
        info["reward_fn"] = "diag1"
        if s["cell"] == T1S:
            info["remaining"] = CALLS[T1S] - int(s["calls"])
        return it

    def __getitem__(self, item):
        a, b = self.sched[int(item) % len(self.sched)].split("#", 1)
        if a == "slot":
            return self._slot_item(int(b))
        return self._flat_anchor(b) if b in self.flat else self._draw_anchor(b)

    def end_update(self, step, replies):
        out = super().end_update(step, replies)
        over = [i for i, s in enumerate(self.slots) if s["cell"] == T1S and int(s["upto"]) + int(s["held"]) >= 3 * CALLS[T1S]]
        for i in over:
            out["ended"].append(dict(self._end(self.slots[i], step), reason="decisions", feas=False, value=0.0))
            self.slots[i] = None
        for i in over:
            self.slots[i] = self._new(T1S, i)
        if over:
            _atomic(os.path.join(self.run, "slots", f"step{int(step):05d}.json"), self.state_dict())
        return out
