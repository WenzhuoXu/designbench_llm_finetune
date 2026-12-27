"""tlc17 (path stage 17, 12-27; STAGE17_ORDER.md "Units", "Held families"): the slot table and the anchor draws.

56 slots, each a live episode: slots 0-47 T1pub (new episode: design 0 of the training circuit with the fewest live slots, ties at random; ends at
the first feasible design, call 40, or the harness's decision limit), slots 48-55 T1s (new episode: the installed pool's draw, pool_rev16.py; ends at
success or 8 calls). An update draws every slot's current state once; end_update applies one of its eight replies, uniform among those that produced
a new simulated design (a diverged solve and a budget-ended reply whose answer was applied count); if none did, the slot keeps its state and its
decision count goes up by one. The episode log that reply's session wrote is copied to <run>/chains and becomes the slot's state, so the successor is
not simulated again.
64 anchors: T2pub 16 and T3 16 (12 improve, 4 repair) by pool_mpr1's draw, T4 16 uniform over pool_pkb1's T4 entries, T1pub after feasibility 16
uniform over its T1pub improve entries.
State: every end_update writes <run>/slots/step<N>.json (table, rng, draw state); veRL's data.pt holds the same through state_dict; sync(N) puts the
table of update N back (a resumed step whose rollout is cached never asks the data loader for a draw).
"""
from __future__ import annotations

import glob
import json
import os
import random
import shutil
from collections import defaultdict
from typing import Dict, List, Optional

from torch.utils.data import Dataset

from dopt_rl.pool_mpr1 import MprPoolDataset, _cfg_get, _read

CLASS = "tlc17"
T1, T1S = "T1pub|repair", "T1s|repair"
N_T1, N_T1S = 48, 8
CALLS = {T1: 40, T1S: 8}
MAX_DEC = 120                                     # the harness's decision limit: dopt/episode.py max_decisions = 3 B, B = 40
N_BLOCKS = 16                                     # agent.num_workers
ANCHORS = ["T2pub"] * 16 + ["T3|improve"] * 12 + ["T3|repair"] * 4 + ["T4"] * 16 + ["T1pub|improve"] * 16


def _sched():
    """Contiguous blocks, one per agent-loop worker: 3 T1pub slots, a T1s slot in every second block, one anchor of each family."""
    out, blocks = [], []
    for k in range(N_BLOCKS):
        b = [f"slot#{3 * k + i}" for i in range(3)]
        if k % 2 == 0:
            b.append(f"slot#{N_T1 + k // 2}")
        b += [f"anchor#{ANCHORS[k + 16 * f]}" for f in range(4)]
        out += b
        blocks.append(len(b))
    assert sorted(x for x in out if x.startswith("slot#")) == sorted(f"slot#{i}" for i in range(N_T1 + N_T1S))
    assert sorted(x for x in out if x.startswith("anchor#")) == sorted(f"anchor#{a}" for a in ANCHORS)
    return out, blocks


SCHED, BLOCKS = _sched()


def _atomic(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(obj, f)
    os.replace(path + ".tmp", path)


class TlcPoolDataset(MprPoolDataset):
    mix_version = 0

    def __init__(self, data_files, tokenizer=None, processor=None, config=None, max_samples: int = -1):
        cfg = config if config is not None else {}
        self.n_items = int(_cfg_get(cfg, "dopt_virtual_len", 10 ** 7))
        self.rng = random.Random(int(_cfg_get(cfg, "seed", 0)))
        tb = int(_cfg_get(cfg, "train_batch_size", 0))
        assert tb in (0, len(SCHED)), f"train_batch_size {tb} != the draw {len(SCHED)}"
        self.run = os.environ["DOPT_B1_RUN"]
        fp, ft, ap = (str(_cfg_get(cfg, k, "") or "") for k in ("dopt_fixed_pkb1", "dopt_t1s_pool", "dopt_anchor_pool"))
        assert all(p and os.path.exists(p) for p in (fp, ft, ap)), (fp, ft, ap)
        self.d0: Dict[str, dict] = {}             # circuit -> its design-0 state
        self.anc: Dict[str, Dict[str, List[dict]]] = {"T2pub": defaultdict(list), "T3|improve": defaultdict(list), "T3|repair": defaultdict(list)}
        self.flat: Dict[str, List[dict]] = {"T4": [], "T1pub|improve": []}
        for e in _read(fp):
            if e.get("split", "train") != "train" or e.get("source") == "learner":
                continue
            fam, ph = e.get("family_id"), e.get("phase")
            if fam == "T1pub" and e.get("source") == "initial" and int(e["upto"]) == 0:
                assert e["problem_id"] not in self.d0, e["problem_id"]
                self.d0[e["problem_id"]] = e
            elif fam == "T1pub" and ph == "improve":
                self.flat["T1pub|improve"].append(e)
            elif fam == "T4" and ph in ("improve", "repair"):
                self.flat["T4"].append(e)
            elif fam == "T3" and ph in ("improve", "repair"):
                self.anc[f"T3|{ph}"][e["problem_id"]].append(e)
        for e in _read(ap):
            if (e.get("family_id") or "T2pub") == "T2pub":
                self.anc["T2pub"][e["problem_id"]].append(e)
        self.t1s: Dict[str, List[dict]] = defaultdict(list)
        for e in _read(ft):
            assert e["family_id"] == "T1s" and e.get("split", "train") == "train" and int(e["upto"]) == 0, e["prefix_id"]
            self.t1s[e["topology"]].append(e)
        assert len(self.d0) == 9 and self.t1s and all(self.anc.values()) and all(self.flat.values()), (len(self.d0), len(self.t1s))
        self.by_id: Dict[str, int] = {}
        self.update = 0
        self.n_ep = 0
        self.t1s_used: Dict[str, set] = defaultdict(set)
        self.anc_last: Dict[str, int] = {}
        self.draws: Dict[str, int] = defaultdict(int)
        self.slots: List[Optional[dict]] = [None] * (N_T1 + N_T1S)
        for i in range(N_T1 + N_T1S):
            self.slots[i] = self._new(T1 if i < N_T1 else T1S, i)

    # ── episodes ──────────────────────────────────────────────────────────────────────────────────────────────────
    def _new(self, cell: str, slot: int) -> dict:
        if cell == T1:
            n = {c: sum(1 for s in self.slots if s and s["cell"] == T1 and s["base"]["problem_id"] == c) for c in self.d0}
            e = self.d0[self.rng.choice([c for c in sorted(n) if n[c] == min(n.values())])]
        else:
            top = self.rng.choice(sorted(self.t1s))
            fresh = [x for x in self.t1s[top] if x["prefix_id"] not in self.t1s_used[top]]
            if not fresh:
                self.t1s_used[top] = set()
                fresh = list(self.t1s[top])
            e = self.rng.choice(fresh)
            self.t1s_used[top].add(e["prefix_id"])
        self.n_ep += 1
        return {"slot": slot, "cell": cell, "ep": self.n_ep, "born": self.update + 1, "stall": 0, "held": 0, "log": e["log"], "upto": 0, "calls": 0,
                "base": {k: e.get(k) for k in ("prefix_id", "family", "family_id", "problem_id", "group_id", "source", "s_P")}}

    def _slot_item(self, i: int) -> dict:
        s = self.slots[i]
        b = s["base"]
        info = dict(b, log=s["log"], upto=int(s["upto"]), calls=int(s["calls"]), remaining=40 - int(s["calls"]), phase="repair",
                    stratum=f"{s['cell']}|slot", prefix_id=f"{b['prefix_id']}:e{s['ep']}:c{s['calls']}:d{s['upto'] + s['held']}", window=1, reward_fn="tlc17",
                    cell=s["cell"], tlc={"slot": i, "ep": int(s["ep"]), "cell": s["cell"], "c0": int(s["calls"])})
        return self._wrap(info, info)

    def _flat_anchor(self, key: str) -> dict:
        e = dict(self.rng.choice(self.flat[key]))
        self.draws[f"anchor#{key}"] += 1
        info = dict(e)
        info.update({"anchor": True, "window": 1, "reward_fn": "log_ratio", "anchor_key": key})
        info.pop("tree", None)
        info.pop("value_fn", None)
        return self._wrap(e, info)

    def __getitem__(self, item):
        a, b = SCHED[int(item) % len(SCHED)].split("#", 1)
        if a == "slot":
            return self._slot_item(int(b))
        return self._flat_anchor(b) if b in self.flat else self._draw_anchor(b)

    # ── the applied reply ─────────────────────────────────────────────────────────────────────────────────────────
    def end_update(self, step: int, replies: Dict[int, List[dict]]) -> dict:
        """replies: slot -> the update's sessions of it ({sess, new, ...agent_loop_tlc17's "tlc" record}). Returns {"ended": [...], "chosen": {slot: sess}}."""
        self.update = int(step)
        ended, chosen, free = [], {}, []
        for i, s in enumerate(list(self.slots)):
            rs = sorted((r for r in replies.get(i, []) if int(r["ep"]) == int(s["ep"]) and int(r["c0"]) == int(s["calls"]) and os.path.exists(r["log"])),
                        key=lambda r: int(r["sess"]))
            if not rs:                                        # no session came back: the state is drawn again, a third time in a row the episode is left
                s["stall"] += 1
                if s["stall"] >= 3:
                    ended.append(dict(self._end(s, step), reason="no reply", feas=False, value=None))
                    free.append(i)
                continue
            s["stall"] = 0
            new = [x for x in rs if x["new"]]
            if not new:                                       # the state stands; the decision is spent
                s["held"] += 1
                if int(s["upto"]) + int(s["held"]) >= MAX_DEC:
                    ended.append(dict(self._end(s, step), reason="decisions", feas=False, value=0.0))
                    free.append(i)
                continue
            r = self.rng.choice(new)
            chosen[i] = int(r["sess"])
            d = os.path.join(self.run, "chains", f"e{int(s['ep']):05d}_s{i:02d}")
            os.makedirs(d, exist_ok=True)
            dst = os.path.join(d, f"u{int(step):05d}.jsonl")
            shutil.copyfile(r["log"], dst + ".tmp")
            os.replace(dst + ".tmp", dst)
            for old in glob.glob(os.path.join(d, "u*.jsonl")):      # one file holds the whole episode; two checkpoints reach back at most
                if int(os.path.basename(old)[1:6]) < int(step) - 3:
                    os.remove(old)
            s.update(log=dst, upto=int(r["upto"]), calls=int(r["end_calls"]))
            why = ("feasible" if r["feas_end"] else "calls" if int(r["end_calls"]) >= CALLS[s["cell"]] else "decisions" if r["done"] or int(s["upto"]) + int(s["held"]) >= MAX_DEC
                   else "prompt length" if not r["fits"] else None)
            if why:
                c = int(r["end_calls"])
                v = (0.3 + 0.7 * (41 - c) / 40.0) * float(r["L"]) if why == "feasible" else 0.0
                ended.append(dict(self._end(s, step), reason=why, feas=why == "feasible", value=v, L=r.get("L")))
                free.append(i)
        cells = {i: self.slots[i]["cell"] for i in free}
        for i in free:                                        # ended chains leave the live count before the new ones are drawn
            self.slots[i] = None
        for i in free:
            self.slots[i] = self._new(cells[i], i)
        _atomic(os.path.join(self.run, "slots", f"step{int(step):05d}.json"), self.state_dict())
        return {"ended": ended, "chosen": chosen}

    def _end(self, s: dict, step: int) -> dict:
        return {"slot": s["slot"], "cell": s["cell"], "ep": s["ep"], "problem_id": s["base"]["problem_id"], "calls": int(s["calls"]), "born": s["born"],
                "ended": int(step), "log": s["log"]}

    def stats(self) -> dict:
        t1 = [s for s in self.slots if s["cell"] == T1]
        out = {"tlc_pool/t1pub_calls_mean": sum(s["calls"] for s in t1) / len(t1), "tlc_pool/episodes": float(self.n_ep),
               "tlc_pool/held": float(sum(int(s["held"]) for s in self.slots))}
        for s in t1:
            k = "tlc_pool/slots/" + s["base"]["problem_id"].replace("T1pub_", "")
            out[k] = out.get(k, 0.0) + 1.0
        return out

    # ── state ─────────────────────────────────────────────────────────────────────────────────────────────────────
    def state_dict(self) -> dict:
        rs = self.rng.getstate()
        return {"class": CLASS, "update": self.update, "n_ep": self.n_ep, "slots": [dict(s, base=dict(s["base"])) for s in self.slots],
                "t1s_used": {k: sorted(v) for k, v in self.t1s_used.items()}, "anc_last": dict(self.anc_last), "rng": [rs[0], list(rs[1]), rs[2]]}

    def load_state_dict(self, state: dict) -> None:
        if state.get("class") != CLASS:
            raise RuntimeError("tlc17: the checkpoint's sampler state is another stage's")
        self.update, self.n_ep = int(state["update"]), int(state["n_ep"])
        self.slots = [dict(s, base=dict(s["base"])) for s in state["slots"]]
        self.t1s_used = defaultdict(set, {k: set(v) for k, v in state["t1s_used"].items()})
        self.anc_last = dict(state["anc_last"])
        rs = state["rng"]
        self.rng.setstate((int(rs[0]), tuple(int(x) for x in rs[1]), rs[2]))

    def sync(self, step: int) -> bool:
        """The table as it stood after update `step`; True when it had to be read back."""
        if self.update == int(step):
            return False
        with open(os.path.join(self.run, "slots", f"step{int(step):05d}.json"), encoding="utf-8") as f:
            self.load_state_dict(json.load(f))
        return True
