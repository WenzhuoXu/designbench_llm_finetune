"""gst18 (path stage 18, 12-29; STAGE18_ORDER.md "Starts"): pool_tlc17.py's slot table with a second kind of T1pub chain.

  slots 0-47   T1pub; even slots: design-0 chains as in stage 17 (24); odd slots: generated starts (24). Each kind keeps its own even spread over the
               nine circuits (new chain: the circuit with the fewest live slots of that kind, ties at random). Ends: feasible, call 40, decision limit.
  slots 48-55  T1s, statement and chain end at 8 calls (pool_t1s8).
  generated    a start = a feasible design the trained model once reached on that circuit, k random legal edits away, valid and infeasible in one solve;
               the chain opens on it as design 0 at call 0 (gen_gst18/logs, index.jsonl {prefix_id, problem_id, k, i, log}). Drawn without replacement
               per (circuit, k), then again from the start.
  level rule   RLVE Algorithm 1 per circuit: k uniform in [max(1, h - 3), h], h from 1; a chain that started at k = h and ended counts as one attempt,
               success = feasible; when the last 16 of them hold a success rate of at least .9, h rises by one and the count starts again. h stops at the
               highest k the index holds for the circuit. A chain that lost its sessions is no attempt.
Anchors, the applied reply, resume and the state files are pool_tlc17.py's; the state also holds each circuit's h and count.
"""
from __future__ import annotations

import glob
import os
import shutil
from collections import defaultdict
from typing import Dict, List

from dopt_rl import pool_tlc17 as P17
from dopt_rl.pool_mpr1 import _cfg_get, _read
from dopt_rl.pool_tlc17 import BLOCKS, CALLS, SCHED, T1, T1S, TlcPoolDataset, _atomic   # noqa: F401  BLOCKS, SCHED: trainer_gst18.py

CLASS = "gst18"
D0, GEN = "design0", "generated"
WINDOW, RATE, WIDTH = 16, 0.9, 3                  # RLVE: 128 rollouts = 16 groups of 8; accuracy .9; at most 4 levels in the range


def kind_of(slot: int) -> str:
    return D0 if slot % 2 == 0 else GEN


class GstPoolDataset(TlcPoolDataset):

    def __init__(self, data_files, tokenizer=None, processor=None, config=None, max_samples: int = -1):
        cfg = config if config is not None else {}
        g = str(_cfg_get(cfg, "dopt_gen_index", "") or "")
        assert g and os.path.exists(g), g
        self.gen: Dict[str, Dict[int, List[dict]]] = defaultdict(lambda: defaultdict(list))
        for e in _read(g):
            self.gen[e["problem_id"]][int(e["k"])].append(e)
        self.lev: Dict[str, dict] = {c: {"h": 1, "ok": [], "rose": []} for c in sorted(self.gen)}
        self.gen_used: Dict[str, set] = defaultdict(set)
        super().__init__(data_files, tokenizer, processor, config, max_samples)
        assert set(self.gen) == set(self.d0) and all(set(range(1, max(k) + 1)) == set(k) for k in self.gen.values()), {c: sorted(k) for c, k in self.gen.items()}

    # ── episodes ──────────────────────────────────────────────────────────────────────────────────────────────────
    def _new(self, cell: str, slot: int) -> dict:
        if cell == T1S:
            return super()._new(cell, slot)
        kind = kind_of(slot)
        n = {c: sum(1 for i, s in enumerate(self.slots) if s and s["cell"] == T1 and kind_of(i) == kind and s["base"]["problem_id"] == c) for c in self.d0}
        c = self.rng.choice([x for x in sorted(n) if n[x] == min(n.values())])
        k = None
        if kind == D0:
            e = self.d0[c]
        else:
            h = int(self.lev[c]["h"])
            k = self.rng.randint(max(1, h - WIDTH), h)
            u = f"{c}|{k}"
            fresh = [x for x in self.gen[c][k] if x["prefix_id"] not in self.gen_used[u]]
            if not fresh:
                self.gen_used[u] = set()
                fresh = list(self.gen[c][k])
            e = self.rng.choice(fresh)
            self.gen_used[u].add(e["prefix_id"])
        self.n_ep += 1
        return {"slot": slot, "cell": cell, "ep": self.n_ep, "born": self.update + 1, "stall": 0, "held": 0, "log": e["log"], "upto": 0, "calls": 0,
                "kind": kind, "k": k, "h0": None if k is None else int(self.lev[c]["h"]),
                "base": {q: e.get(q) for q in ("prefix_id", "family", "family_id", "problem_id", "group_id", "source", "s_P")}}

    def _slot_item(self, i: int) -> dict:
        it = super()._slot_item(i)
        info, s = it["extra_info"], self.slots[i]
        info["reward_fn"] = "gst18"
        if s["cell"] == T1S:
            info["remaining"] = CALLS[T1S] - int(s["calls"])
        return it

    # ── the applied reply (pool_tlc17.py end_update; the level rule reads the ended chains before the new ones are drawn) ──
    def end_update(self, step: int, replies: Dict[int, List[dict]]) -> dict:
        self.update = int(step)
        ended, chosen, free = [], {}, []
        for i, s in enumerate(list(self.slots)):
            max_dec = 3 * CALLS[s["cell"]]                    # the harness's decision limit: dopt/episode.py max_decisions = 3 B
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
                if int(s["upto"]) + int(s["held"]) >= max_dec:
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
            why = ("feasible" if r["feas_end"] else "calls" if int(r["end_calls"]) >= CALLS[s["cell"]] else "decisions" if r["done"] or int(s["upto"]) + int(s["held"]) >= max_dec
                   else "prompt length" if not r["fits"] else None)
            if why:
                c = int(r["end_calls"])
                v = (0.3 + 0.7 * (41 - c) / 40.0) * float(r["L"]) if why == "feasible" else 0.0
                ended.append(dict(self._end(s, step), reason=why, feas=why == "feasible", value=v, L=r.get("L")))
                free.append(i)
        for e in ended:
            self._chain_ended(e)
        cells = {i: self.slots[i]["cell"] for i in free}
        for i in free:                                        # ended chains leave the live count before the new ones are drawn
            self.slots[i] = None
        for i in free:
            self.slots[i] = self._new(cells[i], i)
        _atomic(os.path.join(self.run, "slots", f"step{int(step):05d}.json"), self.state_dict())
        return {"ended": ended, "chosen": chosen}

    def _end(self, s: dict, step: int) -> dict:
        return dict(super()._end(s, step), kind=s.get("kind"), k=s.get("k"), h0=s.get("h0"))

    def _chain_ended(self, e: dict) -> None:
        if e.get("kind") != GEN or e["reason"] == "no reply":
            return
        v = self.lev[e["problem_id"]]
        if int(e["k"]) != int(v["h"]):
            return
        v["ok"] = (v["ok"] + [int(bool(e["feas"]))])[-WINDOW:]
        if len(v["ok"]) == WINDOW and sum(v["ok"]) / WINDOW >= RATE and int(v["h"]) < max(self.gen[e["problem_id"]]):
            v["h"], v["ok"] = int(v["h"]) + 1, []
            v["rose"].append(int(e["ended"]))

    def stats(self) -> dict:
        out = super().stats()
        for kind in (D0, GEN):
            t = [s for i, s in enumerate(self.slots) if s["cell"] == T1 and kind_of(i) == kind]
            out[f"tlc_pool/calls_mean/{kind}"] = sum(s["calls"] for s in t) / len(t)
        for c, v in self.lev.items():
            a = c.replace("T1pub_", "")
            out[f"tlc_pool/h/{a}"], out[f"tlc_pool/h_attempts/{a}"], out[f"tlc_pool/h_success/{a}"] = float(v["h"]), float(len(v["ok"])), float(sum(v["ok"]))
        return out

    # ── state ─────────────────────────────────────────────────────────────────────────────────────────────────────
    def state_dict(self) -> dict:
        return dict(super().state_dict(), **{"class": CLASS, "lev": {c: {k: (list(x) if isinstance(x, list) else x) for k, x in v.items()} for c, v in self.lev.items()},
                                             "gen_used": {k: sorted(v) for k, v in self.gen_used.items()}})

    def load_state_dict(self, state: dict) -> None:
        if state.get("class") != CLASS:
            raise RuntimeError("gst18: the checkpoint's sampler state is another stage's")
        super().load_state_dict(dict(state, **{"class": P17.CLASS}))
        self.lev = {c: {k: (list(x) if isinstance(x, list) else x) for k, x in v.items()} for c, v in state["lev"].items()}
        self.gen_used = defaultdict(set, {k: set(v) for k, v in state["gen_used"].items()})
