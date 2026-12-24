"""rev16 (path stage 16, 12-24; REV16_ORDER.md): the other half of each cell's slots are reverse starts of pool_rev16 (rev16_prep/pool):
one line per state of a stored verified chain of the base 27B / Flash with its entries "targets": [{k, G, R, target, writer, ...}], k =
counted calls from the state to the chain's target design. No stored reply is read or trained.

Visit       (state, k): 8 own sessions on the plain prompt, window = k calls. Bar(state, k) = highest G among the state's entries with that
            k; it travels as sgo R_T, enters no gradient term and is read by the trainer's retirement only.
Draw        per cell: k uniform over the k values that hold a live (state, k); then problem (uniform over those with a live state at that k,
            problems not yet drawn in this update first), then state. A slot of a cell with nothing live runs a T4|improve reverse start.
Retirement  the trainer hands over (state, k) when two clean own sessions with D = 0 reach the bar.
Fixed half, anchors, slots and their order as pool_mpr1; the fixed starts of dopt_fixed_new (design0 of the new T4 boards) join pkb1's.
"""
from __future__ import annotations

import hashlib
import os
import random
from collections import defaultdict
from typing import Dict, List

from dopt_rl.pool_mpr1 import CELLS, FIXED_SOURCES, H_CELL, REWARD_CELL, SCHED, MprPoolDataset, _cell_of, _cfg_get, _read

CLASS = "rev16"


class RevPoolDataset(MprPoolDataset):
    def __init__(self, data_files, tokenizer=None, processor=None, config=None, max_samples: int = -1):
        cfg = config if config is not None else {}
        self.n_items = int(_cfg_get(cfg, "dopt_virtual_len", 10 ** 7))
        self.rng = random.Random(int(_cfg_get(cfg, "seed", 0)))
        tb = int(_cfg_get(cfg, "train_batch_size", 0))
        assert tb in (0, len(SCHED)), f"train_batch_size {tb} != the draw {len(SCHED)}"
        rp = str(_cfg_get(cfg, "dopt_reverse_pool", ""))
        fp = str(_cfg_get(cfg, "dopt_fixed_pkb1", ""))
        f27 = str(_cfg_get(cfg, "dopt_fixed_27b", ""))
        fnew = str(_cfg_get(cfg, "dopt_fixed_new", "") or "")
        assert all(p and os.path.exists(p) for p in (rp, fp, f27)), (rp, fp, f27)
        assert not fnew or os.path.exists(fnew), fnew
        self.sched = SCHED
        self.entries: List[dict] = []
        self.by: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))   # "cell#src" -> pid -> idx
        self.bar: Dict[str, Dict[int, float]] = {}                                          # state -> k -> bar
        for src, path in (("reverse", rp), ("pkb1", fp), ("pkb1", fnew), ("27b", f27)):
            for e in (_read(path) if path else []):
                c = _cell_of(e)
                if c not in CELLS or e.get("split", "train") != "train":
                    continue
                e = dict(e, _src=src, _cell=c)
                if src == "reverse":
                    b: Dict[int, float] = {}
                    for t in e["targets"]:
                        k = int(t["k"])
                        assert 1 <= k <= min(H_CELL[c], int(e["remaining"])) and float(t["G"]) > 0.0, (e["prefix_id"], t)
                        b[k] = max(float(t["G"]), b.get(k, 0.0))
                    assert b and e["prefix_id"] not in self.bar, e["prefix_id"]
                    self.bar[e["prefix_id"]] = b
                self.by[f"{c}#{src}"][e["problem_id"]].append(len(self.entries))
                self.entries.append(e)
        self.by_id: Dict[str, int] = {}
        for i, e in enumerate(self.entries):
            self.by_id.setdefault(f"{e['_src']}:{e['prefix_id']}", i)
        miss = [c for c in CELLS if not (self.by[f"{c}#pkb1"] or self.by[f"{c}#27b"])]
        assert not miss, f"no fixed state of {miss}"
        self.anc: Dict[str, Dict[str, List[dict]]] = {"T2pub": defaultdict(list), "T3|improve": defaultdict(list), "T3|repair": defaultdict(list)}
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
        self.gone: Dict[str, List[int]] = {}                  # state -> retired k values
        self.used: Dict[str, set] = defaultdict(set)
        self.anc_last: Dict[str, int] = {}
        self.fixed_turn: Dict[str, int] = defaultdict(int)
        self.draws: Dict[str, int] = defaultdict(int)
        self.prev_draws: Dict[str, int] = {}

    # ── draws ─────────────────────────────────────────────────────────────────────────────────────────────────────
    def _live_k(self, cell: str) -> Dict[int, Dict[str, List[int]]]:
        """k -> problem -> states with a live (state, k)."""
        out: Dict[int, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
        for p, ix in self.by[f"{cell}#reverse"].items():
            for i in ix:
                s = self.entries[i]["prefix_id"]
                dead = self.gone.get(s, ())
                for k in self.bar[s]:
                    if k not in dead:
                        out[k][p].append(i)
        return out

    def _pick_reverse(self, cell: str):
        live = self._live_k(cell)
        if not live:
            return None
        k = self.rng.choice(sorted(live))
        key = f"{cell}#reverse"
        fresh = sorted(p for p in live[k] if p not in self.used[key])
        if not fresh:
            self.used[key] -= set(live[k])
            fresh = sorted(live[k])
        p = self.rng.choice(fresh)
        self.used[key].add(p)
        return self.entries[self.rng.choice(live[k][p])], k

    def _draw_target(self, cell: str, half: str) -> dict:
        if half == "bridge":                                  # pool_mpr1's slot name of the second half
            for c in dict.fromkeys((cell, "T4|improve")):
                r = self._pick_reverse(c)
                if r is not None:
                    self.draws[f"{cell}#reverse" + ("" if c == cell else "_to_T4|improve")] += 1
                    self.draws[f"{c}#reverse_k{r[1]}"] += 1
                    return self._reverse_item(r[0], c, r[1])
            raise RuntimeError("rev16: no live reverse start is left in T4|improve")
        t = self.fixed_turn[cell]
        self.fixed_turn[cell] += 1
        for src in (FIXED_SOURCES if t % 2 == 0 else FIXED_SOURCES[::-1]):
            e = self._pick(f"{cell}#{src}")
            if e is not None:
                self.draws[f"{cell}#fixed_{src}"] += 1
                return self._item(e, cell, "fixed")
        raise RuntimeError(f"rev16: no fixed state left in {cell}")

    def _reverse_item(self, e: dict, cell: str, k: int) -> dict:
        info = {q: v for q, v in e.items() if not q.startswith("_") and q != "targets"}
        info.update({"window": int(k), "reward_fn": REWARD_CELL[cell], "value_fn": "sgo1", "cell": cell,
                     "sgo": {"cell": cell, "half": "reverse", "R_T": float(self.bar[e["prefix_id"]][int(k)]), "D_T": 0.0, "sv": e.get("sv"),
                             "tree_src": e.get("tree_src"), "source": "reverse"}})
        return self._wrap(e, info)

    # ── feedback from the trainer ─────────────────────────────────────────────────────────────────────────────────
    def end_update(self, retire: List[tuple]) -> Dict[str, float]:
        """Once per update after the rollout: retire = [(state, k)]; start the next draw."""
        n = 0
        for s, k in retire:
            if int(k) in self.bar.get(s, {}) and int(k) not in self.gone.get(s, []):
                self.gone.setdefault(s, []).append(int(k))
                n += 1
        self.update += 1
        self.used = defaultdict(set)
        self.prev_draws, self.draws = dict(self.draws), defaultdict(int)
        return {"rev_pool/retired_now": float(n)}

    def stats(self) -> dict:
        out = {"rev_pool/visits_total": float(sum(len(b) for b in self.bar.values())), "rev_pool/visits_retired": float(sum(len(v) for v in self.gone.values()))}
        for c in CELLS:
            for k, d in sorted(self._live_k(c).items()):
                out[f"rev_pool/live/{c}#k{k}"] = float(sum(len(v) for v in d.values()))
        out.update({f"rev_pool/draws/{k}": float(v) for k, v in sorted(self.prev_draws.items())})
        return out

    # ── torchdata Stateful: saved in data.pt with the dataloader ────────────────────────────────────────────────
    def state_dict(self) -> dict:
        return {"class": CLASS, "update": self.update, "gone": {k: list(v) for k, v in self.gone.items()}, "used": {k: sorted(v) for k, v in self.used.items()},
                "anc_last": dict(self.anc_last), "rng": self.rng.getstate(), "draws": dict(self.draws), "prev_draws": dict(self.prev_draws),
                "fixed_turn": dict(self.fixed_turn), "pool_md5": hashlib.md5("".join(sorted(self.by_id)).encode()).hexdigest()}

    def load_state_dict(self, state: dict) -> None:
        if state.get("class") != CLASS:                       # another stage's sampler state: the table starts empty
            return
        self.update = int(state["update"])
        self.gone = {str(k): [int(x) for x in v] for k, v in dict(state.get("gone", {})).items()}
        self.used = defaultdict(set, {k: set(v) for k, v in dict(state.get("used", {})).items()})
        self.anc_last = dict(state.get("anc_last", {}))
        rs = state["rng"]
        self.rng.setstate((int(rs[0]), tuple(int(x) for x in rs[1]), rs[2]))
        self.draws = defaultdict(int, dict(state.get("draws", {})))
        self.prev_draws = dict(state.get("prev_draws", {}))
        self.fixed_turn = defaultdict(int, dict(state.get("fixed_turn", {})))
