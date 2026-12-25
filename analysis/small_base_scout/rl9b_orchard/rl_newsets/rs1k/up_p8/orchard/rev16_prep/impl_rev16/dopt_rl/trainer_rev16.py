"""rev16 trainer (path stage 16, 12-24; REV16_ORDER.md): trainer_mpr1.py with these changes, everything else line for line:
  credit      (REV16_ORDER.md, amended 12-24 evening) a reverse session with k >= 2 trains every executed turn: each of its L rows carries the
              session's advantage and the coefficient w = 1 / L on the policy and on the KL term; every other own session keeps its first
              decision (w = 1). Token weights a w / Z on the policy term and beta_kl w / Z on the KL term, Z = sum of w x response tokens over
              the trained own rows (= the installed Z where every w is 1). Every turn holds the sampler record of its own two requests
  retirement  a reverse visit (state, k) retires when >= 2 of its 8 own sessions finish clean with D = 0 and G >= Bar(state, k) (the bar
              travels as sgo R_T, pool_rev16.py); no stored chain exists, so every off-policy branch below stays empty
  T1s         the cell T1s|repair (pool_rev16.py): first-decision credit on the on-policy path as T1pub|repair (K 4). Its scale S is its own;
              S_ref stays the median over the installed four cells, so no other cell's divisor or clip moves. Its pass values are written
              beside the progress series (t1s), never into it. RevLoopManager hands the 104 items to the 16 workers by pool_rev16.BLOCKS
  names       progress mode gpg_rev16 (the series starts at the first update of this run), rev16_records.jsonl, config b1_9b_rev16

Launch (one Orchard node, 4 H100; scripts/rev_stage_9b.sh):
  python -m dopt_rl.trainer_rev16 --config-path=<impl>/configs --config-name=b1_9b_rev16
"""
from __future__ import annotations

import copy
import json
import logging
import math
import os
import re
import threading
import time
from collections import defaultdict
from pprint import pprint
from typing import Dict, List, Optional

import hydra
import numpy as np
import ray
import torch
import transfer_queue as tq
from omegaconf import OmegaConf
from tensordict import TensorDict
from transfer_queue import KVBatchMeta

from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
from verl.workers.utils.padding import response_to_nested
from verl.utils.tensordict_utils import maybe_fix_3d_position_ids as _maybe_fix_3d

from dopt_rl import sampler_true as ST
from dopt_rl import sampler_lora
from dopt_rl.adv import SCALE_BETA, SCALE_MIN_ROWS_BRANCH, _ret_terms
from dopt_rl.trainer import DoptTrainerSync, _atomic_json, _atomic_torch, _extra_fields, _patch_deferred, _row_table
from dopt_rl.trainer_sgo import SgoTrainerSync

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

INVALID = frozenset({"refused", "malformed", "unfinished"})
THINK_CAP = 6400
THINK_BUDGET = 8000
BETA_KL = 0.05
BETA_ANC = 0.05
U_BAD = 0.010                      # 0.20 beta_KL
SIGMA_BETA = 0.2

T1S = "T1s|repair"
K_CELL = {"T4|improve": 3, "T4|repair": 1, "T1pub|repair": 4, "T1pub|improve": 3, T1S: 4}
IMPROVE = frozenset({"T4|improve", "T1pub|improve"})
EARLY_PASSES = True
CALL = re.compile(r"\b([A-Z][A-Z0-9_]{2,})\(([^()]*)\)")   # = gpk1_prep/extract_gpk1.py
MARK = {"T4|improve": 1.0, "T4|repair": 2.0, "T1pub|repair": 3.0, "T1pub|improve": 4.0, T1S: 5.0}      # losses_mpr1.CELL_KEYS order; T1s has no key there
CLEAN0 = frozenset({"solve", "archive"})


def _jk(g: List[float], K: int) -> float:
    """pass@K value of a set of returns: E max of K drawn without replacement, K = min(K, n)."""
    v = sorted(float(x) for x in g)
    n = len(v)
    if n == 0:
        return 0.0
    K = max(1, min(int(K), n))
    cn = math.comb(n, K)
    return float(sum(math.comb(i - 1, K - 1) * v[i - 1] for i in range(K, n + 1)) / cn)


def _every_turn(half, win) -> bool:
    """Reverse starts with k >= 2: every executed turn of an own session is a trained row."""
    return half == "reverse" and int(win or 1) >= 2


def _t1_gate(action: Optional[str]) -> bool:
    """T1pub|improve (3.3): the j = 0 action sets an integer multiplier (SET_M) or >= 2 distinct (verb, target) pairs."""
    calls = CALL.findall(str(action or ""))
    pairs = {(v, (a.split(",")[0].strip() if a else "")) for v, a in calls}
    return any(v == "SET_M" for v, _ in calls) or len(pairs) >= 2


class RevTrainerSync(SgoTrainerSync):

    def __init__(self, config):
        DoptTrainerSync.__init__(self, config)               # no teacher (SgoTrainerSync.__init__ starts one)
        d = config.get("dopt", None) or {}
        s = d.get("mpr", None) or {}
        self.beta_kl = float(s.get("beta_kl", BETA_KL))
        self.beta_anc = float(s.get("beta_anc", BETA_ANC))
        self.u_bad = float(s.get("u_bad", U_BAD))

        self.stop_id = int(os.environ["DOPT_SGO_STOP_ID"])
        self.eos_ids = {int(x) for x in os.environ.get("DOPT_SGO_EOS_IDS", "").split(",") if x}
        self.sig_path = os.path.join(self.dopt_run, "gpk_sigma.json")
        self.scale_path = os.path.join(self.dopt_run, "gpk_scale.json")     # gpk1g: pkb1's per-cell S state
        self._piece: Dict[int, str] = {}
        self._gpk_rows: Dict[str, dict] = {}
        self._gpk_rec: dict = {}
        self._early = None
        os.makedirs(os.path.join(self.dopt_run, "anchor_texts"), exist_ok=True)
        if not (config.algorithm.get("rollout_correction") or {}).get("bypass_mode", False):
            raise RuntimeError("mpr1: algorithm.rollout_correction.bypass_mode must be true (gate A3)")

    def on_step_end(self):
        """The weight sync, then the share of dW the sampler holds: every replica's loaded LoRA slots (sampler_lora.WorkerExtension writes
        them at the sync) against the checkpoint of this update."""
        t0 = time.time()
        super().on_step_end()
        t1 = time.time()
        try:
            r = sampler_lora.carried_all(sampler_lora.ref_from_ckpt(os.path.join(self.config.trainer.default_local_dir,
                                         f"global_step_{self.global_steps}", "actor")), os.environ["DOPT_B1_SLOTS"], since=t0)
        except Exception as e:                             # a reading only: the update stands
            logger.warning("mpr1: sampler share not read at step %s: %r", self.global_steps, e)
            return
        pend = dict(getattr(self, "_pending_sync_metrics", None) or {})
        pend.update({f"mpr/sampler_{k}": float(v) for k, v in r.items()})
        pend["mpr/sampler_read_s"] = time.time() - t1
        self._pending_sync_metrics = pend
        logger.warning("mpr1: step %s sampler holds of dW: %s", self.global_steps, json.dumps(r))

    def _compute_old_log_prob(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """Bypass mode: old_log_probs = rollout_log_probs (trainer_base); no pass, so no </think> log-prob copy of it either."""
        e = getattr(self, "_early", None)
        if e is not None and e.get("old"):                 # done in _sgo_early on these rows
            e["old"] = False
            return batch
        return DoptTrainerSync._compute_old_log_prob(self, batch, metrics)

    # ── kept rows (independent of the values) ─────────────────────────────────────────────────────────────────────
    @staticmethod
    def _keep_index(rows: List[dict], efs: List[dict]):
        """(trajectories {(uid, sess): [row indices sorted by j]}, anchors, kept row indices)."""
        traj: Dict[tuple, List[int]] = defaultdict(list)
        anc: List[int] = []
        for i, (r, e) in enumerate(zip(rows, efs)):
            if str(r["uid"]).startswith("pad"):
                continue
            if r.get("kl_anchor"):
                anc.append(i)
            elif (e.get("dopt") or {}).get("sgo"):
                traj[(r["uid"], r["sess"])].append(i)
        keep = []
        for k, ix in traj.items():
            ix.sort(key=lambda i: int(rows[i]["j"]))
            f = ix[0]
            if int(rows[f]["j"]) != 0:
                continue
            d0 = efs[f].get("dopt") or {}
            keep.extend(ix if _every_turn((d0.get("sgo") or {}).get("half"), d0.get("k_calls")) else [f])
        return traj, anc, sorted(set(keep) | set(anc))

    def _sgo_early(self, pid, keys, tags, efs, batch, metrics) -> bool:
        """sgo1L2's overlap without the teacher: rollout cache, balance of the kept rows, old-logp and reference passes,
        while the deferred value files arrive."""
        t0 = time.time()
        self._save_rollout_cache(pid, keys, tags)
        metrics["gpk/early_cache_s"] = time.time() - t0
        rows = _row_table(keys, efs)
        _, _, keep = self._keep_index(rows, efs)
        if not keep:
            return True
        new = KVBatchMeta(partition_id=pid, keys=[keys[i] for i in keep], tags=[tags[i] for i in keep],
                          extra_info=dict(getattr(batch, "extra_info", None) or {}))
        bal = PPOTrainerSync._balance_batch(self, new, metrics, logging_prefix="global_seqlen")
        t2 = time.time()
        b = self._compute_old_log_prob(bal, metrics)
        metrics["gpk/early_old_s"] = time.time() - t2
        t3 = time.time()
        if self.use_reference_policy:
            b = self._compute_ref_log_prob(b, metrics)
        metrics["gpk/early_ref_s"] = time.time() - t3
        metrics["gpk/early_total_s"] = time.time() - t0
        self._early = {"batch": b, "keys": set(new.keys), "old": True, "ref": bool(self.use_reference_policy)}
        return True

    # ── 1. returns, groups, kept rows ─────────────────────────────────────────────────────────────────────────────
    def _balance_batch(self, batch: KVBatchMeta, metrics, logging_prefix="global_seqlen", keep_minibatch=False):
        keys, tags = list(batch.keys), list(batch.tags)
        if not keys:
            raise RuntimeError("no rows in this update: every session returned no decision")
        pid = batch.partition_id
        efs = _extra_fields(pid, keys)
        pending = any((e.get("dopt") or {}).get("defer") for e in efs)
        self._early = None
        cache_saved = False
        t_w = time.time()
        if pending and EARLY_PASSES and not getattr(self, "_cached_step", False):
            try:
                cache_saved = self._sgo_early(pid, keys, tags, efs, batch, metrics)
            except Exception:                               # noqa: BLE001  the stock order runs instead
                logger.exception("gpk1: early passes failed; the old-logp / ref passes run after the values")
                self._early = None
        if pending:
            t_p = time.time()
            _patch_deferred(efs, metrics)
            metrics["gpk/value_wait_after_early_s"] = time.time() - t_p
        metrics["gpk/balance_head_s"] = time.time() - t_w
        rows = _row_table(keys, efs)
        for r, e in zip(rows, efs):
            d = e.get("dopt") or {}
            r.update({"sgo": d.get("sgo"), "sgo_val": d.get("sgo_val"), "kind": d.get("kind"),
                      "think_tokens": int(d.get("think_tokens") or 0), "action": d.get("action"), "win": d.get("k_calls")})
        if not getattr(self, "_cached_step", False) and not cache_saved:
            self._save_rollout_cache(pid, keys, tags)
        traj, anchors, keep = self._keep_index(rows, efs)

        # trajectories
        T: Dict[tuple, dict] = {}
        for k, ix in traj.items():
            f = rows[ix[0]]
            if int(f["j"]) != 0:
                continue
            sg = f["sgo"] or {}
            budget_any = any(str(rows[i]["think_end"]) == "budget" for i in ix)
            fail_any = any(str(rows[i]["kind"]) in INVALID for i in ix)
            pv = bool(f.get("pv"))
            G = float(f.get("Gp") or 0.0) if pv else 0.0
            D = float(f.get("D") or 0.0) if pv else 0.0
            mfail = budget_any or fail_any
            if mfail:
                G, D = 0.0, min(0.0, D)                      # model failure stays in its group (3.3)
            gate = True
            if sg.get("cell") == "T1pub|improve":
                gate = _t1_gate(f.get("action"))
                if not gate:
                    G = 0.0
            tmax = max(int(rows[i]["think_tokens"]) for i in ix)
            clean0 = str(f["kind"]) in CLEAN0 and str(f["think_end"]) != "budget"
            T[k] = {"key": f["key"], "uid": k[0], "sess": int(k[1]), "cell": sg.get("cell"), "half": sg.get("half"),
                    "R_T": sg.get("R_T"), "fam": str(f["family_id"] or ""), "prefix_id": f["prefix_id"],
                    "stratum": f.get("stratum"), "G": G, "D": D, "pv": pv, "valued": pv or mfail, "mfail": mfail,
                    "budget_any": budget_any, "fail_any": fail_any, "turns": len(ix), "tmax": tmax, "t1_gate": gate,
                    "guided": sg.get("guided"), "n_traces": sg.get("n_traces"), "sgo_val": f.get("sgo_val"),
                    "gid": sg.get("gid"), "win": f.get("win"), "clean0": clean0, "kind0": str(f["kind"]), "chain": sg.get("chain"),
                    "turn_gids": ([(rows[i].get("sgo") or {}).get("gid") for i in ix] if sg.get("chain") else None)}
        # groups: per start uid, unguided members and guided slots
        grp: Dict[str, dict] = defaultdict(lambda: {"on": [], "off": defaultdict(list)})
        for k, t in T.items():
            g = grp[t["uid"]]
            if t["guided"] is None:
                g["on"].append(k)
            else:
                g["off"][int(t["guided"])].append(k)
        # gpk1g (coordinator item 5): a group with a value error of the utilities (an improve window without its scale or
        # offset, sgo_value.u_fields) is left out whole: no unguided or guided row of it is trained; one log line each
        bad_u: Dict[str, str] = {}
        for k, t in T.items():
            ue = (t.get("sgo_val") or {}).get("u_error")
            if ue and t["uid"] not in bad_u:
                bad_u[t["uid"]] = str(ue)
        for u, ue in bad_u.items():
            g = grp.pop(u)
            for k in list(g["on"]) + [k for ks in g["off"].values() for k in ks]:
                T[k]["valued"] = False
                T[k]["u_left_out"] = True
            logger.error("gpk1g: value error, group %s left out: %s", u, ue)
        if bad_u:
            with open(os.path.join(self.dopt_run, "value_errors.jsonl"), "a", encoding="utf-8") as f:
                for u, ue in bad_u.items():
                    f.write(json.dumps({"step": int(self.global_steps), "uid": u, "error": ue,
                                        "time": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
        metrics["gpk/u_error_groups"] = float(len(bad_u))
        self._gpk_u_err = bad_u

        retire = []
        for u, g in grp.items():
            on = [T[k] for k in g["on"] if T[k]["valued"]]
            if not on or on[0]["half"] != "reverse":
                continue
            bar = float(on[0]["R_T"])
            n_match = sum(1 for x in on if not x["mfail"] and abs(x["D"]) <= 1e-12 and x["G"] >= bar - 1e-12)
            if n_match >= 2:
                retire.append((on[0]["prefix_id"], int(on[0]["win"])))
        for i in anchors:
            rows[i]["anchor_fam"] = "T3" if str(rows[i]["family_id"] or "") == "T3" else "T2pub"

        ds = getattr(self, "train_dataset", None)
        if ds is not None and hasattr(ds, "end_update"):
            metrics.update(ds.end_update(retire))
            metrics.update(ds.stats())
        metrics["gpk/retire_now"] = float(len(retire))

        keep_keys = {keys[i] for i in keep}
        self._gpk_T = T
        self._gpk_grp = {u: {"on": list(g["on"]), "off": {tr: list(ks) for tr, ks in g["off"].items()}} for u, g in grp.items()}
        self._gpk_rows = {}
        for k, t in T.items():
            if t["key"] in keep_keys:
                self._gpk_rows[t["key"]] = {"kind": "target", "tk": k, **t}
                if _every_turn(t["half"], t["win"]):         # the later turns of the session
                    for i in traj[k][1:]:
                        self._gpk_rows[rows[i]["key"]] = {"kind": "target", **t, "key": rows[i]["key"],
                                                          "tk": (k[0], k[1], int(rows[i]["j"]))}
        for i in anchors:
            self._gpk_rows[rows[i]["key"]] = {"kind": "anchor", "fam": rows[i]["anchor_fam"],
                                              "think_end": rows[i]["think_end"], "uid": rows[i]["uid"],
                                              "prefix_id": rows[i]["prefix_id"]}
        self._gpk_lens(traj, T, rows)
        self._gpk_rate = self._pooled_rate([dict(r, sgo=None) if (r.get("sgo") or {}).get("chain") else r for r in rows], anchors)
        try:
            rm = tq.kv_batch_get(keys=keys, partition_id=pid, select_fields=["response_mask"])["response_mask"]
            rlen = (rm.offsets().diff() if rm.is_nested else torch.full((len(keys),), rm.shape[1])).tolist()
            plen = [int(r.get("prompt_len") or 0) for r in rows]
            ks = set(keep)
            metrics["gpk/gen_resp_tokens"] = float(sum(rlen))
            metrics["gpk/gen_rows"] = float(len(keys))
            metrics["gpk/total_tokens"] = float(sum(plen[i] + rlen[i] for i in ks))
            metrics["gpk/kept_resp_tokens"] = float(sum(rlen[i] for i in ks))
        except Exception:                                   # noqa: BLE001
            logger.exception("gpk1: token counts failed")
        self._dopt_skip_update = not keep
        if not keep:
            keep = [0]
        keep_set = set(keep)
        drop = [keys[i] for i in range(len(keys)) if i not in keep_set]
        if drop:
            tq.kv_clear(keys=drop, partition_id=pid)
        new = KVBatchMeta(partition_id=pid, keys=[keys[i] for i in keep], tags=[tags[i] for i in keep],
                          extra_info=dict(getattr(batch, "extra_info", None) or {}))
        metrics.update({"dopt/rows_trained": 0 if self._dopt_skip_update else len(keep),
                        "gpk/target_trajectories": float(len(T)), "gpk/anchor_rows": float(len(anchors))})
        self._dopt_contrast = len(T)
        if self._early is not None:
            if set(new.keys) == self._early["keys"] and not self._dopt_skip_update:
                metrics["gpk/early_used"] = 1.0
                return self._early["batch"]
            logger.error("gpk1: kept rows differ from the early passes' rows; the passes run again on the kept rows")
            self._early = None
        return PPOTrainerSync._balance_batch(self, new, metrics, logging_prefix=logging_prefix,
                                             keep_minibatch=keep_minibatch)

    def _gpk_lens(self, traj, T, rows) -> None:
        lens = defaultdict(list)
        for k, ix in traj.items():
            if k not in T:
                continue
            tag = "guided" if T[k]["guided"] is not None else "on"
            for i in ix:
                j = "j0" if int(rows[i]["j"]) == 0 else "j1+"
                lens[(T[k]["fam"], tag, j)].append((int(rows[i]["think_tokens"]), str(rows[i]["think_end"]) == "budget"))
        self._gpk_lenrec = {f"{f}|{t}|{j}": {"n": len(v), "mean": float(np.mean([z for z, _ in v])),
                                             "median": float(np.median([z for z, _ in v])),
                                             "budget": int(sum(1 for _, b in v if b))}
                            for (f, t, j), v in sorted(lens.items())}

    def _save_checkpoint(self):
        DoptTrainerSync._save_checkpoint(self)

    # ── sigma_cell: EMA state per step (a resumed or repeated step reads the state of the step before it) ─────────
    def _sigma_prev(self) -> Dict[str, float]:
        k = int(self.global_steps)
        hist = {}
        if os.path.exists(self.sig_path):
            with open(self.sig_path, encoding="utf-8") as f:
                hist = json.load(f)
        prev = {}
        for s in sorted((int(x) for x in hist), reverse=True):
            if s < k:
                prev = dict(hist[str(s)].get("sigma") or {})
                break
        return prev, hist

    def _scale_prev(self):
        """gpk1g: pkb1's S state after the latest earlier step (gpk_scale.json, keyed by step), and the whole history."""
        k = int(self.global_steps)
        hist = {}
        if os.path.exists(self.scale_path):
            with open(self.scale_path, encoding="utf-8") as f:
                hist = json.load(f)
        prev = {}
        for s in sorted((int(x) for x in hist), reverse=True):
            if s < k:
                prev = {c: float(v) for c, v in (hist[str(s)].get("S_after") or {}).items()}
                break
        return prev, hist

    # ── 2. coefficients ───────────────────────────────────────────────────────────────────────────────────────────
    # ── gpk1e: the rollout cache is written in a thread while the early GPU passes run ────────────────────────────
    def _save_rollout_cache(self, pid: str, keys: List[str], tags: List[dict]) -> None:
        """trainer.py's _save_rollout_cache with the same file and contents: the rows are read from the transfer queue
        here (before any row is dropped); the copies and the write to disk run in a thread, joined before the advantages
        (_join_cache) so the next update's cache never races this one."""
        self._join_cache()
        try:
            t0 = time.time()
            td = tq.kv_batch_get(keys=list(keys), partition_id=pid)
            _maybe_fix_3d(td)
            ds = getattr(self, "train_dataset", None)
            snap = copy.deepcopy(ds.state_dict()) if ds is not None and getattr(ds, "mix_version", 0) else None
            meta = {"keys": list(keys), "tags": [copy.deepcopy(t) for t in tags], "sampler_state": snap,
                    "global_steps": int(self.global_steps), "mode": self.dopt_mode,
                    "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
            path = self._rollout_cache_path()
            self._cache_get_s = time.time() - t0
        except Exception:                                   # noqa: BLE001  the cache must never stop training
            logger.exception("rollout cache: read failed")
            return

        def write():
            try:
                t1 = time.time()
                full = []
                for n in range(len(meta["keys"])):
                    one = td[n]
                    full.append({f: (one[f].clone() if isinstance(one[f], torch.Tensor) else copy.deepcopy(one[f]))
                                 for f in one.keys()})
                os.makedirs(os.path.dirname(path), exist_ok=True)
                _atomic_torch(path, dict(meta, rows=full))
                for f in os.listdir(os.path.dirname(path)):     # one update's rollout at a time
                    if f != os.path.basename(path) and f.endswith(".pt"):
                        os.remove(os.path.join(os.path.dirname(path), f))
                self._cache_write_s = time.time() - t1
                logger.warning("rollout cache: %d rows -> %s (read %.1f s, copy + write %.1f s in a thread)",
                               len(meta["keys"]), path, self._cache_get_s, self._cache_write_s)
            except Exception:                               # noqa: BLE001
                logger.exception("rollout cache: save failed")

        self._cache_thread = threading.Thread(target=write, name="rollout_cache", daemon=True)
        self._cache_thread.start()

    def _join_cache(self, metrics: Optional[dict] = None) -> None:
        th = getattr(self, "_cache_thread", None)
        if th is None:
            return
        t0 = time.time()
        th.join()
        self._cache_thread = None
        if metrics is not None:
            metrics["gpk/cache_join_s"] = time.time() - t0
            metrics["gpk/cache_get_s"] = float(getattr(self, "_cache_get_s", 0.0) or 0.0)
            metrics["gpk/cache_write_s"] = float(getattr(self, "_cache_write_s", 0.0) or 0.0)

    def _compute_advantage(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        self._join_cache(metrics)
        keys = list(batch.keys)
        pid = batch.partition_id
        pads = [k for k in keys if str(k).startswith("pad")]     # veRL's padding rows copy the first row's fields; their reply is one token
        if pads:
            tq.kv_batch_put(keys=pads, partition_id=pid, fields=TensorDict(
                {ST.FIELD: torch.from_numpy(ST.empty(len(pads)))[:, None, :]}, batch_size=len(pads)))
        data = tq.kv_batch_get(keys=keys, partition_id=pid, select_fields=["response_mask", "responses"])
        nested_mask = data["response_mask"]
        pad = data.to_padded_tensor()
        m = pad["response_mask"].double()
        Bn, L = m.shape
        N = float(m.sum())

        resp = pad["responses"].long()
        Ltok = m.sum(dim=1)
        A = torch.zeros_like(m)
        W = torch.zeros_like(m)
        MK = torch.zeros_like(m)                             # row marks of losses_mpr1 (+cell off-policy, -cell on-policy)
        info = [self._gpk_rows.get(k) for k in keys]
        row_of = {x["tk"]: i for i, x in enumerate(info) if x and x["kind"] == "target"}
        anc = [i for i, x in enumerate(info) if x and x["kind"] == "anchor"]
        T, grp = self._gpk_T, self._gpk_grp

        # unguided A_ret per group
        aret: Dict[tuple, float] = {}
        vhat: Dict[tuple, float] = {}
        cell_ret = defaultdict(list)
        contrast: Dict[str, bool] = {}
        for u, g in grp.items():
            mem = [k for k in g["on"] if T[k]["valued"]]
            if len(mem) < 2:
                contrast[u] = False
                continue
            cell = T[mem[0]]["cell"]
            a, v = _ret_terms([T[k]["G"] for k in mem], [T[k]["D"] for k in mem], K_CELL[cell])
            for k, ai, vi in zip(mem, a, v):
                aret[k], vhat[k] = float(ai), float(vi)
            contrast[u] = max(abs(x) for x in a) > 1e-9
            if contrast[u]:
                cell_ret[cell].extend(float(x) for x in a)
        # gpk1g (coordinator item 3): pkb1's per-cell scale exactly as pkb1 ran it (adv.dopt_pkb1_advantages + AdvScale,
        # trainer.py _pkb1_advantages): S_cell = EMA .2 of the p95 - p5 range of A_ret over the cell's contrast rows (cells
        # with >= SCALE_MIN_ROWS_BRANCH of them); S is the state of the earlier updates, a cell without one self-seeds with
        # this update's range; S_ref = median of S over cells; x = clip(A_ret / max(1, S_cell / S_ref), +-S_ref), re-centred
        # over the group; gain 1 (pkb1's gain None). Guided rows take the same divisor and clip.
        S_prev, hist = self._scale_prev()
        ranges = {c: float(np.percentile(np.asarray(v, dtype=np.float64), 95) - np.percentile(np.asarray(v, dtype=np.float64), 5))
                  for c, v in cell_ret.items() if len(v) >= SCALE_MIN_ROWS_BRANCH}
        S_used = dict(S_prev)
        seeded = {}
        for c, v in ranges.items():
            if c not in S_used and v > 0.0:
                S_used[c] = v
                seeded[c] = v
        Sa = {c: float(v) for c, v in S_used.items() if float(v) > 0.0}
        S4 = [v for c, v in Sa.items() if c != T1S]
        ref = float(np.median(S4)) if S4 else None
        div = {c: max(1.0, v / ref) for c, v in Sa.items()} if ref else {}
        S_after = dict(S_prev)
        for c, v in ranges.items():                          # AdvScale.update: first value as is, then the EMA
            S_after[c] = float(v) if c not in S_prev else (1.0 - SCALE_BETA) * float(S_prev[c]) + SCALE_BETA * float(v)
        clip_n = defaultdict(lambda: {"on": 0, "on_clip": 0, "off": 0, "off_clip": 0})

        def scl(c, a):
            v = float(a) / div.get(c, 1.0)
            if ref is None:
                return v, False
            return min(max(v, -ref), ref), abs(v) > ref

        # A_i of the unguided rows: x re-centred + u~ (group-centred over the group's valued unguided siblings)
        A_on: Dict[tuple, float] = {}
        x_on: Dict[tuple, float] = {}
        u_on: Dict[tuple, float] = {}
        for u, g in grp.items():
            mem = [k for k in g["on"] if T[k]["valued"]]
            if len(mem) < 2 or not contrast[u]:
                continue
            c = T[mem[0]]["cell"]
            sc = [scl(c, aret[k]) for k in mem]
            xs = [v for v, _ in sc]
            clip_n[c]["on"] += len(sc)
            clip_n[c]["on_clip"] += sum(1 for _, cl in sc if cl)
            mx = float(np.mean(xs))
            uu = []
            for k in mem:
                t = T[k]
                uu.append(-self.u_bad if t["mfail"] else
                          -self.u_bad * min(1.0, max(0.0, (t["tmax"] - THINK_CAP) / (THINK_BUDGET - THINK_CAP))))
            mu = float(np.mean(uu))
            for k, xv, uv in zip(mem, xs, uu):
                x_on[k], u_on[k] = xv - mx, uv - mu
                A_on[k] = (xv - mx) + (uv - mu)
        # A_g of the guided rows
        A_off: Dict[tuple, dict] = {}
        for u, g in grp.items():
            if not g["off"]:
                continue
            mem = [k for k in g["on"] if T[k]["valued"]]
            ch = next((T[k] for ks in g["off"].values() for k in ks if T[k]["chain"]), None)
            if not mem and ch is None:
                continue
            c = T[mem[0]]["cell"] if mem else ch["cell"]
            gon = [T[k]["G"] for k in mem]
            base = _jk(gon, K_CELL[c])                       # final form item 3: the pass@K value of the unguided G+
            gmax = max(gon) if gon else 0.0                 # gpk1i: a stored chain without a valued sibling: J = 0
            adm = {}
            for tr, ks in g["off"].items():
                v = [T[k] for k in ks if T[k]["valued"]]
                if not v:
                    continue
                Gg = float(np.mean([x["G"] for x in v]))
                Dg = float(np.mean([x["D"] for x in v]))
                clean = all(x["clean0"] and not x["mfail"] for x in v)
                ok = clean and all(abs(x["D"]) <= 1e-12 for x in v) and Gg > 0.0 and Gg > gmax
                tk = next((k for k in ks if k in row_of), None)
                why = None if ok else ("unclean" if not clean else "D" if abs(Dg) > 1e-12 else "G<=0" if Gg <= 0.0
                                       else "G<=max_on")
                ag_v, ag_cl = scl(c, Gg - base) if ok else (0.0, False)   # gpk1g: pkb1's divisor and clip
                if ok:
                    clip_n[c]["off"] += 1
                    clip_n[c]["off_clip"] += int(ag_cl)
                A_off[tk if tk is not None else ks[0]] = {"A_g": ag_v, "A_g_clipped": bool(ag_cl), "G_g": Gg,
                                                          "D_g": Dg, "base": base, "max_on": gmax, "admit": ok,
                                                          "why": why, "cell": c, "row": tk, "n_sess": len(v),
                                                          "gid": v[0].get("gid"), "prefix_id": v[0]["prefix_id"],
                                                          "chain": v[0].get("chain"), "turn_gids": v[0].get("turn_gids")}
                if ok:
                    adm[tr] = tk if tk is not None else ks[0]
            for kk in adm.values():                          # two admitted rows of one state count one half each
                A_off[kk]["rho"] = 1.0 / len(adm)

        # gpk1g: the scale state of this step (a resumed or repeated step reads the state of the step before it)
        sig = {"S_prev": S_prev, "S_used": S_used, "S_after": S_after, "seeded": seeded, "ref": ref, "div": div,
               "ranges": ranges, "n_contrast": {c: len(v) for c, v in cell_ret.items()},
               "clip": {c: dict(v, on_share=(v["on_clip"] / v["on"] if v["on"] else None),
                                off_share=(v["off_clip"] / v["off"] if v["off"] else None)) for c, v in clip_n.items()}}
        rms_now = ranges
        hist[str(int(self.global_steps))] = dict(sig, time=time.time())
        try:
            _atomic_json(self.scale_path, hist)
        except OSError as e:
            logger.warning("gpk1g: scale state not written: %s", e)

        # spans, forecast masks and Z_PG
        on_rows = []                                         # (row, session advantage, w)
        for k in A_on:
            if k not in row_of or abs(A_on[k]) <= 1e-12:
                continue
            Lt = int(T[k]["turns"]) if _every_turn(T[k]["half"], T[k]["win"]) else 1
            for j in range(Lt):
                i = row_of.get((k[0], k[1], j) if j else k)
                if i is None:
                    logger.error("rev16: turn %d of %s not trained: row missing", j, k)
                    continue
                on_rows.append((i, A_on[k], 1.0 / Lt))
        off_rows = []
        Z_on = float(sum(w * float(Ltok[i]) for i, _, w in on_rows))
        Z_pg = Z_on
        L_on = float(np.mean([float(Ltok[i]) for i, _, _ in on_rows])) if on_rows else None      # mean response length of the update's trained on-policy rows
        for k, o in A_off.items():
            if o["row"] is None or not o["admit"] or o["A_g"] <= 0.0:
                continue
            # gpk1i: one row per turn of a stored chain (its own gid, row and record), one row otherwise
            if o.get("chain"):
                o["turns"] = [{"turn": j, "gid": gd, "row": ((k[0], k[1], j) if j else o["row"]), "A_g": o["A_g"]}
                              for j, gd in enumerate(o["turn_gids"])]
            for q in (o["turns"] if o.get("chain") else [o]):
                i = row_of.get(q["row"])
                n = int(float(Ltok[i])) if i is not None else -1
                if i is None:
                    q.update(skip="row missing")
                    logger.error("mpr1: off-policy row %s (gid %s) not trained: row missing", q["row"], q.get("gid"))
                    continue
                ids = resp[i, :max(n, 1)].tolist()
                tc = next((p for p, t in enumerate(ids) if t == self.stop_id), n)
                fam = info[i]["fam"]
                fm = self._fc_mask(fam, ids[:tc]) + [1] + (self._fc_mask(fam, ids[tc + 1:n]) if tc + 1 < n else [])
                fm = fm[:n]
                M = float(sum(fm))
                if M <= 0.0:
                    q.update(skip="every token masked", mfc=0, fc_masked=n, len=n)
                    continue
                om = 1.0 if L_on is None else min(1.0, L_on / M)       # A6: turn weight
                q.update(mfc=int(M), fc_masked=int(n - M), len=n, omega=om)
                off_rows.append((i, q, fm))
                Z_pg += om * M
        Z_pg = max(Z_pg, 1.0)
        for i, a, w in on_rows:
            A[i] += m[i] * (a * w / Z_pg)
            W[i] = m[i] * (self.beta_kl * w / max(Z_on, 1.0))
            MK[i] = -m[i] * MARK[info[i]["cell"]]
        for i, o, fm in off_rows:
            n = len(fm)
            A[i, :n] += m[i, :n] * torch.tensor(fm, dtype=m.dtype) * (o["omega"] * o["A_g"] / Z_pg)
            MK[i] = m[i] * MARK[info[i]["cell"]]
        zf = defaultdict(float)
        for i in anc:
            zf[info[i]["fam"]] += float(Ltok[i])
        for i in anc:
            W[i] = m[i] * (self.beta_anc / max(zf[info[i]["fam"]], 1.0))

        # |A| accounting per cell; off-policy tokens at the LUFFY derivative's peak 1 (the realised share, with the live
        # derivative, comes from the loss: mpr/coef_on|off_<cell>)
        coef = defaultdict(float)
        for i in [i for i, _, _ in on_rows]:
            coef[f"on|{info[i]['cell']}"] += float(A[i].abs().sum())
        for i in [i for i, _, _ in off_rows]:
            coef[f"off_max|{info[i]['cell']}"] += float(A[i].abs().sum())
        # rows, response tokens and term weights by kind of row
        kinds = defaultdict(lambda: {"rows": 0, "tokens": 0.0, "pg": 0.0, "kl": 0.0})
        for i, x in enumerate(info):
            if not x:
                continue
            q = kinds["anchor" if x["kind"] == "anchor" else "fixed_j0" if x["half"] != "reverse" else "rev_k1" if not _every_turn(x["half"], x["win"])
                      else "rev_kn_first" if len(x["tk"]) == 2 else "rev_kn_later"]
            q["rows"] += 1
            q["tokens"] += float(Ltok[i])
            q["pg"] += float(A[i].abs().sum())
            q["kl"] += float(W[i].sum())
        self._rev_kinds = {k: dict(v) for k, v in kinds.items()}
        for k, v in self._rev_kinds.items():
            metrics.update({f"rev/{n}/{k}": float(z) for n, z in v.items()})
        coef = dict(coef)
        shares = {c: coef.get(f"off_max|{c}", 0.0) / max(coef.get(f"off_max|{c}", 0.0) + coef.get(f"on|{c}", 0.0), 1e-12) for c in MARK}

        zero = torch.zeros_like(m)
        out = TensorDict({"advantages": response_to_nested((A * N).float(), nested_mask),
                          "returns": response_to_nested((A * N).float(), nested_mask),
                          "rollout_is_weights": response_to_nested((W * N).float(), nested_mask),
                          "sgo_b": response_to_nested(MK.float(), nested_mask),
                          "sgo_stopw": response_to_nested(zero.float(), nested_mask)}, batch_size=len(keys))
        put = tq.kv_batch_put(keys=keys, partition_id=pid, fields=out)

        try:
            self._gpk_progress(vhat, metrics)
            self._gpk_records(keys, info, anc, m, resp, N, Z_pg, Z_on, L_on, zf, sig, rms_now, A_on, x_on, u_on,
                              A_off, off_rows, on_rows, coef, shares, aret, contrast, metrics)
        except Exception:                                   # noqa: BLE001  a record must never stop the step
            logger.exception("gpk1: records failed")
        fields = list(put.fields) if getattr(put, "fields", None) is not None else None
        return KVBatchMeta(partition_id=pid, keys=keys, tags=list(batch.tags), fields=fields,
                           extra_info=dict(getattr(batch, "extra_info", None) or {}))

    # ── progress and records ──────────────────────────────────────────────────────────────────────────────────────
    def _gpk_progress(self, vhat: Dict[tuple, float], metrics: dict) -> None:
        T = self._gpk_T
        by_st = defaultdict(list)
        by_cell = defaultdict(list)
        t1s = [v for k, v in vhat.items() if T[k]["cell"] == T1S]
        for k, v in vhat.items():
            t = T[k]
            if t["cell"] == T1S:
                continue
            if t["half"] == "fixed" and t["guided"] is None:
                by_st[str(t["stratum"])].append(v)
                by_cell[str(t["cell"])].append(v)
        st_means = {k: float(np.mean(v)) for k, v in by_st.items() if len(v) >= 4}
        rate_all, n_bud, n_all, cells = self._gpk_rate
        rec = {"time": time.time(), "mode": "gpg_rev16", "step": int(getattr(self, "global_steps", 0)),
               "fixed_trajectories": int(sum(len(v) for v in by_st.values())),
               "progress": float(np.mean(list(st_means.values()))) if st_means else None,
               "by_stratum": st_means, "by_cell": {c: float(np.mean(v)) for c, v in by_cell.items()},
               "t1s": {"n": len(t1s), "mean": float(np.mean(t1s)) if t1s else None}, "strata": len(st_means), "think_budget": rate_all, "think_budget_n": [n_bud, n_all],
               "think_budget_by_cell": {k: [v[0], v[1], v[0] / v[1]] for k, v in sorted(cells.items())}}
        metrics["dopt/progress_fixed"] = rec["progress"] if rec["progress"] is not None else float("nan")
        metrics["gpk/think_budget_all"] = rate_all
        if t1s:
            metrics["rev/t1s_pass_value"] = float(np.mean(t1s))
        run = os.environ.get("DOPT_B1_RUN")
        if run:
            with open(os.path.join(run, "progress.jsonl"), "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        self._gpk_rec = {"progress": rec}

    def _gpk_records(self, keys, info, anc, m, resp, N, Z_pg, Z_on, L_on, zf, sig, rms_now, A_on, x_on, u_on,
                     A_off, off_rows, on_rows, coef, shares, aret, contrast, metrics):
        T, grp = self._gpk_T, self._gpk_grp
        cells = defaultdict(lambda: defaultdict(float))
        for k, t in T.items():
            c = cells[f"{t['cell']}#{t['half']}"]
            c["traj"] += 1
            c["guided"] += int(t["guided"] is not None)
            c["valued"] += int(t["valued"])
            c["mfail"] += int(t["mfail"])
            c["G_pos"] += int(t["G"] > 0)
            c["t1_gate_off"] += int(not t["t1_gate"])
        for u, g in grp.items():
            if g["on"]:
                c = cells[f"{T[g['on'][0]]['cell']}#{T[g['on'][0]]['half']}"]
                c["groups"] += 1
                c["contrast_groups"] += int(bool(contrast.get(u)))
        ag = defaultdict(list)
        why = defaultdict(lambda: defaultdict(int))
        for k, o in A_off.items():
            ag[o["cell"]].append(o["A_g"])
            why[o["cell"]]["admitted" if o["admit"] else str(o["why"])] += 1
        rec = {"step": int(self.global_steps), "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "N": N, "Z_PG": Z_pg,
               "Z_on": Z_on, "Z_anchor": dict(zf), "scale": sig, "ranges": rms_now,
               "rows_by_kind": dict(getattr(self, "_rev_kinds", {}) or {}), "rows_on": len(on_rows), "rows_off": len(off_rows), "anchor_rows": len(anc),
               "A_on_abs_mean": float(np.mean([abs(v) for v in A_on.values()])) if A_on else None,
               "x_rms_by_cell": {}, "A_g": {c: {"n": len(v), "pos": int(sum(1 for z in v if z > 0)),
                                               "mean": float(np.mean(v))} for c, v in ag.items()},
               "L_on": L_on, "omega": [o["omega"] for _, o, _ in off_rows],
               "coef_abs": coef, "off_share_max": shares,
               "cells": {c: dict(v) for c, v in cells.items()}, "think_len": dict(getattr(self, "_gpk_lenrec", {}) or {}),
               "progress": (self._gpk_rec or {}).get("progress"),
               "guided_admission": {c: dict(v) for c, v in why.items()},
               "guided": [{k2: o.get(k2) for k2 in ("cell", "prefix_id", "gid", "A_g", "G_g", "D_g", "base", "max_on",
                                                    "admit", "why", "skip", "A_g_clipped", "chain", "turns")}
                          for o in A_off.values()],
               "trajectories": [{k2: t.get(k2) for k2 in ("cell", "half", "prefix_id", "uid", "sess", "G", "D", "R_T",
                                                          "guided", "n_traces", "gid", "clean0", "kind0", "mfail",
                                                          "budget_any", "fail_any", "tmax", "turns", "win", "t1_gate", "sgo_val",
                                                          "u_left_out", "chain")}
                                | {"A_ret": aret.get(k), "x": x_on.get(k), "u": u_on.get(k), "A": A_on.get(k)}
                                for k, t in T.items()]}
        by_c = defaultdict(list)
        for k, v in x_on.items():
            by_c[T[k]["cell"]].append(v)
        rec["x_rms_by_cell"] = {c: float(np.sqrt(np.mean(np.square(v)))) for c, v in by_c.items()}
        ab = defaultdict(list)                              # gpk1g: mean |A| per cell (unguided A_i, admitted guided A_g)
        for k, v in A_on.items():
            ab[T[k]["cell"]].append(abs(v))
        for o in A_off.values():
            if o["admit"]:
                ab[o["cell"] + "|guided"].append(abs(o["A_g"]))
        rec["A_abs_mean_by_cell"] = {c: float(np.mean(v)) for c, v in ab.items()}
        rec["u_error_groups"] = dict(getattr(self, "_gpk_u_err", {}) or {})
        with open(os.path.join(self.dopt_run, "rev16_records.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        with open(os.path.join(self.dopt_run, "anchor_texts", f"step{int(self.global_steps):05d}.jsonl"), "w",
                  encoding="utf-8") as f:
            for i in anc:
                ids = [int(t) for t, mm in zip(resp[i].tolist(), m[i].tolist()) if mm > 0]
                f.write(json.dumps({"key": keys[i], "family": info[i]["fam"], "prefix_id": info[i]["prefix_id"],
                                    "think_end": info[i]["think_end"], "tokens": len(ids),
                                    "text": self.tokenizer.decode(ids, skip_special_tokens=False)}) + "\n")
        for k_, v in shares.items():
            metrics[f"mpr/off_share_max/{k_}"] = v
        for c in MARK:
            metrics[f"mpr/admitted/{c}"] = float((why.get(c) or {}).get("admitted", 0))
            metrics[f"mpr/visits/{c}"] = float(sum((why.get(c) or {}).values()))
        for c, v in (sig.get("div") or {}).items():
            metrics[f"gpk/div/{c}"] = float(v)
        for c, v in (sig.get("clip") or {}).items():
            if v.get("on_share") is not None:
                metrics[f"gpk/clip_on/{c}"] = float(v["on_share"])
        if sig.get("ref") is not None:
            metrics["gpk/S_ref"] = float(sig["ref"])
        metrics["gpk/rows_off"] = float(len(off_rows))
        metrics["gpk/rows_on"] = float(len(on_rows))


# ── entry point: TaskRunnerV1 body running RevTrainerSync ──
@ray.remote
class RevTaskRunner:
    def __init__(self):
        self.config = None
        self.trainer = None
        self.agent_loop_manager = None

    def init_agent_loop_manager(self):
        from verl.trainer.ppo.v1 import AgentLoopManagerTQ
        from dopt_rl.pool_rev16 import BLOCKS

        class RevLoopManager(AgentLoopManagerTQ):
            def generate_sequences(self, prompts):
                """AgentLoopManagerTQ.generate_sequences with the update's items split by BLOCKS (chunk(16) of 104 gives 15 parts)."""
                if len(prompts) != sum(BLOCKS) or len(self.agent_loop_workers) != len(BLOCKS):
                    return AgentLoopManagerTQ.generate_sequences(self, prompts)
                ray.get([w.generate_sequences.remote(c) for w, c in zip(self.agent_loop_workers, prompts.split(BLOCKS), strict=True)])

        self.agent_loop_manager = RevLoopManager.create(
            config=self.config, llm_client=self.trainer.get_llm_client(),
            teacher_client=self.trainer.get_teacher_client(),
            reward_loop_worker_handles=self.trainer.get_reward_handles())

    def run(self, config):
        import dopt_rl.adv      # noqa: F401  registers "dopt_b1" in this process
        from dopt.fmt import MARKER
        from verl.utils.logging_utils import configure_verl_logging
        configure_verl_logging()
        if not os.path.exists(MARKER):
            raise RuntimeError(f"dopt checkout lacks {MARKER} (prompt format v2)")
        assert config.trainer.v1.trainer_mode == "sync", "mpr1 runs the V1 sync path"
        config.transfer_queue.enable = True
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)
        self.config = config
        tq.init(config.transfer_queue)
        succeeded = False
        try:
            self.trainer = RevTrainerSync(config=config)
            self.trainer.init()
            self.init_agent_loop_manager()
            self.trainer.fit(self.agent_loop_manager)
            succeeded = True
        finally:
            try:
                tracking = getattr(self.trainer, "logger", None)
                if tracking is not None:
                    tracking.finish(exit_code=0 if succeeded else 1)
            finally:
                tq.close()


@hydra.main(config_path="pkg://verl.trainer.config", config_name="ppo_trainer", version_base=None)
def main(config):
    """python -m dopt_rl.trainer_rev16 --config-path=<impl>/configs --config-name=b1_9b_rev16 [overrides]"""
    import dopt_rl.adv      # noqa: F401
    from verl.trainer.main_ppo import run_ppo
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import validate_config
    from verl.utils.device import auto_set_device
    auto_set_device(config)
    validate_config(config=config, use_reference_policy=need_reference_policy(config),
                    use_critic=need_critic(config))
    OmegaConf.resolve(config)
    run_ppo(config, task_runner_class=RevTaskRunner)


if __name__ == "__main__":
    main()
