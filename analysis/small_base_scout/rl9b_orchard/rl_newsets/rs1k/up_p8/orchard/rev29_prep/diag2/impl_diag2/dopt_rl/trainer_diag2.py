"""diag2 trainer (review 12-29; JOB1_SPEC_final.md 4.2, Round 8a): T4 RL from merged_fcr1g17 on stage 15's exact-serving, sampler-true path
(trainer_mpr1.py; loss losses_diag2.py), without stored chains.

  units       56 T4 starts x 8 sessions (pool_diag2.py), windows 3 / 2 counted calls; one trained row per session, its j = 0 row; 64 anchor replies
  value       agent_loop.py's installed path without a value_fn: improve pkval.session_value (G+, D), repair the summed rs1k reward of the lineage's calls,
              gamma .95 per counted call, D = 0; the values arrive in the defer files after the reference pass
  advantage   adv_diag2.py: K 3 / 1, estimator g, u_bad .10, hard j = 0 failures outside the return, infrastructure failures A = 0
  loss, KL    A_i / Z_on per token over the rows with |A_i| > 1e-12, KL beta_kl / Z_on on the same rows; anchors beta_anc / Z_f per token, f in {T2pub, T3, T1pub}
  records     <run>/diag2_updates.jsonl (one line an update), diag2_rows.jsonl (one line a session), kl_terms.jsonl, dw.jsonl (|dW_t|^2, |dW_t|^2 / t, and the
              cosines of the steps between kept checkpoints), progress.jsonl (mode gpg_diag2: think_budget = budget-ended replies / replies over every executed
              T4 turn and every anchor reply; progress = mean v_hat per cell, a record, no stop reads it)
  kept        global_step_{dopt.diag.keep}: adapter and optimiser shards linked into <run>/kept, out of veRL's rotation
Launch (one Orchard node, 4 H100; scripts/diag2_stage_9b.sh):
  python -m dopt_rl.trainer_diag2 --config-path=<impl>/configs --config-name=b1_9b_diag2_t4_unpin
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import defaultdict
from pprint import pprint
from typing import Dict, List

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

from dopt_rl import sampler_lora
from dopt_rl import sampler_true as ST
from dopt_rl.adv_diag2 import diag2_advantages
from dopt_rl.losses_diag2 import TERMS
from dopt_rl.trainer import _atomic_json, _extra_fields, _patch_deferred, _row_table
from dopt_rl.trainer_mpr1 import EARLY_PASSES, INVALID, K_CELL, MARK, MprTrainerSync

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

MODE = "gpg_diag2"                                           # scripts/diag2_stage_9b.sh think_stop reads this string from progress.jsonl
CELLS = ("T4|improve", "T4|repair")
EPS = 1e-12


def anchor_family(r: dict) -> str:
    f = str(r.get("family_id") or "")
    if f not in ("T2pub", "T3", "T1pub"):
        raise ValueError(f"diag2: anchor row {r.get('prefix_id')} of family {f!r}")
    return f


def inner(X: dict, Y: dict) -> float:
    """<dW_X, dW_Y> of two adapters {module: (A, B)} from r x r products."""
    return float(sum(((X[k][1].T @ Y[k][1]) * (X[k][0] @ Y[k][0].T)).sum() for k in X))


class Diag2TrainerSync(MprTrainerSync):

    def __init__(self, config):
        super().__init__(config)
        self.keep_at = sorted(int(x) for x in config.dopt.diag.keep)
        self._d2: dict = {}
        self._sig: dict = {}
        self._dw_thread = None

    # ── resume ────────────────────────────────────────────────────────────────────────────────────────────────────
    def _settled_path(self, step: int) -> str:
        return os.path.join(self.dopt_run, "settled", f"step{int(step):05d}")

    def prepare_step(self) -> dict:
        if self.train_dataloader_it is None:                 # the first iterator loads data.pt into the data set: before a cached rollout's state is put there
            self.train_dataloader_it = iter(self.train_dataloader)
        c = self._rollout_cache_path()                       # a rollout whose values were not all in when the trainer stopped is drawn again
        if os.path.exists(c) and not os.path.exists(self._settled_path(self.global_steps)):
            os.remove(c)
            logger.warning("diag2: rollout cache of update %d dropped: its values are not complete", int(self.global_steps))
        out = super().prepare_step()
        ds = self.train_dataset
        if ds.update != int(self.global_steps) - 1 and not getattr(self, "_cached_step", False):
            raise RuntimeError(f"diag2: start draw of update {ds.update + 1} at step {self.global_steps}")
        return out

    # ── 1. rows ───────────────────────────────────────────────────────────────────────────────────────────────────
    @staticmethod
    def _keep_index(rows: List[dict], efs: List[dict]):
        """(sessions {(uid, sess): [row indices sorted by j]}, anchors, kept row indices = every session's j = 0 row and every anchor reply)."""
        traj, anc = defaultdict(list), []
        for i, r in enumerate(rows):
            if str(r["uid"]).startswith("pad"):
                continue
            if r.get("kl_anchor"):
                anc.append(i)
            else:
                traj[(r["uid"], r["sess"])].append(i)
        for ix in traj.values():
            ix.sort(key=lambda i: int(rows[i]["j"]))
        return traj, anc, sorted({ix[0] for ix in traj.values() if int(rows[ix[0]]["j"]) == 0} | set(anc))

    @staticmethod
    def _rate(rows: List[dict]) -> tuple:
        """(rate, budget-ended, replies, per cell [budget-ended, replies]) over every executed T4 turn and every anchor reply."""
        cells = defaultdict(lambda: [0, 0])
        for r in rows:
            if str(r["uid"]).startswith("pad"):
                continue
            c = cells[("anchor|" + anchor_family(r)) if r.get("kl_anchor") else f"{r['family_id']}|{r['phase0']}|{'j0' if int(r['j']) == 0 else 'j1+'}"]
            c[0] += int(str(r["think_end"]) == "budget")
            c[1] += 1
        b, n = sum(v[0] for v in cells.values()), sum(v[1] for v in cells.values())
        return (b / n if n else 0.0), b, n, dict(cells)

    def _balance_batch(self, batch: KVBatchMeta, metrics, logging_prefix="global_seqlen", keep_minibatch=False):
        keys, tags = list(batch.keys), list(batch.tags)
        if not keys:
            raise RuntimeError("no rows in this update: every session returned no decision")
        pid = batch.partition_id
        cached = bool(getattr(self, "_cached_step", False))
        efs = _extra_fields(pid, keys)
        pending = any((e.get("dopt") or {}).get("defer") for e in efs)
        self._early = None
        cache_saved = False
        t0 = time.time()
        if pending and EARLY_PASSES and not cached:
            try:
                cache_saved = self._sgo_early(pid, keys, tags, efs, batch, metrics)
            except Exception:                               # noqa: BLE001  the stock order runs instead
                logger.exception("diag2: early passes failed; the reference pass runs after the values")
                self._early = None
        if pending:
            t1 = time.time()
            _patch_deferred(efs, metrics)
            metrics["gpk/value_wait_after_early_s"] = time.time() - t1
        metrics["gpk/balance_head_s"] = time.time() - t0
        if not cached and not cache_saved:
            self._save_rollout_cache(pid, keys, tags)
        os.makedirs(os.path.join(self.dopt_run, "settled"), exist_ok=True)
        with open(self._settled_path(self.global_steps), "w") as f:
            f.write("%d\n" % len(keys))
        rows = _row_table(keys, efs)
        for r, e in zip(rows, efs):
            r["feasible_end"] = float((e.get("reward_extra_info") or {}).get("feasible_end") or 0.0)
            r["think_tokens"] = int(r.get("think_tokens") or 0)
        ds = self.train_dataset
        if cached and getattr(self, "_cached_sampler_state", None) is not None:
            ds.load_state_dict(self._cached_sampler_state)    # the state after this rollout's draw
            self._cached_sampler_state = None
        metrics.update(ds.end_update())
        metrics.update(ds.stats())
        traj, anchors, keep = self._keep_index(rows, efs)
        paid = []
        for ix in traj.values():
            r = rows[ix[0]]
            if int(r["j"]) != 0:
                continue
            r.update(cell=f"{r['family_id']}|{r['phase0']}", turns=len(ix), later_failed=sum(1 for i in ix[1:] if str(rows[i]["kind"]) in INVALID or str(rows[i]["think_end"]) == "budget"))
            if r["cell"] not in CELLS:
                raise RuntimeError(f"diag2: paid row of {r['cell']}")
            paid.append(ix[0])
        for i in anchors:
            rows[i]["anchor_fam"] = anchor_family(rows[i])
        self._d2 = {"rows": rows, "paid": paid, "anchors": anchors, "sessions": len(traj)}
        self._row_i = {k: i for i, k in enumerate(keys)}
        self._gpk_rate = self._rate(rows)
        try:
            rm = tq.kv_batch_get(keys=keys, partition_id=pid, select_fields=["response_mask"])["response_mask"]
            rlen = (rm.offsets().diff() if rm.is_nested else torch.full((len(keys),), rm.shape[1])).tolist()
            plen = [int(r.get("prompt_len") or 0) for r in rows]
            metrics.update({"gpk/gen_resp_tokens": float(sum(rlen)), "gpk/gen_rows": float(len(keys)), "gpk/total_tokens": float(sum(plen[i] + rlen[i] for i in keep)),
                            "gpk/kept_resp_tokens": float(sum(rlen[i] for i in keep)), "gpk/gen_prompt_tokens": float(sum(plen)),
                            "gpk/cached_prompt_tokens": float(sum(float((e.get("dopt") or {}).get("cached") or 0) for e in efs))})
        except Exception:                                   # noqa: BLE001
            logger.exception("diag2: token counts failed")
        self._dopt_skip_update = not keep
        if not keep:
            keep = [0]
        ks = set(keep)
        drop = [k for i, k in enumerate(keys) if i not in ks]
        if drop:
            tq.kv_clear(keys=drop, partition_id=pid)
        new = KVBatchMeta(partition_id=pid, keys=[keys[i] for i in keep], tags=[tags[i] for i in keep], extra_info=dict(getattr(batch, "extra_info", None) or {}))
        metrics.update({"dopt/rows_trained": 0.0 if self._dopt_skip_update else float(len(keep)), "gpk/target_trajectories": float(len(paid)),
                        "gpk/anchor_rows": float(len(anchors))})
        self._dopt_contrast = len(paid)
        if self._early is not None:
            if set(new.keys) == self._early["keys"] and not self._dopt_skip_update:
                metrics["gpk/early_used"] = 1.0
                return self._early["batch"]
            logger.error("diag2: kept rows differ from the early passes' rows; the passes run again on the kept rows")
            self._early = None
        return PPOTrainerSync._balance_batch(self, new, metrics, logging_prefix=logging_prefix, keep_minibatch=keep_minibatch)

    # ── 2. coefficients ───────────────────────────────────────────────────────────────────────────────────────────
    def _compute_advantage(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        self._join_cache(metrics)
        keys, pid = list(batch.keys), batch.partition_id
        pads = [k for k in keys if str(k).startswith("pad")]     # veRL's padding rows copy the first row's fields; their reply is one token
        if pads:
            tq.kv_batch_put(keys=pads, partition_id=pid, fields=TensorDict(
                {ST.FIELD: torch.from_numpy(ST.empty(len(pads)))[:, None, :]}, batch_size=len(pads)))
        data = tq.kv_batch_get(keys=keys, partition_id=pid, select_fields=["response_mask", "responses"])
        nested_mask = data["response_mask"]
        pad = data.to_padded_tensor()
        m, resp = pad["response_mask"].double(), pad["responses"].long()
        N, Ltok = float(m.sum()), m.sum(dim=1)
        rows, paid = self._d2["rows"], self._d2["paid"]
        S_prev, hist = self._scale_prev()
        cr = diag2_advantages([rows[i] for i in paid], K_CELL, S_prev, self.u_bad)
        hist[str(int(self.global_steps))] = dict(cr["scale"], time=time.time())
        try:
            _atomic_json(self.scale_path, hist)
        except OSError as e:
            logger.warning("diag2: scale state not written: %s", e)
        at = {self._row_i[k]: b for b, k in enumerate(keys) if k in self._row_i}      # row of the update -> row of this batch
        A, W, MK = torch.zeros_like(m), torch.zeros_like(m), torch.zeros_like(m)
        on = [(at[i], cr["A"][q], rows[i]["cell"]) for q, i in enumerate(paid) if i in at and abs(cr["A"][q]) > EPS]
        Z_on = max(1.0, float(sum(float(Ltok[b]) for b, _, _ in on)))
        anc = [i for i in self._d2["anchors"] if i in at]
        Z_anc = defaultdict(float)
        for i in anc:
            Z_anc[rows[i]["anchor_fam"]] += float(Ltok[at[i]])
        for b, a, c in on:
            A[b] = m[b] * (a / Z_on)
            W[b] = m[b] * (self.beta_kl / Z_on)
            MK[b] = -m[b] * MARK[c]
        for i in anc:
            f = rows[i]["anchor_fam"]
            W[at[i]] = m[at[i]] * (self.beta_anc / max(1.0, Z_anc[f]))
            MK[at[i]] = m[at[i]] * TERMS[f]
        out = TensorDict({"advantages": response_to_nested((A * N).float(), nested_mask), "returns": response_to_nested((A * N).float(), nested_mask),
                          "rollout_is_weights": response_to_nested((W * N).float(), nested_mask), "sgo_b": response_to_nested(MK.float(), nested_mask),
                          "sgo_stopw": response_to_nested(torch.zeros_like(m).float(), nested_mask)}, batch_size=len(keys))
        put = tq.kv_batch_put(keys=keys, partition_id=pid, fields=out)
        try:
            self._records(cr, {"N": N, "Z_on": Z_on, "Z_anc": dict(Z_anc), "rows_on": len(on)}, metrics)
        except Exception:                                   # noqa: BLE001  a record must never stop the step
            logger.exception("diag2: records failed")
        self._progress(cr, metrics)                          # the think stop reads it: a failure here ends the trainer
        try:
            self._anchor_texts(anc, at, m, resp, keys)
        except Exception:                                   # noqa: BLE001
            logger.exception("diag2: anchor texts failed")
        fields = list(put.fields) if getattr(put, "fields", None) is not None else None
        return KVBatchMeta(partition_id=pid, keys=keys, tags=list(batch.tags), fields=fields, extra_info=dict(getattr(batch, "extra_info", None) or {}))

    # ── records ───────────────────────────────────────────────────────────────────────────────────────────────────
    def _progress(self, cr: dict, metrics: dict) -> None:
        rows, paid = self._d2["rows"], self._d2["paid"]
        rate, n_bud, n_all, cells = self._gpk_rate
        by = {c: [cr["vhat"][q] for q, i in enumerate(paid) if rows[i]["cell"] == c and cr["vhat"][q] is not None] for c in CELLS}
        means = {c: float(np.mean(v)) for c, v in by.items() if v}
        rec = {"time": time.time(), "mode": MODE, "step": int(self.global_steps), "progress": float(np.mean(list(means.values()))) if means else None, "by_cell": means,
               "think_budget": rate, "think_budget_n": [n_bud, n_all], "think_budget_by_cell": {k: [v[0], v[1], v[0] / v[1]] for k, v in sorted(cells.items())}}
        with open(os.path.join(self.dopt_run, "progress.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        metrics["dopt/progress_fixed"] = rec["progress"] if rec["progress"] is not None else float("nan")
        metrics["gpk/think_budget_all"] = rate

    def _records(self, cr: dict, Z: dict, metrics: dict) -> None:
        rows, paid, step, meta = self._d2["rows"], self._d2["paid"], int(self.global_steps), self.train_dataset.meta
        mean = lambda v: float(np.mean(v)) if len(v) else None                                 # noqa: E731
        cells, lines = {}, []
        for q, i in enumerate(paid):
            r, mt = rows[i], meta.get(rows[i]["prefix_id"]) or {}
            lines.append({"step": step, "uid": r["uid"], "sess": int(r["sess"]), "prefix_id": r["prefix_id"], "cell": r["cell"], **mt, "kind": r["kind"], "think": r["think_tokens"],
                          "think_end": r["think_end"], "turns": r["turns"], "later_failed": r["later_failed"], "Gp": r.get("Gp"), "D": r.get("D"), "pv": bool(r.get("pv")),
                          "fin_missing": (r.get("pk") or {}).get("fin_missing"), "feasible_end": r["feasible_end"], "infra": cr["infra"][q], "valid": cr["valid"][q],
                          "a_ret": cr["a_ret"][q], "x": cr["x"][q], "u": cr["u"][q], "A": cr["A"][q], "vhat": cr["vhat"][q], "action": r["action"]})
        for c in CELLS:
            L = [z for z in lines if z["cell"] == c]
            live = [z for z in L if not z["infra"]]
            g = [z for z in cr["groups"] if z["cell"] == c]
            con = [z for z in g if z["contrast"]]
            cells[c] = {"replies": len(L), "infra": len(L) - len(live), "failed_j0": sum(1 for z in live if not z["valid"]), "later_failed": sum(1 for z in L if z["later_failed"]),
                        "budget_j0": sum(1 for z in L if z["think_end"] == "budget"), "G_mean": mean([z["Gp"] for z in live]), "G_pos": mean([z["Gp"] > 0 for z in live]),
                        "D_mean": mean([z["D"] for z in live]), "D_neg": mean([z["D"] < 0 for z in live]), "feasible_end": mean([z["feasible_end"] for z in L]),
                        "groups": len(g), "groups_contrast": len(con), "contrast_groups_with_failed_row": sum(1 for z in con if z["failed"]),
                        "contrast_groups_failed_above_min_valid": sum(1 for z in con if z["failed_above_min_valid"]),
                        "x_abs_mean": mean([abs(z["x"]) for z in live]), "u_abs_mean": mean([abs(z["u"]) for z in live]), "clip": cr["clip"].get(c),
                        "by_n": {str(n): {"replies": len(v), "G_mean": mean([z["Gp"] for z in v]), "G_pos": mean([z["Gp"] > 0 for z in v]), "D_mean": mean([z["D"] for z in v])}
                                 for n in (4, 5, 6, 7) for v in [[z for z in live if z.get("n") == n]] if v},
                        "by_cls": {k: {"replies": len(v), "G_mean": mean([z["Gp"] for z in v]), "G_pos": mean([z["Gp"] > 0 for z in v])}
                                   for k in ("bare", "sheets", "post") for v in [[z for z in live if z.get("cls") == k]] if v and c == CELLS[0]}}
            for k in ("G_mean", "G_pos", "D_mean", "failed_j0", "infra", "groups_contrast", "contrast_groups_failed_above_min_valid"):
                if cells[c][k] is not None:
                    metrics[f"diag2/{k}/{c}"] = float(cells[c][k])
        self._sig = {"step": step, "beta_kl": self.beta_kl, "beta_anc": self.beta_anc, "u_bad": self.u_bad, **Z, "sessions": self._d2["sessions"],
                     "contrast_groups_failed_above_min_valid": sum(v["contrast_groups_failed_above_min_valid"] for v in cells.values()),
                     "scale": {k: cr["scale"][k] for k in ("S_used", "S_after", "ref", "div", "ranges", "seeded")}, "n_contrast": cr["n_contrast"], "cells": cells,
                     "draws": dict(self.train_dataset.prev_draws), "think_budget": self._gpk_rate[0], "think_budget_n": [self._gpk_rate[1], self._gpk_rate[2]]}
        with open(os.path.join(self.dopt_run, "diag2_rows.jsonl"), "a", encoding="utf-8") as f:
            for z in lines:
                f.write(json.dumps(z) + "\n")

    def _anchor_texts(self, anc, at, m, resp, keys) -> None:
        rows = self._d2["rows"]
        with open(os.path.join(self.dopt_run, "anchor_texts", f"step{int(self.global_steps):05d}.jsonl"), "w", encoding="utf-8") as f:
            for i in anc:
                b = at[i]
                ids = [int(t) for t, mm in zip(resp[b].tolist(), m[b].tolist()) if mm > 0]
                f.write(json.dumps({"key": keys[b], "family": rows[i]["anchor_fam"], "prefix_id": rows[i]["prefix_id"], "think_end": rows[i]["think_end"],
                                    "tokens": len(ids), "text": self.tokenizer.decode(ids, skip_special_tokens=False)}) + "\n")

    def _update_actor(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        step, path = int(self.global_steps), os.path.join(self.dopt_run, "kl_terms.jsonl")
        pos = os.path.getsize(path) if os.path.exists(path) else 0
        out = super()._update_actor(batch, metrics)
        try:
            self._sig["kl"] = read_terms(path, pos, step, float(self._sig.get("N") or 1.0))
            for t, v in self._sig["kl"].items():
                metrics[f"diag/kl_{t}"], metrics[f"diag/kl_loss_{t}"] = v["kl_per_token"], v["loss"]
            rec = dict(self._sig, time=time.strftime("%Y-%m-%dT%H:%M:%S"),
                       **{k.split("/")[1]: float(metrics[k]) for k in ("actor/pg_loss", "actor/kl_loss", "actor/loss", "actor/grad_norm", "actor/lr") if k in metrics})
            with open(os.path.join(self.dopt_run, "diag2_updates.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        except Exception:                                   # noqa: BLE001
            logger.exception("diag2: update record failed")
        return out

    # ── kept checkpoints, size of the adapter ─────────────────────────────────────────────────────────────────────
    def _save_checkpoint(self):
        if self._dw_thread is not None:                      # the previous update's reading ends before veRL rotates its folder away
            self._dw_thread.join()
            self._dw_thread = None
        super()._save_checkpoint()
        step = int(self.global_steps)
        src = os.path.join(self.config.trainer.default_local_dir, f"global_step_{step}")
        if step in self.keep_at:
            keep_checkpoint(src, os.path.join(self.dopt_run, "kept", f"global_step_{step}"))
        if os.path.exists(os.path.join(src, "actor", "lora_train_meta.json")):
            self._dw_thread = threading.Thread(target=dw_record, args=(self.dopt_run, src, step, self.keep_at), name="dw_record", daemon=True)
            self._dw_thread.start()


def read_terms(path: str, pos: int, step: int, N: float) -> Dict[str, dict]:
    """kl_terms.jsonl from byte `pos` on, summed over the micro-batches of update `step`."""
    acc = defaultdict(lambda: [0, 0.0, 0.0])
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            f.seek(pos)
            for line in f:
                r = json.loads(line)
                if r.get("update") == step:
                    for t, v in r["terms"].items():
                        acc[t] = [a + b for a, b in zip(acc[t], v)]
    return {t: {"tokens": n, "kl_per_token": s / max(n, 1), "loss": w / (N or 1.0)} for t, (n, s, w) in sorted(acc.items())}


def keep_checkpoint(src: str, dst: str) -> None:
    if os.path.exists(dst):
        return
    n = 0
    for d, _s, fs in os.walk(src):
        t = os.path.join(dst + ".tmp", os.path.relpath(d, src))
        os.makedirs(t, exist_ok=True)
        for x in fs:
            q = os.path.join(t, x)
            if os.path.exists(q):
                os.remove(q)
            os.link(os.path.join(d, x), q)
            n += 1
    os.replace(dst + ".tmp", dst)
    logger.warning("diag2: %s kept (%d files)", os.path.basename(dst), n)


def dw_record(run: str, src: str, step: int, keep_at: List[int]) -> None:
    """<run>/dw.jsonl: |dW_t|^2 and |dW_t|^2 / t of the saved adapter (dW = alpha/r B A, all modules); at a kept step also the cosines of the steps between
    kept checkpoints, dW_a and dW_b - dW_a."""
    try:
        t0 = time.time()
        X = sampler_lora.ref_from_ckpt(os.path.join(src, "actor"))
        q = inner(X, X)
        rec = {"step": step, "modules": len(X), "dW2": q, "dW2_over_t": q / step}
        ks = [k for k in keep_at if k <= step]
        if step in keep_at and len(ks) > 1:
            W = {k: (X if k == step else sampler_lora.ref_from_ckpt(os.path.join(run, "kept", f"global_step_{k}", "actor"))) for k in ks}
            G = {(a, b): inner(W[a], W[b]) for a in ks for b in ks if a <= b}
            g = lambda a, b: 0.0 if 0 in (a, b) else G[(min(a, b), max(a, b))]                 # noqa: E731  dW_0 = 0
            seg = list(zip([0] + ks[:-1], ks))
            dot = lambda s, t: g(s[1], t[1]) - g(s[1], t[0]) - g(s[0], t[1]) + g(s[0], t[0])   # noqa: E731
            rec["cos"] = {f"{s[0]}-{s[1]}|{t[0]}-{t[1]}": dot(s, t) / max((dot(s, s) * dot(t, t)) ** 0.5, 1e-30) for x, s in enumerate(seg) for t in seg[x + 1:]}
        rec["read_s"] = round(time.time() - t0, 1)
        with open(os.path.join(run, "dw.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception:                                       # noqa: BLE001  a record must never stop the run
        logger.exception("diag2: adapter size of update %s not read", step)


# ── entry point: TaskRunnerV1 body running Diag2TrainerSync ──
@ray.remote
class Diag2TaskRunner:
    def __init__(self):
        self.config = None
        self.trainer = None
        self.agent_loop_manager = None

    def init_agent_loop_manager(self):
        from verl.trainer.ppo.v1 import AgentLoopManagerTQ
        from dopt_rl.pool_diag2 import BLOCKS

        class Diag2LoopManager(AgentLoopManagerTQ):
            def generate_sequences(self, prompts):
                """AgentLoopManagerTQ.generate_sequences with the update's items split by BLOCKS."""
                if len(prompts) != sum(BLOCKS) or len(self.agent_loop_workers) != len(BLOCKS):
                    raise RuntimeError(f"diag2: {len(prompts)} items for {len(self.agent_loop_workers)} workers, blocks {BLOCKS}")
                ray.get([w.generate_sequences.remote(c) for w, c in zip(self.agent_loop_workers, prompts.split(BLOCKS), strict=True)])

        self.agent_loop_manager = Diag2LoopManager.create(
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
        assert config.trainer.v1.trainer_mode == "sync", "diag2 runs the V1 sync path"
        config.transfer_queue.enable = True
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)
        self.config = config
        tq.init(config.transfer_queue)
        succeeded = False
        try:
            self.trainer = Diag2TrainerSync(config=config)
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
    """python -m dopt_rl.trainer_diag2 --config-path=<impl>/configs --config-name=b1_9b_diag2_t4_unpin [overrides]"""
    import dopt_rl.adv      # noqa: F401
    from verl.trainer.main_ppo import run_ppo
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import validate_config
    from verl.utils.device import auto_set_device
    auto_set_device(config)
    validate_config(config=config, use_reference_policy=need_reference_policy(config),
                    use_critic=need_critic(config))
    OmegaConf.resolve(config)
    run_ppo(config, task_runner_class=Diag2TaskRunner)


if __name__ == "__main__":
    main()
