"""B1 trainer: the V1 sync trainer with the dopt_b1 advantage (design_v2.md sections 5-7) and the
prespecified P7 fallback (section 9), plus the TaskRunner and hydra entry point.

Scope: method and data only.

r3 (12-07 15:35): dopt.adv_version c4 (adv.py c4 block) = estimator c on j = 0 rows only, small cells up-weighted
after the clip (cap 3, S floor 0.05), and with no S yet the first update divides by its own ranges (_group_stats).
r3h (12-07 16:50): dopt.adv_version h (adv.py h block) = estimator c on j = 0 rows only, scale-down only (no up-weight),
the j = 0 return = the undiscounted continuation return (algorithm.gamma 1.0), ranges from j = 0 rows (12 rows), the
first update self-seeded as in c4. Loss aggregation token-mean (configs/b1_9b.yaml): the |A| <= 1e-12 filter below then
also sets the denominator, which is the response tokens of the rows that are trained (j >= 1 rows and zero-advantage
j = 0 rows are removed before any model pass; padding rows have response_mask 0, verl padding_utils.py:102).
cap2 (12-08 21:35): impl_cap1's trainer.py (= impl_r2's) replaced by this file = impl_r3h's with two additions in
__init__ / _group_stats: dopt.gamma_cells (per-cell discount; h accepts algorithm.gamma .95 when it is set) and
dopt.adv_reseed_cells (the carried S of each listed cell replaced once by its own j = 0 range, adv.py AdvScale.reseed),
plus the metrics dopt/adv_ref, dopt/adv_reseeded/<cell>, dopt/adv_reseed_pending. Loss aggregation is set by the
config (cap2: cap1's seq-mean-token-mean).
cap4 (12-09, analysis/b27_eval_20261207/PLAN_cap4_20261209.md): dopt.adv_version v (adv.py v block): h at j = 0, plus the j = 1
rows of dopt.value_cells credited with R_1 - S_fit,cell x V(x_1), centred on the siblings present at j = 1 (a singleton keeps
its residual); V = the training-only value model dopt.value_model_path (dopt_rl/value.py GBDT, fitted once by
scripts/fit_value.py), scored here on the pre-reply inputs the harness logs per row (value_features), never shown to the
actor. S_ref and the divisors over the drawn cells (data.dopt_cell_counts). _row_table carries r_raw, c_abs and the inputs.
Progress record: tag gpg_cap4, per fixed-pool session of dopt.progress_cells sum of w(c_abs) x r_raw over the S frozen at the
cell's re-seed, call-bin strata, then cells (PLAN (5)).

Launch (one Orchard node, 4 H100; scripts/b1_stage.sh sets the environment):
  python -m dopt_rl.trainer --config-path=<impl>/configs --config-name=b1 [dopt.mode=gpg|pair ...]

Why a subclass: the V1 trainer computes advantages in PPOTrainer._compute_advantage
(verl/trainer/ppo/v1/trainer_base.py:1744-1803), fetching only uid / response_mask / rm_scores /
log-prob fields and passing non_tensor_batch to an estimator only for GDPO
(verl/trainer/ppo/ray_trainer.py:248-263); V1 also broadcasts the final output's score to the whole
session (agent_loop_tq.py:177-180). The per-call fields therefore ride in extra_fields["dopt"] and
this subclass reads them back from TransferQueue.

GPG mode (dopt.mode=gpg, design_v2 sections 0-8)
  _balance_batch      step 3 of _step_once (trainer_base.py:563-613), before any model pass:
                      compute dopt_b1 advantages from rewards alone, feed group statistics and finished
                      sessions to the prefix sampler, keep update 1's branch rows for the fallback
                      (section 9.1), drop rows with |A| <= 1e-12 (exact under gpg: seq-mean-token-mean
                      divides every row by the constant global_batch_size = ppo_mini_batch_size x n),
                      then let the stock method pad and balance. If no row is left, one row is kept so
                      the pipeline stays valid and the optimizer step is skipped (a zero-gradient Adam
                      step would still move the weights through its moments).
  _compute_advantage  writes the cached advantages as nested tensors (the write path of
                      trainer_base.py:1789-1803). Bypass mode skips rollout correction (1766-1772).
  trigger             at update 1 (section 9.1): rate = 1,440 x solver-return contrast groups / elapsed
                      update minutes (generation through weight sync; the checkpoint write, under a
                      minute, is not counted). At or above 2,000 per day GPG continues: the replicas are
                      put to sleep, update 1's deferred checkpoint is saved, and the weights are synced
                      again. Below it the run writes trigger.json (mode pair) and the sampler state, does
                      not save update 1's GPG step, and ends; scripts/b1_stage.sh then starts pair mode.

Pair mode (dopt.mode=pair, section 9)
  A fresh run from a re-initialised LoRA on the base (adapter 'default', fresh optimiser, lr 1.2e-4); v3 2026-12-03
  reference = veRL's stock adapter-off pass, i.e. the base = the start policy (dopt_rl/ref_adapter.py is unused; formerly via
  actor_rollout_ref.model.external_lib). Round 1 trains on update 1's retained branch rows; later
  rounds generate four siblings per prefix with the same agent loop, reward, pool and sampler.
  Per round: at most one branch pair per prefix draw (pairs.choose_pairs), then for each chunk of at
  most 64 pairs: reference pass (stock adapter-off = base, T = 1) -> detached actor pass (T = 1; the very first
  chunk reuses the reference values, the actor being the re-initialised LoRA, B = 0) -> per-row
  coefficients (pairs.pair_coefficients) -> one optimizer step (gpg, seq-mean-token-mean,
  global_batch_size = pairs in the chunk, mini_batch_size = rows in the chunk, T = 1). Every pass
  gets a fresh KVBatchMeta, so the no_lora_adapter flag of the reference pass never reaches another
  pass (section 9.5 item 3).

The run uses trainer.v1.trainer_mode=sync, so every V1 branch on that string takes the sync path
(ReplayBuffer, trainer_base.py:154; no forced gen_batch_size=1, 732-740; no prompt payload in TQ,
1500-1507; no TQ checkpoint, 1005-1010). DoptTaskRunner uses DoptTrainerSync directly; nothing is
registered under a trainer name ("sync" is taken, trainer_base.py:2004-2018).
"""

from __future__ import annotations

import contextlib
import copy
import json
import logging
import os
import sys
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

from verl.trainer.ppo.padding_utils import upsample_batch_to_divisible_size
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
from verl.utils.debug import marked_timer
from verl.utils.metric import reduce_metrics
from verl.utils.py_functional import rename_dict
from verl.utils.tensordict_utils import list_of_dict_to_tensordict, maybe_fix_3d_position_ids
from verl.workers.utils.padding import response_from_nested, response_to_nested

from dopt_rl import pairs as PR
from dopt_rl.adv import (ADV_TOL, EPS, GAMMA, OMEGA, S_FLOOR, SCALE_MIN_ROWS, SCALE_MIN_ROWS_BRANCH, UP_CAP,
                         AdvScale, cell_weights, dopt_b1_advantages, dopt_b1c_advantages, dopt_b1g_advantages,
                         dopt_b1v_advantages, learning_potential, parse_key, scale_divisors, scale_ref)
from dopt_rl.value import GBDT, feature_matrix

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))
UPDATE_MARK = "update_mark.json"   # 9B overlay: <run>/update_mark.json, written before each update (= dopt_rl/losses.py)


# ───────────────────────────── TransferQueue helpers ─────────────────────────────

def _unwrap(value) -> dict:
    """extra_fields as stored in TransferQueue (unwrap as verl/trainer/ppo/v1/replay_buffer.py:297)."""
    v = getattr(value, "data", value)
    return v if isinstance(v, dict) else {}


def _extra_fields(partition_id: str, keys: List[str]) -> List[dict]:
    if not keys:
        return []
    d = tq.kv_batch_get(keys=keys, partition_id=partition_id, select_fields=["extra_fields"])
    raw = d["extra_fields"]
    # TODO(confirm): the stored form of extra_fields (a NonTensorStack of per-row dicts, as
    #   list_of_dict_to_tensordict builds it, verl/utils/tensordict_utils.py:918-950); both .tolist()
    #   (trainer_base.py _compute_metrics) and iteration (replay_buffer.py:289-297) are handled.
    items = raw.tolist() if hasattr(raw, "tolist") else list(raw)
    return [_unwrap(x) for x in items]


def _row_table(keys: List[str], efs: List[dict]) -> List[dict]:
    out = []
    for k, e in zip(keys, efs):
        uu, s, jj = parse_key(k)
        d = e.get("dopt") or {}
        rei = e.get("reward_extra_info") or {}
        parent, action = PR.branch_decision(d)
        out.append({"key": k, "uid": uu, "sess": s, "j": int(d.get("j", jj)), "c": int(d.get("c", 0)),
                    "r": float(d.get("r", 0.0)), "u": float(d.get("u", 0.0)), "R": float(rei.get("R", 0.0)),
                    "G": float(rei.get("G", 0.0)),
                    "parent": parent, "action": action, "kind": d.get("kind"),
                    "prefix_id": d.get("prefix_id"), "stratum": d.get("stratum"),
                    "family_id": d.get("family_id"), "phase0": d.get("phase0"),
                    "think_end": d.get("think_end"), "cached": d.get("cached"),
                    "prompt_len": d.get("prompt_len"), "session": e.get("dopt_session"),
                    # cap4: unweighted reward, absolute post-call index, pre-reply value inputs (dopt_rl/value.py)
                    "r_raw": float(d.get("r_raw", d.get("r", 0.0)) or 0.0),
                    "c_abs": None if d.get("c_abs") is None else int(d.get("c_abs")),
                    "vf": d.get("value_features")})
    return out


def _write_scalar_adv(partition_id: str, keys: List[str], values: Dict[str, float]) -> KVBatchMeta:
    """advantages = returns = scalar x response_mask, as nested tensors (trainer_base.py:1789-1803).
    Returns kv_batch_put's meta, whose `fields` lists every field now stored for these keys (advantages included)."""
    data = tq.kv_batch_get(keys=keys, partition_id=partition_id, select_fields=["response_mask"])
    nested_mask = data["response_mask"]
    mask = data.to_padded_tensor()["response_mask"].float()
    a = torch.tensor([float(values.get(k, 0.0)) for k in keys], dtype=torch.float32)
    adv = a[:, None] * mask                                  # padding rows (uid pad...) -> 0
    out = TensorDict({"advantages": response_to_nested(adv, nested_mask),
                      "returns": response_to_nested(adv.clone(), nested_mask)}, batch_size=len(keys))
    return tq.kv_batch_put(keys=keys, partition_id=partition_id, fields=out)


def _session_stats(rows: List[dict]) -> Dict[str, dict]:
    """Group statistics from the session returns G and R that V1 copies to every row of a session
    (reward_extra_info, agent_loop_tq.py:177-180), for a batch that holds only branch rows (pair
    mode round 1: update 1's kept j = 0 rows). Summing r over such rows would give each sibling its
    branch call's reward alone. Same signal rule as dopt_b1_advantages: G or R differ above EPS."""
    by: Dict[str, Dict[int, tuple]] = defaultdict(dict)
    for r in rows:
        if not str(r["uid"]).startswith("pad"):
            by[r["uid"]][r["sess"]] = (r["G"], r["R"])
    stats: Dict[str, dict] = {}
    for uu, d in by.items():
        g = np.array([v[0] for v in d.values()])
        rr = np.array([v[1] for v in d.values()])
        sig = len(d) >= 2 and (float(np.abs(g - g.mean()).max()) > EPS or float(np.abs(rr - rr.mean()).max()) > EPS)
        stats[uu] = {"n_sib": len(d), "G_mean": float(g.mean()), "G_std": float(g.std()),
                     "R_mean": float(rr.mean()), "R_std": float(rr.std()), "signal": bool(sig)}
    return stats


def _atomic_json(path: str, obj: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def _atomic_torch(path: str, obj) -> None:
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


# ───────────────────────────────── the trainer ─────────────────────────────────

class DoptTrainerSync(PPOTrainerSync):           # trainer_sync.py:24-44: generate on all GPUs, sleep, train, sync

    def __init__(self, config):
        super().__init__(config)
        d = config.get("dopt", None) or {}
        self.dopt_mode = str(d.get("mode", "gpg"))
        if self.dopt_mode not in ("gpg", "pair"):
            raise ValueError(f"dopt.mode must be gpg or pair, got {self.dopt_mode!r}")
        self.dopt_run = str(d.get("run_dir"))
        self.fallback_dir = os.path.join(self.dopt_run, "fallback")
        self.trigger_path = os.path.join(self.dopt_run, "trigger.json")
        self.first_batch_path = str(d.get("first_batch") or os.path.join(self.fallback_dir, "update1_branch_rows.pt"))
        self.sampler_path = os.path.join(self.fallback_dir, "sampler_after_update1.pt")
        self.trigger_step = int(d.get("trigger_step", 1))
        self.trigger_line = float(d.get("trigger_line_per_day", 2000.0))
        self.keep_branch_rows = bool(d.get("keep_branch_rows", True))
        self.pair_scale = float(d.get("pair_margin_scale", PR.SCALE))
        self.pair_alpha = float(d.get("pair_nll_weight", PR.ALPHA))
        self.pair_chunk = int(d.get("pairs_per_step", PR.PAIRS_PER_STEP))
        self.pair_temp = float(d.get("pair_temperature", PR.TEMPERATURE))
        self.gamma = float(config.algorithm.get("gamma", GAMMA))
        # 12-04 audit: estimator "c" (reward-to-go, present-sibling baseline, per-cell scale-down; adv.py)
        # r3 (12-07 15:35): estimator "c4" = c on j = 0 rows only, capped up-weight of small cells after the clip,
        # S of the first update = its own ranges (adv.py c4 block)
        # r3h (12-07 16:50): estimator "h" = c on j = 0 rows only, scale-down only, self-seeded (adv.py h block)
        self.adv_version = str(d.get("adv_version", "b1"))
        if self.adv_version not in ("b1", "c", "c4", "h", "v", "g"):
            raise ValueError(f"dopt.adv_version must be b1, c, c4, h, v or g, got {self.adv_version!r}")
        # cap4 (12-09, PLAN_cap4_20261209.md (2)): estimator v = h at j = 0 plus the j = 1 rows of dopt.value_cells against the
        # training-only value model dopt.value_model_path (dopt_rl/value.py; never seen by the actor); S_ref over the drawn cells
        self.value_cells = [str(c_) for c_ in list(d.get("value_cells") or [])]
        self.progress_cells = [str(c_) for c_ in list(d.get("progress_cells") or [])]
        cc_ = dict(config.data.get("dopt_cell_counts") or {})
        self.active_cells = sorted({str(k_).partition("#")[0] for k_ in cc_})
        self.value_model = None
        if self.adv_version == "v" and self.value_cells:
            vp_ = str(d.get("value_model_path") or "")
            if not vp_ or not os.path.exists(vp_):
                raise RuntimeError(f"dopt.adv_version v with value_cells {self.value_cells} needs dopt.value_model_path, got {vp_!r}")
            self.value_model = GBDT.load(vp_)
            miss_ = [c_ for c_ in self.value_cells if c_ not in self.value_model.S_fit]
            if miss_:
                raise RuntimeError(f"value model {vp_} has no S_fit for {miss_}")
            logger.warning("cap4 value model %s: %d trees, S_fit %s", vp_, len(self.value_model.trees), self.value_model.S_fit)
        # cap2 (12-08 21:35): per-cell discount (dopt.gamma_cells, adv.py cap2 block) and a one-time re-seed of the carried
        # per-cell scale (dopt.adv_reseed_cells). h with algorithm.gamma != 1 is accepted only with gamma_cells set (cap2:
        # T2|improve 1.0, the maintenance cells cap1's .95); r3h's rule otherwise.
        self.gamma_cells = {str(k): float(v) for k, v in dict(d.get("gamma_cells") or {}).items()}
        self.reseed_cells = [str(c) for c in list(d.get("adv_reseed_cells") or [])]
        if self.adv_version == "h" and abs(self.gamma - 1.0) > 1e-12 and not self.gamma_cells:
            raise ValueError(f"dopt.adv_version h takes the undiscounted return: algorithm.gamma must be 1.0, got {self.gamma}")
        self._adv_scale = (AdvScale(os.path.join(self.dopt_run, "adv_scale.json"))
                           if self.adv_version in ("c", "c4", "h", "v", "g") else None)
        # cap4v (stage 64, coordinator 12-09 build order): estimator g = per-decision S_B-weighted reward in S_fit units +
        # alpha x V_F v4 difference (+ the prover term on the session's last decision), GAE lambda dopt.gae_lambda (1.0 since the
        # 6-call amendment 12-10: every reply on its own reward-to-go; .5 before), sibling-centred; lone siblings in alpha_F = 0
        # cells: physical contrast 0 (adv.py zero_cells)
        self._g = None
        self.prover = None
        if self.adv_version == "g":
            self._g_init(d)
        os.makedirs(self.fallback_dir, exist_ok=True)
        self._dopt_adv: Dict[str, float] = {}
        self._dopt_contrast = 0
        self._dopt_skip_update = False
        self._dopt_save_deferred = False
        self._dopt_t0 = time.time()
        self._first_batch_step = False
        self._first_batch_done = False

    # ── trigger bookkeeping ───────────────────────────────────────────────────
    def _read_trigger(self) -> Optional[dict]:
        if not os.path.exists(self.trigger_path):
            return None
        with open(self.trigger_path, encoding="utf-8") as f:
            return json.load(f)

    def _trigger_pending(self) -> bool:
        return (self.dopt_mode == "gpg" and self.global_steps == self.trigger_step
                and not os.path.exists(self.trigger_path))

    def on_init_end(self):
        t = self._read_trigger()
        if self.dopt_mode == "gpg" and t is not None and t.get("mode") == "pair":
            raise RuntimeError(f"{self.trigger_path} chose the pair form: launch with dopt.mode=pair")
        if self.dopt_mode == "pair" and (t is None or t.get("mode") != "pair"):
            raise RuntimeError(f"pair mode needs {self.trigger_path} with mode 'pair'")
        super().on_init_end()                               # weight sync: the first rollout uses the base (fresh LoRA, B = 0)

    def on_step_begin(self):
        super().on_step_begin()
        self._dopt_t0 = time.time()

    def _save_checkpoint(self):
        if self._trigger_pending():
            self._dopt_save_deferred = True                 # decided in on_step_end: a discarded step is not saved
            return
        super()._save_checkpoint()

    def on_step_end(self):
        # 12-03: the trigger is decided BEFORE the weight sync (the sync's few minutes are not in the rate), so a
        # failure in the sync cannot lose update 1, and a run that switches to pair mode skips the sync entirely.
        elapsed_min = (time.time() - self._dopt_t0) / 60.0
        rate = 1440.0 * self._dopt_contrast / max(elapsed_min, 1e-9)
        pend = dict(getattr(self, "_pending_sync_metrics", None) or {})
        pend.update({"dopt/update_minutes": elapsed_min, "dopt/contrast_groups_per_day": rate})
        self._pending_sync_metrics = pend                   # merged into the step's metrics by fit()
        if self._trigger_pending():
            self._decide_trigger(elapsed_min, rate)
            if self.total_training_steps == self.global_steps:
                return                                      # pair mode chosen: the process ends, no sync needed
        super().on_step_end()                               # update_weights (timed by the stock timer)

    def _decide_trigger(self, elapsed_min: float, rate: float):
        mode = "gpg" if rate >= self.trigger_line else "pair"
        rec = {"update": int(self.global_steps), "contrast_groups": int(self._dopt_contrast),
               "elapsed_minutes": round(elapsed_min, 3), "rate_per_day": round(rate, 2),
               "line_per_day": self.trigger_line, "mode": mode,
               "branch_rows": self.first_batch_path if mode == "pair" else None,
               "sampler_state": self.sampler_path if mode == "pair" else None,
               "note": ("update 1's GPG step is discarded; pair mode restarts from a re-initialised LoRA on the base"
                        if mode == "pair" else "GPG continues"),
               "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        logger.warning("B1 trigger: %s", json.dumps(rec))
        if mode == "pair":
            if not os.path.exists(self.first_batch_path):
                raise RuntimeError(f"update 1's branch rows missing at {self.first_batch_path}")
            _atomic_torch(self.sampler_path, self.train_dataset.state_dict())
            _atomic_json(self.trigger_path, rec)            # written last: its presence means the files exist
            self.total_training_steps = self.global_steps   # fit() leaves its loop after this step
            return
        _atomic_json(self.trigger_path, rec)                # before the save: a crash in between redoes update 1
        if self._dopt_save_deferred:
            # Stock fit() saves before on_step_end, while the replicas still sleep from on_sample_end
            # (trainer_base.py:481-488, trainer_sync.py:40-42). Here the weight sync has already run and
            # ended with rollout.resume(tags=["kv_cache"]) (engine_workers.py:877), so vLLM holds ~0.9 x 80 GB
            # per GPU, and FSDPEngine.save_checkpoint loads the fp32 offloaded base to the GPU
            # (transformer_impl.py:886-890). Sleep the replicas, save, then sync again for update 2.
            # Runs once (update 1), after the rate was computed.
            # 12-03: this now runs before the weight sync, with the replicas still asleep (stock condition).
            with marked_timer("save_checkpoint", self.timing_raw, color="green"):
                PPOTrainerSync._save_checkpoint(self)
            self._dopt_save_deferred = False

    # ── cap4v: value model V_F v4, prover hook and estimator g (dopt_vm/credit.py, dopt_vm/prover_hook.py, adv.py g) ──
    def _g_init(self, d):
        from dopt_vm.credit import ValueSet
        from dopt_vm.prover_hook import ProverHook
        self.vf_root = os.path.join(self.dopt_run, "vf")
        self.vf_models0 = str(d.get("value_model_dir") or "")
        self.vf_archive0 = str(d.get("value_archive_dir") or "")
        self.vf_replay = str(d.get("value_replay_dir") or "")
        for k_, p_ in (("value_model_dir", self.vf_models0), ("value_archive_dir", self.vf_archive0),
                       ("value_replay_dir", self.vf_replay)):
            if not p_ or not os.path.isdir(p_):
                raise RuntimeError(f"dopt.adv_version g needs dopt.{k_} (a directory), got {p_!r}")
        self.vf_lam = float(d.get("gae_lambda", 0.5))
        self.vf_extract_workers = int(d.get("value_extract_workers", 16))
        self.vf_refresh_steps = int(d.get("value_refresh_steps", 200))
        self.vf_refresh_threads = int(d.get("value_refresh_threads", 16))
        self.vf_python = os.environ.get("DOPT_PYTHON", "python")             # bundle python: extractor (harness imports)
        self.vf_tpython = str(d.get("value_torch_python") or sys.executable)   # verl python (torch) unless set
        self.vf_pythonpath = os.environ.get("DOPT_B1_PYTHONPATH") or os.environ.get("PYTHONPATH", "")
        self.rollout_root = os.environ.get("DOPT_B1_ROLLOUT_DIR", os.path.join(self.dopt_run, "rollouts_gpg"))
        os.makedirs(os.path.join(self.vf_root, "models"), exist_ok=True)
        vs0 = ValueSet(self.vf_models0)                    # S_fit and alpha per head are those of the deployed fit
        self.vf_S, self.vf_alpha = dict(vs0.S_fit), dict(vs0.alpha)
        # cap5fv (stage 66, coordinator 12-11): finisher cells (T4 only, r3 section 5 item 1); alpha_F 0 in the finisher improve cells
        self.fin_cells = sorted(str(c) for c in (d.get("finisher_cells") or []))
        self.fin_improve = sorted(c for c in self.fin_cells if c.endswith("|improve"))
        self.fin_raw_w = float(d.get("finisher_raw_weight", 0.20))
        self.fin_rep_beta = float(d.get("finisher_rep_beta", 0.20))
        # t3t4fc (coordinator 12-12 item 2): the payment module (dopt_vm/handoff_fc.py H-FeasClass; cap5fv: dopt_vm/handoff.py)
        # and the improve cells' scale S_fit from train logs (amendment 7: dopt.finisher_S_fit {cell: S}, overrides V_F's)
        self.fin_module = str(d.get("finisher_handoff_module") or "handoff")
        self.fin_S = dict(self.vf_S)
        self.fin_S.update({str(k): float(v) for k, v in dict(d.get("finisher_S_fit") or {}).items()})
        self.fin_value = str(d.get("finisher_value") or "value")
        for c in self.fin_improve:
            self.vf_alpha[c] = 0.0
        self._g_uid_contrast: set = set()
        self._g_unvalued_uids: set = set()
        self._g_fin_gain: Dict[tuple, float] = {}           # (uid, sess) -> sum w dU / S_fit of a valued improve session
        self._vf_refresh_p = None
        logger.warning("cap4v value model %s: S_fit %s alpha %s", self.vf_models0, self.vf_S, self.vf_alpha)
        if self.fin_cells:
            logger.warning("cap5fv finisher cells %s (improve %s), raw weight %.2f, repair beta %.2f, gae lambda %.2f",
                           self.fin_cells, self.fin_improve, self.fin_raw_w, self.fin_rep_beta, self.vf_lam)
        if bool(d.get("prover", True)):
            self.prover = ProverHook.from_config(d, self.dopt_run, self.rollout_root, self.vf_S,
                                                 log=lambda m: logger.warning("%s", m))
            logger.warning("cap4v prover: report %s alpha_mu %s seeds %s cap %.0f s", self.prover.report,
                           self.prover.alpha, self.prover.seeds, self.prover.cap_s)

    def _vf_env(self) -> dict:
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONNOUSERSITE="1")
        if self.vf_pythonpath:
            env["PYTHONPATH"] = self.vf_pythonpath
        return env

    def _vf_models(self, step: int) -> str:
        from dopt_vm.credit import newest_complete
        return newest_complete(os.path.join(self.vf_root, "models"), "step", step, "COMPLETE") or self.vf_models0

    def _g_prepare(self, rows: List[dict], metrics: dict) -> None:
        """Generation is over: the extractor (subprocess) and the prover wait run side by side; then V_F scores the states."""
        import shutil
        import subprocess
        from dopt_vm.credit import ValueSet, newest_complete
        step = int(self.global_steps)
        sdir = os.path.join(self.rollout_root, f"step{step:05d}")
        out = os.path.join(self.vf_root, f"step{step:05d}")
        arch = newest_complete(self.vf_root, "step", step, "extract_report.json") or self.vf_archive0
        tmp = out + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        t0 = time.time()
        log = open(os.path.join(self.vf_root, "extract.log"), "a")
        ex = subprocess.Popen([self.vf_python, "-m", "dopt_vm.extract", "--rl-dir", sdir, "--stage", "cap4v",
                               "--archive", arch, "--out", tmp, "--workers", str(self.vf_extract_workers)],
                              env=self._vf_env(), stdout=log, stderr=subprocess.STDOUT)
        import threading
        t_ex = {}
        w_ex = threading.Thread(target=lambda: (ex.wait(), t_ex.setdefault("t", time.time())), daemon=True)
        w_ex.start()                                        # the extractor's own wall time (it ends before or after the prover wait)
        terms: Dict[tuple, float] = {}
        fin_data: Dict[tuple, dict] = {}
        if self.prover is not None and self.prover.running:
            try:
                terms, fin_data, pm = self.prover.finish(rows)
                metrics.update(pm)
            except Exception:                               # a prover failure leaves the term at 0 for this update
                logger.exception("cap4v prover: finish failed; prover terms 0 this update")
                metrics["prover/failed"] = 1.0
                terms, fin_data = {}, {}                    # cap5fv A11: no finisher entry = unvalued (never dU 0)
        rc = ex.wait()
        w_ex.join()
        log.close()
        t1 = time.time()
        vals, info = {}, {}
        if rc == 0 and os.path.exists(os.path.join(tmp, "extract_report.json")):
            shutil.rmtree(out, ignore_errors=True)
            os.replace(tmp, out)
            mdir = self._vf_models(step)
            vs = ValueSet(mdir)
            vals, info = vs.score(out)
            metrics["vf/models_step"] = float(int(os.path.basename(mdir)[4:]) if os.path.basename(mdir).startswith("step")
                                              else 0)
            self._g_models_used = mdir
        else:
            logger.error("cap4v extract rc %s (%s): V_F terms 0 this update", rc, sdir)
            metrics["vf/extract_failed"] = 1.0
            self._g_models_used = None
        metrics.update({"vf/extract_s": t_ex.get("t", t1) - t0, "vf/prepare_wait_s": t1 - t0, "vf/score_s": time.time() - t1, "vf/arch_from_step":
                        float(int(os.path.basename(arch)[4:]) if os.path.basename(arch).startswith("step") else 0),
                        "vf/logs_scored": float(info.get("logs", 0))})
        self._g = {"terms": terms, "vals": vals, "step": step, "fin": fin_data}

    def _g_refresh(self, metrics: dict) -> None:
        """Background refresh of the eight instances on this update's rows (beside the actor update; CPU)."""
        import subprocess
        if self.vf_refresh_steps <= 0:                      # cap5fv: V_F frozen (value_refresh_steps 0)
            return
        step = int(self.global_steps)
        if not self._g or self._g.get("step") != step or not getattr(self, "_g_models_used", None):
            return
        dst = os.path.join(self.vf_root, "models", f"step{step:05d}")
        if os.path.exists(os.path.join(dst, "COMPLETE")):
            return                                          # a replay of this update: already refreshed
        p = self._vf_refresh_p
        if p is not None and p.poll() is None:
            try:
                p.wait(timeout=600)
            except subprocess.TimeoutExpired:
                p.kill()
                metrics["vf/refresh_killed"] = 1.0
        script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "vf_refresh.sh")
        log = open(os.path.join(self.vf_root, "refresh.log"), "a")
        env = self._vf_env()
        env["OMP_NUM_THREADS"] = str(self.vf_refresh_threads)
        self._vf_refresh_p = subprocess.Popen(
            ["bash", script, self._g_models_used, dst, os.path.join(self.vf_root, f"step{step:05d}"), self.vf_replay,
             self.vf_tpython, str(self.vf_refresh_steps), str(self.vf_refresh_threads)],
            env=env, stdout=log, stderr=subprocess.STDOUT)
        log.close()

    def _g_fin_reward(self, by_s: Dict[tuple, List[int]], base: Dict[tuple, str], rows: List[dict], metrics: dict):
        """cap5fv: the reward term of the finisher cells' rows, per group, from dopt_vm/handoff.py pay_group (the one function the
        trainer and the stage-67 scorer share). Returns ({row index: reward term in S_fit units}, unvalued uids); the finished
        gain sum w dU / S_fit of each session of a valued improve group goes to self._g_fin_gain (progress tag gpg_cap5fv).
        The term replaces stage 4's w r_raw / S_fit on those rows (V_F and prover terms are added as in stage 4). A session
        pay_group returns None for, or with no finisher data at all (finish failed: A11), is unvalued in an improve cell; a
        group with an unvalued session is unvalued whole (A6). A repair-cell session keeps stage 4's term when pay_group
        gives nothing for it (R2 3.5: no bonus, phys_valid kept)."""
        fin_all = (self._g or {}).get("fin") or {}
        fset = set(self.fin_cells)
        groups: Dict[str, List[tuple]] = defaultdict(list)
        for k, idx in by_s.items():
            r0 = rows[idx[0]]
            if f"{r0['family_id']}|{r0['phase0']}" in fset:
                groups[k[0]].append(k)
        out: Dict[int, float] = {}
        unval: set = set()
        n_fail = n_bonus = 0
        self._g_fin_gain = {}
        for uu, ks in groups.items():
            r0 = rows[by_s[ks[0]][0]]
            cell = f"{r0['family_id']}|{r0['phase0']}"
            ents = {k: fin_all.get(k) for k in ks}
            pay = None
            if any(e is not None for e in ents.values()):
                plans = {base.get(k, f"{k[0]}__s{k[1]}"): (e or {}).get("plan") for k, e in ents.items()}
                fin: Dict[str, Optional[dict]] = {}
                for e in ents.values():
                    fin.update((e or {}).get("fin") or {})
                srows = {base.get(k, f"{k[0]}__s{k[1]}"): [rows[i] for i in sorted(by_s[k], key=lambda i: int(rows[i]["j"]))]
                         for k in ks}
                cfg = {"cell": cell, "S_fit": dict(self.fin_S), "raw_weight": self.fin_raw_w, "rep_beta": self.fin_rep_beta,
                       "fin_value": self.fin_value,
                       "valued": {base.get(k, f"{k[0]}__s{k[1]}"): bool((e or {}).get("valued")) for k, e in ents.items()}}
                try:
                    import importlib
                    pay = importlib.import_module("dopt_vm." + self.fin_module).pay_group(plans, fin, srows, cfg)
                except Exception:                           # the group is then unvalued (improve) / stage 4 (repair)
                    logger.exception("cap5fv pay_group failed for %s (%s)", uu, cell)
                    n_fail += 1
                    pay = None
            gains: Dict[tuple, float] = {}
            for k in ks:
                p = (pay or {}).get(base.get(k, f"{k[0]}__s{k[1]}"))
                idx = sorted(by_s[k], key=lambda i: int(rows[i]["j"]))
                rew = (p or {}).get("rew")
                if rew is None or len(rew) != len(idx):
                    if cell in self.fin_improve:
                        unval.add(uu)
                    continue
                for q, i in enumerate(idx):
                    out[i] = float(rew[q])
                if p.get("gain") is not None:
                    gains[k] = float(p["gain"])
                if p.get("bonus"):
                    n_bonus += 1
            if uu not in unval:                             # progress (gpg_cap5fv) reads valued groups only (A6)
                self._g_fin_gain.update(gains)
        metrics.update({"fin/pay_failed_groups": float(n_fail), "fin/unvalued_groups": float(len(unval)),
                        "fin/finisher_groups": float(len(groups)), "fin/repair_bonus_sessions": float(n_bonus)})
        return out, unval

    def _g_delta(self, rows: List[dict], metrics: dict):
        """delta per row in S_fit units of the session's head (estimator g); V terms 0 for a session the extractor did not
        cover exactly (counted), prover term on the session's last decision. cap5fv: returns (delta, phys_valid); the
        finisher cells' reward term from _g_fin_reward, phys_valid False on every row of an unvalued finisher improve group."""
        g = self._g or {}
        vals, terms = g.get("vals") or {}, g.get("terms") or {}
        by_s: Dict[tuple, List[int]] = defaultdict(list)
        base: Dict[tuple, str] = {}
        for i, r in enumerate(rows):
            if str(r["uid"]).startswith("pad"):
                continue
            k = (str(r["uid"]), int(r["sess"]))
            by_s[k].append(i)
            if r.get("session") and r["session"].get("log"):
                base[k] = os.path.basename(r["session"]["log"])
        delta = np.zeros(len(rows), dtype=np.float64)
        pv = np.ones(len(rows), dtype=bool)
        fin_rew, unval = self._g_fin_reward(by_s, base, rows, metrics) if self.fin_cells else ({}, set())
        self._g_unvalued_uids = set(unval)
        for i, r in enumerate(rows):
            if str(r["uid"]) in unval:
                pv[i] = False
        n_v, n_nov, n_mis = 0, 0, 0
        parts = defaultdict(lambda: [0.0, 0.0, 0.0, 0])      # cell -> |reward|, |V term|, |prover term|, rows
        for k, idx in by_s.items():
            idx = sorted(idx, key=lambda i: int(rows[i]["j"]))
            r0 = rows[idx[0]]
            cell = f"{r0['family_id']}|{r0['phase0']}"
            S = float(self.vf_S.get(cell, 1.0))
            a = float(self.vf_alpha.get(cell, 0.0))
            d = vals.get(base.get(k, f"{k[0]}__s{k[1]}.jsonl"))
            js = [int(rows[i]["j"]) for i in idx]
            ok = (d is not None and js == list(range(len(js))) and sorted(d["V"]) == js
                  and all(d["phase"][j] == r0["phase0"] for j in js)
                  and all(np.isfinite(d["V"][j]) for j in js) and np.isfinite(d["V_end"]))
            if d is not None and not ok:
                n_mis += 1
            n_v += int(ok)
            n_nov += int(not ok)
            for q, i in enumerate(idx):
                r = rows[i]
                w = (0.3 + 0.7 * (41 - int(r["c_abs"])) / 40.0) if r.get("c_abs") is not None else 0.0
                rew = fin_rew[i] if i in fin_rew else w * float(r["r_raw"]) / max(S, 1e-12)
                vt = 0.0
                if ok:
                    j = js[q]
                    vn = d["V"][j + 1] if q + 1 < len(js) else float(d["V_end"])
                    vt = a * (float(vn) - float(d["V"][j]))
                pt = float(terms.get(k, 0.0)) if q == len(idx) - 1 else 0.0
                delta[i] = rew + vt + pt
                pp = parts[cell]
                pp[0] += abs(rew); pp[1] += abs(vt); pp[2] += abs(pt); pp[3] += 1
        metrics.update({"vf/sessions_with_V": float(n_v), "vf/sessions_without_V": float(n_nov),
                        "vf/sessions_mismatch": float(n_mis)})
        for cell, (a_, b_, c_, n_) in parts.items():
            metrics[f"g/abs_reward/{cell}"] = a_ / max(1, n_)
            metrics[f"g/abs_vterm/{cell}"] = b_ / max(1, n_)
            metrics[f"g/abs_prover/{cell}"] = c_ / max(1, n_)
        metrics["fin/rows_unvalued"] = float((~pv).sum())
        return delta, pv

    def _g_advantages(self, rows: List[dict], metrics: dict) -> np.ndarray:
        cells = [f"{r['family_id']}|{r['phase0']}" for r in rows]
        delta, pv = self._g_delta(rows, metrics)
        cols = ([r["uid"] for r in rows], [r["sess"] for r in rows], [r["j"] for r in rows], delta,
                [r["u"] for r in rows], cells)
        zero = sorted(c for c in set(cells) if float(self.vf_alpha.get(c, 0.0)) == 0.0)   # 6-call amendment: alpha_F = 0 cells
        # cap5fv (A5, A11): phys_valid and the u < 0 exclusion in both calls (self-seed and result); lam 1 in every cell
        kw = dict(lam=self.vf_lam, gain=self._adv_scale.gain, min_rows=SCALE_MIN_ROWS_BRANCH, zero_cells=zero,
                  phys_valid=pv, u_excl_cells=self.fin_improve)
        S = self._adv_scale.S
        if not S:                                          # update 1 (adv_scale.json absent): its own j = 0 ranges
            _a, S, _n = dopt_b1g_advantages(*cols, {}, **kw)
            metrics["dopt/adv_self_seeded"] = 1.0
        ref_ = scale_ref(S)
        if ref_ is not None:
            metrics["dopt/adv_ref"] = float(ref_)
        cst: dict = {}
        uid_sig: set = set()
        adv, ranges, counts = dopt_b1g_advantages(*cols, S, stats=cst, uid_contrast=uid_sig, **kw)
        self._g_uid_contrast = uid_sig
        metrics["dopt/adv_gain"] = self._adv_scale.gain
        for k, v in scale_divisors(S).items():
            metrics[f"dopt/adv_div/{k}"] = float(v)
        for k, v in ranges.items():
            metrics[f"dopt/adv_range/{k}"] = float(v)
        for k, v in cst.items():
            metrics[f"dopt/adv_clipfrac/{k}"] = v["clip_all"] / max(1, v["rows"])
            metrics[f"g/abs_a_raw/{k}"] = v["abs_raw"] / max(1, v["rows"])
            metrics[f"g/rows/{k}"] = float(v["rows"])
        by_cell = defaultdict(float)
        for a_, c_ in zip(adv, cells):
            by_cell[c_] += abs(float(a_))
        tot = sum(by_cell.values()) or 1.0
        for k, v in by_cell.items():
            metrics[f"dopt/adv_share/{k}"] = v / tot
        try:
            self._adv_scale.update(int(getattr(self, "global_steps", 0)), ranges)
        except Exception:                                   # the scale record must never stop training
            logger.exception("adv scale: update failed")
        return adv

    # ── shared: group statistics and the sampler feed ─────────────────────────
    def _group_stats(self, rows: List[dict], metrics: dict, observe: bool, session_level: bool = False,
                     progress: bool = False):
        """session_level: the batch holds branch rows only (pair-mode round 1), so the group
        statistics come from the stored session returns (_session_stats); no advantage is computed."""
        if session_level:
            adv, stats = np.zeros(len(rows), dtype=np.float64), _session_stats(rows)
        else:
            adv, stats = dopt_b1_advantages([r["uid"] for r in rows], [r["sess"] for r in rows],
                                            [r["j"] for r in rows], [r["c"] for r in rows],
                                            [r["r"] for r in rows], [r["u"] for r in rows],
                                            gamma=self.gamma, omega=OMEGA)
            if self.adv_version == "g":
                adv = self._g_advantages(rows, metrics)     # cap4v: group statistics keep their definition
            elif self.adv_version in ("c", "c4", "h", "v"):
                # group statistics (signal, sampler feed) keep their definition; only the advantage changes
                cells = [f"{r['family_id']}|{r['phase0']}" for r in rows]
                S = self._adv_scale.S
                c4 = self.adv_version == "c4"
                vv = self.adv_version == "v"
                branch = self.adv_version in ("c4", "h", "v")   # h / v: j = 0 rows give the ranges, scale-down only
                kw = dict(gamma=self.gamma, omega=OMEGA, gain=self._adv_scale.gain, branch_only=branch,
                          up_cap=UP_CAP if c4 else None, floor=S_FLOOR,
                          min_rows=SCALE_MIN_ROWS_BRANCH if branch else SCALE_MIN_ROWS,
                          gamma_cells=self.gamma_cells or None)
                cols = ([r["uid"] for r in rows], [r["sess"] for r in rows], [r["j"] for r in rows],
                        [r["c"] for r in rows], [r["r"] for r in rows], [r["u"] for r in rows], cells)
                if vv:
                    # cap4: b = S_fit,cell x V(x_1) on the j = 1 rows of the value cells (NaN elsewhere: no j = 1 row)
                    base = np.full(len(rows), np.nan, dtype=np.float64)
                    vcs = set(self.value_cells)
                    sel = [i for i, r in enumerate(rows)
                           if r["j"] == 1 and cells[i] in vcs and isinstance(r.get("vf"), dict)]
                    if sel and self.value_model is not None:
                        sf = [self.value_model.S_fit[cells[i]] for i in sel]
                        X = feature_matrix([rows[i]["vf"] for i in sel], [rows[i]["vf"].get("k_left", 0.0) for i in sel],
                                           [rows[i]["vf"].get("d_left", 0.0) for i in sel], sf)
                        pv = self.value_model.predict(X)
                        for q, i in enumerate(sel):
                            base[i] = sf[q] * float(pv[q])
                    n_j1 = sum(1 for i, r in enumerate(rows) if r["j"] == 1 and cells[i] in vcs)
                    metrics["dopt/v_j1_rows"] = float(n_j1)
                    metrics["dopt/v_j1_with_baseline"] = float(len(sel))
                    if sel:
                        metrics["dopt/v_baseline_mean"] = float(np.nanmean(base[sel]))
                    kv = dict(gamma=self.gamma, omega=OMEGA, gain=self._adv_scale.gain, min_rows=SCALE_MIN_ROWS_BRANCH,
                              gamma_cells=self.gamma_cells or None)

                    def _est(S_, stats=None):
                        return dopt_b1v_advantages(*cols, S_, base, self.value_cells, self.active_cells, stats=stats, **kv)
                else:
                    def _est(S_, stats=None):
                        return dopt_b1c_advantages(*cols, S_, stats=stats, **kw)
                if branch and not S:
                    # r3 / r3h: no seed file S; the first update divides by its own j = 0 ranges (the ranges do not
                    # depend on S), then AdvScale.update below stores them as S (EMA start: S = ranges)
                    _a, S, _n = _est({})
                    metrics["dopt/adv_self_seeded"] = 1.0
                pend = [c_ for c_ in self.reseed_cells if c_ not in self._adv_scale.reseeded]
                if branch and pend:
                    # cap2: the carried S of a listed cell is replaced once by its own j = 0 range (pooled over updates
                    # until min_rows values; adv.py AdvScale.reseed); the values do not depend on S
                    st0: dict = {}
                    dopt_b1c_advantages(*cols, {}, stats=st0, **kw)
                    try:
                        new = self._adv_scale.reseed(int(getattr(self, "global_steps", 0)),
                                                     {c_: st0[c_]["ret_vals"] for c_ in pend if c_ in st0},
                                                     kw["min_rows"])
                    except Exception:                       # the scale record must never stop training
                        logger.exception("adv scale: reseed failed")
                        new = {}
                    for c_, v_ in new.items():
                        metrics[f"dopt/adv_reseeded/{c_}"] = float(v_)
                    S = self._adv_scale.S
                metrics["dopt/adv_reseed_pending"] = float(sum(1 for c_ in self.reseed_cells
                                                               if c_ not in self._adv_scale.reseeded))
                S_act = ({k_: v_ for k_, v_ in S.items() if k_ in set(self.active_cells)} if vv and self.active_cells
                         else S)                            # cap4: S_ref and the divisors over the drawn cells only
                ref_ = scale_ref(S_act)
                if ref_ is not None:
                    metrics["dopt/adv_ref"] = float(ref_)
                cst: dict = {}
                adv, ranges, counts = _est(S, cst)
                metrics["dopt/adv_gain"] = self._adv_scale.gain
                if c4:
                    div_, mult_, ref_ = cell_weights(S)
                    for k, v in mult_.items():
                        metrics[f"dopt/adv_mult/{k}"] = float(v)
                else:
                    div_ = scale_divisors(S_act)
                if branch:
                    for k, v in cst.items():
                        metrics[f"dopt/adv_clipfrac/{k}"] = v["clip_rows"] / max(1, v["contrast_rows"])
                        if "j1_rows" in v:                  # cap4: j = 1 rows of the value cells
                            metrics[f"dopt/v_j1_rows/{k}"] = float(v["j1_rows"])
                            metrics[f"dopt/v_j1_clipfrac/{k}"] = v["j1_clip_rows"] / max(1, v["j1_rows"])
                            metrics[f"dopt/v_j1_singletons/{k}"] = float(v["j1_singletons"])
                            metrics[f"dopt/v_j1_abs_e/{k}"] = v["j1_abs_e"] / max(1, v["j1_rows"])
                for k, v in div_.items():
                    metrics[f"dopt/adv_div/{k}"] = float(v)
                for k, v in ranges.items():
                    metrics[f"dopt/adv_range/{k}"] = float(v)
                by_cell = defaultdict(float)
                for a_, c_ in zip(adv, cells):
                    by_cell[c_] += abs(float(a_))
                tot = sum(by_cell.values()) or 1.0
                for k, v in by_cell.items():
                    metrics[f"dopt/adv_share/{k}"] = v / tot
                try:
                    self._adv_scale.update(int(getattr(self, "global_steps", 0)), ranges)
                except Exception:                           # the scale record must never stop training
                    logger.exception("adv scale: update failed")
        groups: Dict[str, dict] = {}
        for r in rows:
            uu = r["uid"]
            if uu in stats and uu not in groups and r["prefix_id"] is not None:
                groups[uu] = {"prefix_id": r["prefix_id"], "stratum": r["stratum"], "family_id": r["family_id"],
                              "phase0": r["phase0"], "value": learning_potential(stats[uu]),
                              "signal": bool(stats[uu]["signal"])}
        if self.adv_version == "g" and getattr(self, "fin_cells", None) and not session_level:
            # cap5fv (A6): a finisher-cell group's sampler signal is contrast in the trained advantage (valid rows at j = 0);
            # an unvalued group (cap hit, missing finish) is passed with signal True and its value as defined above, so a
            # missing finish never retires its prefix
            fset = set(self.fin_cells)
            for uu, gg in groups.items():
                if f"{gg['family_id']}|{gg['phase0']}" not in fset:
                    continue
                if uu in self._g_unvalued_uids:
                    gg["signal"] = True
                else:
                    gg["signal"] = uu in self._g_uid_contrast
                    gg["value"] = float(gg["signal"])
        sessions = [r["session"] for r in rows if r["session"]]
        ds = getattr(self, "train_dataset", None)           # trainer_base.py _init_dataloader
        if observe and ds is not None and hasattr(ds, "observe"):
            ds.observe(list(groups.values()), sessions)     # dataloader_num_workers=0: same process
        fam, ph = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
        for g in groups.values():
            fam[g["family_id"]][0] += 1
            fam[g["family_id"]][1] += int(g["signal"])
            ph[g["phase0"]][0] += 1
            ph[g["phase0"]][1] += int(g["signal"])
        n_sig = sum(int(g["signal"]) for g in groups.values())
        ends = defaultdict(int)
        for r in rows:
            ends[str(r["think_end"])] += 1
        cached = [float(r["cached"]) for r in rows if r["cached"] is not None]
        plen = [float(r["prompt_len"]) for r in rows if r["prompt_len"] is not None]
        metrics.update({
            "dopt/rows_total": len(rows), "dopt/groups": len(groups), "dopt/groups_with_signal": n_sig,
            "dopt/signal_frac": n_sig / max(1, len(groups)),
            "dopt/r_mean": float(np.mean([r["r"] for r in rows])) if rows else 0.0,
            "dopt/invalid_frac": float(np.mean([r["u"] < 0 for r in rows])) if rows else 0.0,
            "dopt/prompt_len_mean": float(np.mean(plen)) if plen else 0.0,
            "dopt/cached_tokens_mean": float(np.mean(cached)) if cached else 0.0,
            "dopt/learner_prefixes_offered": float(sum(1 for s in sessions if s.get("end_fit"))),
            **{f"dopt/think_end/{k}": v / max(1, len(rows)) for k, v in ends.items()},
            **{f"dopt/signal_frac/{f}": v[1] / max(1, v[0]) for f, v in fam.items()},
            **{f"dopt/signal_frac/{p}": v[1] / max(1, v[0]) for p, v in ph.items()},
        })
        if ds is not None and hasattr(ds, "stats"):
            metrics.update(ds.stats())
        if observe or progress:
            self._dopt_progress(rows, ds, metrics)
        return adv, stats, groups, n_sig

    # ── v3 (owner 12-03, "如果一直有提升就不要停"): training-progress record for the stop rule ──
    def _dopt_progress(self, rows: List[dict], ds, metrics: dict):
        """One line per training batch in $DOPT_B1_RUN/progress.jsonl. The progress value is the mean per-call
        reward on rows that continue a FIXED pool prefix (source initial or base, never learner states, whose mix
        drifts), averaged first within each stratum (family|phase|call bin) and then over strata, so a shift in
        the sampler's arm mix does not move it. Read by scripts/b1_stage.sh (stop rule); never used for training."""
        try:
            src = {}
            if ds is not None and hasattr(ds, "entries") and hasattr(ds, "by_id"):
                for r in rows:
                    pid = r.get("prefix_id")
                    if pid is not None and pid not in src and pid in ds.by_id:
                        src[pid] = ds.entries[ds.by_id[pid]].get("source")
            by_st, by_fam = defaultdict(list), defaultdict(list)
            for r in rows:
                if src.get(r.get("prefix_id")) in ("initial", "base"):
                    by_st[r["stratum"]].append(float(r["r"]))
            st_means = {k: float(np.mean(v)) for k, v in by_st.items() if len(v) >= 4}
            for k, v in st_means.items():
                by_fam[k.split("|")[0]].append(v)
            # mix1 (12-04): batches drawn by the fixed/learner allocation carry their own tag, so the stop rule
            # reads them apart from the first updates (dopt_rl/pool.py _mix_init)
            tag = self.dopt_mode + ("_mix1" if self.dopt_mode == "gpg" and getattr(ds, "mix_version", 0) else "")
            if self.dopt_mode == "gpg" and getattr(self, "adv_version", "b1") in ("c", "c4", "h"):
                tag += "_adv" + self.adv_version            # the stop rule counts this estimator's updates apart
            rec = {"time": time.time(), "mode": tag, "step": int(getattr(self, "global_steps", 0)),
                   "rows": len(rows), "fixed_rows": int(sum(len(v) for v in by_st.values())),
                   "progress": float(np.mean(list(st_means.values()))) if st_means else None,
                   "by_family": {f: float(np.mean(v)) for f, v in by_fam.items()},
                   "strata": len(st_means)}
            if self.dopt_mode == "gpg" and getattr(self, "adv_version", "b1") == "v" and self.progress_cells:
                # cap4 (PLAN_cap4_20261209.md (5)): per fixed-pool session of a progress cell, sum over its decisions of
                # w(c_abs) x r_raw (w(c) = .3 + .7 (41 - c) / 40; unweighted r_raw, so T2 recovered is weighted once; gains
                # after an invalid first reply included), divided by the cell's S frozen at its re-seed; mean over the
                # sessions of a call-bin stratum, then over the cell's strata, then with equal weight over the cells
                pc = set(self.progress_cells)
                sess_v: Dict[tuple, float] = defaultdict(float)
                sess_st: Dict[tuple, tuple] = {}
                for r in rows:
                    cl = f"{r['family_id']}|{r['phase0']}"
                    if cl not in pc or src.get(r.get("prefix_id")) not in ("initial", "base"):
                        continue
                    k_ = (r["uid"], r["sess"])
                    sess_st[k_] = (cl, r["stratum"])
                    if r.get("c_abs") is not None and r.get("r_raw"):
                        sess_v[k_] += (0.3 + 0.7 * (41 - int(r["c_abs"])) / 40.0) * float(r["r_raw"])
                unit = {}
                for cl in pc:
                    fz = self._adv_scale.frozen(cl) if self._adv_scale is not None else None
                    unit[cl] = fz if fz else float(self._adv_scale.S.get(cl, 1.0) if self._adv_scale is not None else 1.0)
                per_st: Dict[tuple, List[float]] = defaultdict(list)
                for k_, (cl, st_) in sess_st.items():
                    per_st[(cl, st_)].append(sess_v.get(k_, 0.0) / max(unit[cl], 1e-12))
                per_cell: Dict[str, List[float]] = defaultdict(list)
                for (cl, st_), v in per_st.items():
                    per_cell[cl].append(float(np.mean(v)))
                cell_means = {cl: float(np.mean(v)) for cl, v in per_cell.items()}
                rec.update({"mode": "gpg_cap4", "progress": float(np.mean(list(cell_means.values()))) if cell_means else None,
                            "by_cell": cell_means, "units": unit, "sessions": len(sess_st), "strata": len(per_st),
                            "progress_old_def": rec["progress"]})
                for cl, v in cell_means.items():
                    metrics[f"dopt/progress_cap4/{cl}"] = v
            if self.dopt_mode == "gpg" and getattr(self, "adv_version", "b1") == "g":
                # cap4v (P3 (B) progress rule, P5's form): per fixed-pool session (pool source initial / base) the sum over its
                # decisions of w(c_abs) x r_raw divided by the cell's S_fit (V_F v4); mean over the sessions of a call-bin
                # stratum, then over the cell's strata, then over the family's cells, then over the families
                sess_v: Dict[tuple, float] = defaultdict(float)
                sess_st: Dict[tuple, tuple] = {}
                for r in rows:
                    if src.get(r.get("prefix_id")) not in ("initial", "base") or str(r["uid"]).startswith("pad"):
                        continue
                    cl = f"{r['family_id']}|{r['phase0']}"
                    k_ = (r["uid"], r["sess"])
                    sess_st[k_] = (cl, r["stratum"])
                    if r.get("c_abs") is not None and r.get("r_raw"):
                        sess_v[k_] += (0.3 + 0.7 * (41 - int(r["c_abs"])) / 40.0) * float(r["r_raw"])
                per_st: Dict[tuple, List[float]] = defaultdict(list)
                for k_, (cl, st_) in sess_st.items():
                    per_st[(cl, st_)].append(sess_v.get(k_, 0.0) / max(float(self.vf_S.get(cl, 1.0)), 1e-12))
                per_cell: Dict[str, List[float]] = defaultdict(list)
                for (cl, st_), v in per_st.items():
                    per_cell[cl].append(float(np.mean(v)))
                cell_means = {cl: float(np.mean(v)) for cl, v in per_cell.items()}
                fam_means: Dict[str, List[float]] = defaultdict(list)
                for cl, v in cell_means.items():
                    fam_means[cl.split("|")[0]].append(v)
                fam_m = {f: float(np.mean(v)) for f, v in fam_means.items()}
                rec.update({"mode": "gpg_cap4v", "progress": float(np.mean(list(fam_m.values()))) if fam_m else None,
                            "by_cell": cell_means, "by_family": fam_m, "units": dict(self.vf_S),
                            "sessions": len(sess_st), "strata": len(per_st), "progress_old_def": rec["progress"]})
                for cl, v in cell_means.items():
                    metrics[f"dopt/progress_cap4v/{cl}"] = v
                if getattr(self, "fin_improve", None):
                    # cap5fv (R2 3.7 on T4|improve only, r3 section 5 item 5; A6, A11): per fixed-pool session of a VALUED
                    # finisher improve group its finished gain sum_t w(c_abs,t) dU_t / S_fit (handoff.pay_group); unvalued
                    # groups are left out (never entered as 0); mean over the sessions of a call-bin stratum, then over strata,
                    # then over the finisher improve cells. Replaces the gpg_cap4v tag (the stop rule reads gpg_cap5fv).
                    gain = getattr(self, "_g_fin_gain", None) or {}
                    fsel = set(self.fin_improve)
                    st5: Dict[tuple, List[float]] = defaultdict(list)
                    seen5 = set()
                    for r in rows:
                        k_ = (str(r["uid"]), int(r["sess"]))
                        cl = f"{r['family_id']}|{r['phase0']}"
                        if k_ in seen5 or cl not in fsel or k_ not in gain \
                                or src.get(r.get("prefix_id")) not in ("initial", "base"):
                            continue
                        seen5.add(k_)
                        st5[(cl, r["stratum"])].append(gain[k_])
                    pc5: Dict[str, List[float]] = defaultdict(list)
                    for (cl, st_), v in st5.items():
                        pc5[cl].append(float(np.mean(v)))
                    cm5 = {cl: float(np.mean(v)) for cl, v in pc5.items()}
                    rec.update({"mode": "gpg_cap5fv", "progress": float(np.mean(list(cm5.values()))) if cm5 else None,
                                "by_cell_cap5fv": cm5, "sessions_cap5fv": len(seen5), "strata_cap5fv": len(st5),
                                "progress_cap4v_def": float(np.mean(list(fam_m.values()))) if fam_m else None})
                    for cl, v in cm5.items():
                        metrics[f"dopt/progress_cap5fv/{cl}"] = v
            metrics["dopt/progress_fixed"] = rec["progress"] if rec["progress"] is not None else float("nan")
            run = os.environ.get("DOPT_B1_RUN")
            if run:
                with open(os.path.join(run, "progress.jsonl"), "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
        except Exception:                                   # the record must never stop training
            logger.exception("dopt progress record failed")

    # ═══════════════════════════════ GPG mode ═══════════════════════════════
    def _balance_batch(self, batch: KVBatchMeta, metrics, logging_prefix="global_seqlen", keep_minibatch=False):
        if self.dopt_mode != "gpg":
            return super()._balance_batch(batch, metrics, logging_prefix=logging_prefix, keep_minibatch=keep_minibatch)
        keys, tags = list(batch.keys), list(batch.tags)
        if not keys:
            raise RuntimeError("no rows in this update: every session returned no decision")
        pid = batch.partition_id
        efs = _extra_fields(pid, keys)
        rows = _row_table(keys, efs)
        if self.adv_version == "g":
            self._g_prepare(rows, metrics)                  # cap4v: prover wait (capped) + extractor + V_F scores
        ds = getattr(self, "train_dataset", None)
        snap = getattr(self, "_cached_sampler_state", None) if getattr(self, "_cached_step", False) else None
        if snap is not None and ds is not None and hasattr(ds, "load_state_dict"):
            # cached replay of a mix1 rollout: the cache holds the sampler state after this rollout's observe()
            # (draw counts, retirements of draws that returned nothing, admissions, RNG), so restore it and do
            # not observe the same rollout a second time
            ds.load_state_dict(snap)
            adv, _stats, _groups, n_sig = self._group_stats(rows, metrics, observe=False, progress=True)
        else:
            adv, _stats, _groups, n_sig = self._group_stats(rows, metrics, observe=True)
        self._cached_sampler_state = None
        if self.adv_version == "g":
            self._g_refresh(metrics)                        # cap4v: V_F refresh on this update, beside the actor update
        self._dopt_adv = {k: float(a) for k, a in zip(keys, adv)}
        self._dopt_contrast = n_sig
        if self._trigger_pending() and self.keep_branch_rows:
            self._retain_branch_rows(pid, keys, tags, rows, metrics)
        if not getattr(self, "_cached_step", False):
            self._save_rollout_cache(pid, keys, tags)       # 12-03: a crash after this point reuses the rollout

        keep = [i for i in range(len(keys)) if abs(adv[i]) > ADV_TOL]
        self._dopt_skip_update = not keep
        if not keep:
            keep = [0]                                      # pipeline stays valid; _update_actor skips the step
        keep_set = set(keep)
        drop = [keys[i] for i in range(len(keys)) if i not in keep_set]
        if drop:
            tq.kv_clear(keys=drop, partition_id=pid)        # same call as trainer_base.py fit() cleanup
        new = KVBatchMeta(partition_id=pid, keys=[keys[i] for i in keep], tags=[tags[i] for i in keep],
                          extra_info=dict(getattr(batch, "extra_info", None) or {}))
        metrics.update({
            "dopt/rows_trained": 0 if self._dopt_skip_update else len(keep),
            "dopt/adv_abs_mean": float(np.mean(np.abs(adv))) if len(adv) else 0.0,
            "dopt/adv_abs_mean_trained": float(np.mean(np.abs(adv[keep]))) if keep else 0.0,
        })
        return super()._balance_batch(new, metrics, logging_prefix=logging_prefix, keep_minibatch=keep_minibatch)

    def _compute_advantage(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        if self.dopt_mode != "gpg":
            raise RuntimeError("pair mode computes its own coefficients (_pair_step_once)")
        put = _write_scalar_adv(batch.partition_id, list(batch.keys), self._dopt_adv)
        # 9B fix (12-06 17:00): the workers read only the fields named in the meta's `fields`
        # (verl/utils/transferqueue_utils.py:309-313). With bypass_mode false the incoming meta is the one
        # kv_batch_put returned in _compute_old_log_prob (trainer_base.py:1667-1669), whose `fields` were fixed before
        # the advantages existed, so update_actor got no "advantages" (KeyError in workers/utils/losses.py:103). The
        # stock _compute_advantage returns kv_batch_put's meta (1799-1801); here the incoming keys, tags and extra_info
        # are kept and only `fields` is taken from this put (every stored field, advantages included). In bypass mode
        # the incoming `fields` is None (all fields), which this list matches.
        fields = list(put.fields) if getattr(put, "fields", None) is not None else None
        return KVBatchMeta(partition_id=batch.partition_id, keys=list(batch.keys), tags=list(batch.tags),
                           fields=fields, extra_info=dict(getattr(batch, "extra_info", None) or {}))

    def _update_actor(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        if self.dopt_mode == "gpg" and self._dopt_skip_update:
            metrics["dopt/update_skipped"] = 1.0
            return batch
        metrics["dopt/update_skipped"] = 0.0
        # 9B overlay (12-05 evening): mark the update boundary for the trainer workers. dopt_rl/losses.py numbers the
        # mini-batches of an update (ppo_kl_mb<i>, clipfrac_mb<i>) and resets to 0 when this value changes; the 27B
        # copy resets only after a 600 s pause between loss calls, which a short 9B rollout need not leave.
        try:
            _atomic_json(os.path.join(self.dopt_run, UPDATE_MARK), {"update": int(self.global_steps), "time": time.time()})
        except OSError as e:                                # a metric must never stop the step
            logger.warning("update mark not written: %s", e)
        return super()._update_actor(batch, metrics)

    def _retain_branch_rows(self, pid: str, keys: List[str], tags: List[dict], rows: List[dict], metrics: dict):
        """Section 9.1: before any row is removed, keep every branch row (j = 0) of update 1 with its
        token ids, masks, group identity, solver action / outcome and R (all in the stored fields), so
        the fallback's first preference batch needs no re-tokenisation and no new generation."""
        idx = [i for i, r in enumerate(rows) if r["j"] == 0 and not r["uid"].startswith("pad")]
        bkeys = [keys[i] for i in idx]
        if not bkeys:
            return
        td = tq.kv_batch_get(keys=bkeys, partition_id=pid)  # every field (as padding_utils.py does for one row)
        # 3-D (M-RoPE) nested position_ids lose their ragged index through pickling; veRL sets it back
        # before indexing fetched data (engine_workers.py:284, 322). No-op for 1-D position ids.
        maybe_fix_3d_position_ids(td)
        full = []
        for n in range(len(bkeys)):
            one = td[n]
            # veRL's own round trip: padding_utils.py:180-201 copies a kv_batch_get row exactly this way
            #   (construct_minimal_padding_template, :88-92) and puts it with list_of_dict_to_tensordict +
            #   kv_batch_put; agent_loop_tq.py:183-235 puts every session's rows (incl. (4, L) position ids)
            #   through the same function. Whatever form `one[f]` has for a non-tensor field, padding_utils
            #   passes that same form on.
            full.append({f: (one[f].clone() if isinstance(one[f], torch.Tensor) else copy.deepcopy(one[f]))
                         for f in one.keys()})
        blob = {"keys": bkeys, "tags": [copy.deepcopy(tags[i]) for i in idx], "rows": full,
                "global_steps": int(self.global_steps), "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
        _atomic_torch(self.first_batch_path, blob)
        metrics["dopt/branch_rows_kept"] = float(len(bkeys))

    # ── rollout cache (12-03): the rollout of the current update, kept on disk until its checkpoint exists ──
    def _rollout_cache_path(self, step: Optional[int] = None) -> str:
        step = int(self.global_steps if step is None else step)
        return os.path.join(self.dopt_run, "rollout_cache", f"{self.dopt_mode}_step{step}.pt")

    def _save_rollout_cache(self, pid: str, keys: List[str], tags: List[dict]) -> None:
        """Every row of this update's rollout with all stored fields (token ids, masks, rollout log-probs,
        rewards, session info), written before any row is dropped. Same copy as _retain_branch_rows."""
        try:
            t0 = time.time()
            td = tq.kv_batch_get(keys=list(keys), partition_id=pid)
            maybe_fix_3d_position_ids(td)
            full = []
            for n in range(len(keys)):
                one = td[n]
                full.append({f: (one[f].clone() if isinstance(one[f], torch.Tensor) else copy.deepcopy(one[f]))
                             for f in one.keys()})
            path = self._rollout_cache_path()
            os.makedirs(os.path.dirname(path), exist_ok=True)
            ds = getattr(self, "train_dataset", None)
            snap = copy.deepcopy(ds.state_dict()) if ds is not None and getattr(ds, "mix_version", 0) else None
            _atomic_torch(path, {"keys": list(keys), "tags": [copy.deepcopy(t) for t in tags], "rows": full,
                                 "sampler_state": snap,
                                 "global_steps": int(self.global_steps), "mode": self.dopt_mode,
                                 "created": time.strftime("%Y-%m-%dT%H:%M:%S")})
            for f in os.listdir(os.path.dirname(path)):     # one update's rollout at a time
                if f != os.path.basename(path) and f.endswith(".pt"):
                    os.remove(os.path.join(os.path.dirname(path), f))
            logger.warning("rollout cache: %d rows -> %s (%.1f s)", len(keys), path, time.time() - t0)
        except Exception:                                   # the cache must never stop training
            logger.exception("rollout cache: save failed")

    def _put_cached_rollout(self) -> KVBatchMeta:
        blob = torch.load(self._rollout_cache_path(), weights_only=False)
        keys, tags, rows = list(blob["keys"]), list(blob["tags"]), list(blob["rows"])
        self._cached_sampler_state = blob.get("sampler_state")
        tq.kv_batch_put(keys=keys, partition_id="train", fields=list_of_dict_to_tensordict(rows), tags=tags)
        logger.warning("rollout cache: reusing %d rows of update %s (created %s); no generation this update",
                       len(keys), blob.get("global_steps"), blob.get("created"))
        return KVBatchMeta(partition_id="train", keys=keys, tags=tags, extra_info={})

    # ═══════════════════════════════ pair mode ═══════════════════════════════
    def _use_first_batch(self) -> bool:
        return (self.dopt_mode == "pair" and not self._first_batch_done and self.global_steps == 1
                and os.path.exists(self.first_batch_path))

    def prepare_step(self) -> dict:
        self._first_batch_step = self._use_first_batch()
        if self._first_batch_step:
            return {}                                       # round 1 trains on update 1's rows: no generation
        self._cached_step = (self.dopt_mode == "gpg" and os.path.exists(self._rollout_cache_path()))
        if self._cached_step:
            return {}                                       # this update's rollout is on disk: no prompt draw
        return super().prepare_step()

    def _step_once(self, metrics: dict, timing_raw: dict, sample_batch_size: int) -> KVBatchMeta:
        if self.dopt_mode == "gpg":
            if self.prover is not None:
                self.prover.start(int(self.global_steps))   # cap4v: prover servers before generation
            if getattr(self, "_cached_step", False):
                stock = self.replay_buffer.sample           # the stock step runs unchanged around the cached batch
                self.replay_buffer.sample = lambda **kw: (self._put_cached_rollout(), {})
                try:
                    return super()._step_once(metrics, timing_raw, sample_batch_size)
                finally:
                    self.replay_buffer.sample = stock
            return super()._step_once(metrics, timing_raw, sample_batch_size)
        return self._pair_step_once(metrics, timing_raw, sample_batch_size)

    def _compute_ref_log_prob(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """cap5fv (stage 66 start 12-11 06:22, rc 7): FSDP2 fixes each parameter group's original and reduce dtype at its
        first forward, from the parameters that require grad at that moment (torch _fsdp_param_group._init_mp_dtypes, run
        once by lazy_init). With bypass_mode the first forward of a worker process is the KL reference pass, which runs
        inside PEFT disable_adapter (requires_grad False on every LoRA weight): every group then records no trainable
        parameter, gradients are reduced in bf16 and assigning them to the fp32 LoRA weights fails in the first backward.
        One adapter-on forward of this batch before the first reference pass of the process makes the first forward see the
        LoRA weights trainable; it writes only `log_probs`, the field the stock reference pass overwrites next. Every
        reference pass itself is the stock one (adapter-off = the start model)."""
        if self.ref_in_actor and not getattr(self, "_fsdp_mp_warm", False):
            t = time.time()
            batch.extra_info.update({"calculate_entropy": False, "compute_loss": False, "no_lora_adapter": False,
                                     "temperature": self.config.actor_rollout_ref.rollout.temperature})
            out = self.actor_rollout_wg.compute_log_prob(batch)
            assert len(out) == len(batch)
            self._fsdp_mp_warm = True
            metrics["timing_s/fsdp_first_forward"] = time.time() - t
            logger.warning("cap5fv: adapter-on first forward before the first KL reference pass (%.1f s)", time.time() - t)
        return super()._compute_ref_log_prob(batch, metrics)

    @contextlib.contextmanager
    def _acc(self, timing_raw: dict, name: str):
        t = time.time()
        try:
            yield
        finally:
            timing_raw[name] = timing_raw.get(name, 0.0) + (time.time() - t)

    def _fresh_meta(self, pid: str, keys: List[str], tags: List[dict], info: dict) -> KVBatchMeta:
        """A new meta per pass (section 9.5 item 3): no flag of an earlier pass can reach this one."""
        return KVBatchMeta(partition_id=pid, keys=list(keys), tags=list(tags), extra_info=dict(info))

    def _pad_to_dp(self, pid: str, keys: List[str], tags: List[dict]):
        role, wg = "actor", self.actor_rollout_wg           # as trainer_base.py _balance_batch
        if role not in wg._dispatch_info:
            wg._dispatch_info[role] = wg._query_dispatch_info(role)
        dp = max(wg._dispatch_info[role]) + 1               # SP 4 on 4 GPUs: dp = 1, no padding
        meta = upsample_batch_to_divisible_size(KVBatchMeta(partition_id=pid, keys=list(keys), tags=list(tags)),
                                                dp, self.tokenizer.eos_token_id)
        return list(meta.keys), list(meta.tags)

    def _put_first_batch(self) -> KVBatchMeta:
        blob = torch.load(self.first_batch_path, weights_only=False)
        keys, tags, rows = list(blob["keys"]), list(blob["tags"]), list(blob["rows"])
        tq.kv_batch_put(keys=keys, partition_id="train", fields=list_of_dict_to_tensordict(rows), tags=tags)
        return KVBatchMeta(partition_id="train", keys=keys, tags=tags)

    def _pair_logprob(self, pid: str, keys: List[str], tags: List[dict], field: str, ref: bool) -> None:
        """Log-probs of every row at T = 1 under 'ref' (no_lora_adapter -> the stock disable_adapter = base)
        or under the current actor; the stock bodies of trainer_base.py:1653-1672 / 1696-1719."""
        meta = self._fresh_meta(pid, keys, tags, {"calculate_entropy": False, "compute_loss": False,
                                                  "temperature": self.pair_temp, "no_lora_adapter": bool(ref)})
        output = self.actor_rollout_wg.compute_log_prob(meta)
        assert len(output) == len(meta)
        data = tq.kv_batch_get(keys=keys, partition_id=pid, select_fields=["log_probs", "response_mask"])
        data[field] = response_from_nested(data.pop("log_probs"), data["response_mask"])
        tq.kv_batch_put(keys=keys, partition_id=pid, fields=data.select(field))

    def _copy_field(self, pid: str, keys: List[str], src: str, dst: str) -> None:
        data = tq.kv_batch_get(keys=keys, partition_id=pid, select_fields=[src])
        data[dst] = data.pop(src)
        tq.kv_batch_put(keys=keys, partition_id=pid, fields=data.select(dst))

    def _pair_advantage(self, pid: str, keys: List[str], chunk: List[dict]) -> dict:
        data = tq.kv_batch_get(keys=keys, partition_id=pid,
                               select_fields=["old_log_probs", "ref_log_prob", "response_mask"])
        pad = data.to_padded_tensor()
        m = pad["response_mask"].double()                    # forced-close ids carry 0: excluded on both sides
        rho = ((pad["old_log_probs"].double() - pad["ref_log_prob"].double()) * m).sum(-1) / m.sum(-1).clamp(min=1.0)
        idx = {k: i for i, k in enumerate(keys)}
        values: Dict[str, float] = {}
        ms, ss, rc, rr = [], [], [], []
        for p in chunk:
            ic, ir = idx[p["chosen"]], idx[p["rejected"]]
            mm, s, a_c, a_r = PR.pair_coefficients(float(rho[ic]), float(rho[ir]), self.pair_scale, self.pair_alpha)
            values[p["chosen"]], values[p["rejected"]] = a_c, a_r
            ms.append(mm)
            ss.append(s)
            rc.append(float(rho[ic]))
            rr.append(float(rho[ir]))
        _write_scalar_adv(pid, keys, values)
        return {"m": ms, "sigma": ss, "rho_c": rc, "rho_r": rr}

    def _pair_update(self, pid: str, keys: List[str], tags: List[dict], n_pairs: int) -> dict:
        """The stock _update_actor body (trainer_base.py:1806-1866) with T = 1, one mini-batch = the whole
        chunk and global_batch_size = pairs in the chunk (read by the loss, verl/workers/utils/losses.py:79)."""
        actor = self.config.actor_rollout_ref.actor
        meta = self._fresh_meta(pid, keys, tags, {
            "calculate_entropy": False, "distillation_use_topk": False, "distillation_only": False,
            "score_centering": False, "global_batch_size": int(n_pairs), "mini_batch_size": len(keys),
            "epochs": 1, "seed": actor.data_loader_seed, "dataloader_kwargs": {"shuffle": False},
            "temperature": self.pair_temp})
        output = self.actor_rollout_wg.update_actor(meta)
        output = rename_dict(output["metrics"], "actor/")
        mfu = output.pop("actor/mfu", None)
        if mfu is not None:
            output["perf/mfu/actor"] = mfu
        return reduce_metrics(output)

    def _pair_step_once(self, metrics: dict, timing_raw: dict, sample_batch_size: int) -> KVBatchMeta:
        pid = "train"
        with marked_timer("gen", timing_raw, color="red"):
            if self._first_batch_step:
                self.on_sample_end()                        # sleep the replicas the initial weight sync woke
                batch = self._put_first_batch()
                observe = False                             # already observed by the GPG run at update 1
            else:
                self.on_sample_begin()
                batch, off_policy_metrics = self.replay_buffer.sample(
                    global_steps=self.global_steps, partition_id=pid, batch_size=sample_batch_size)
                metrics.update(off_policy_metrics)
                self.on_sample_end()
                observe = True
        keys, tags = list(batch.keys), list(batch.tags)
        if not keys:
            raise RuntimeError("no rows in this round: every session returned no decision")
        pid = batch.partition_id
        tag_of = dict(zip(keys, tags))
        rows = _row_table(keys, _extra_fields(pid, keys))
        # round 1 holds update 1's j = 0 rows only: group statistics from the stored session G / R
        _adv, _stats, _groups, _n_sig = self._group_stats(rows, metrics, observe=observe,
                                                          session_level=self._first_batch_step)
        pairs = PR.choose_pairs([r for r in rows if r["j"] == 0 and not r["uid"].startswith("pad")])
        self._dopt_contrast = len(pairs)                    # one contrast group per prefix draw with a pair
        metrics.update({"dopt/pairs": float(len(pairs)), "dopt/first_batch": float(self._first_batch_step),
                        "dopt/pair_dR_mean": float(np.mean([p["dR"] for p in pairs])) if pairs else 0.0})
        in_pairs = {k for p in pairs for k in (p["chosen"], p["rejected"])}
        if not pairs:
            keep = [keys[0]]                                # pipeline stays valid; no optimizer step
            if len(keys) > 1:
                tq.kv_clear(keys=keys[1:], partition_id=pid)
            _write_scalar_adv(pid, keep, {})
            metrics["dopt/update_skipped"] = 1.0
            if self._first_batch_step:
                self._first_batch_done = True
            return KVBatchMeta(partition_id=pid, keys=keep, tags=[tag_of[keep[0]]])
        drop = [k for k in keys if k not in in_pairs]
        if drop:
            tq.kv_clear(keys=drop, partition_id=pid)

        done_keys: List[str] = []
        done_tags: List[dict] = []
        per_chunk: Dict[str, List[float]] = defaultdict(list)
        all_m, all_s, all_c, all_r = [], [], [], []
        for ci, chunk in enumerate(PR.chunks(pairs, self.pair_chunk)):
            ck = [k for p in chunk for k in (p["chosen"], p["rejected"])]
            ck, ct = self._pad_to_dp(pid, ck, [tag_of[k] for k in ck])
            with self._acc(timing_raw, "ref"):
                self._pair_logprob(pid, ck, ct, "ref_log_prob", ref=True)
            if self._first_batch_step and ci == 0:
                self._copy_field(pid, ck, "ref_log_prob", "old_log_probs")   # actor = re-initialised LoRA (B = 0) = base = ref
            else:
                with self._acc(timing_raw, "old_log_prob"):
                    self._pair_logprob(pid, ck, ct, "old_log_probs", ref=False)
            with self._acc(timing_raw, "adv"):
                st = self._pair_advantage(pid, ck, chunk)
            with self._acc(timing_raw, "update_actor"):
                um = self._pair_update(pid, ck, ct, n_pairs=len(chunk))
            for k, v in um.items():
                try:
                    per_chunk[k].append(float(v))
                except (TypeError, ValueError):
                    pass
            all_m += st["m"]
            all_s += st["sigma"]
            all_c += st["rho_c"]
            all_r += st["rho_r"]
            done_keys += ck
            done_tags += ct
        metrics.update({k: float(np.mean(v)) for k, v in per_chunk.items()})
        metrics.update({"dopt/pair_steps": float(len(PR.chunks(pairs, self.pair_chunk))),
                        "dopt/pair_margin_mean": float(np.mean(all_m)), "dopt/pair_sigma_mean": float(np.mean(all_s)),
                        "dopt/pair_rho_chosen_mean": float(np.mean(all_c)),
                        "dopt/pair_rho_rejected_mean": float(np.mean(all_r)),
                        "dopt/update_skipped": 0.0})
        if self._first_batch_step:
            self._first_batch_done = True
        return KVBatchMeta(partition_id=pid, keys=done_keys, tags=done_tags)


# ── entry point: TaskRunnerV1 body (verl/trainer/main_ppo.py:106-167) running DoptTrainerSync ──
@ray.remote
class DoptTaskRunner:
    def __init__(self):
        self.config = None
        self.trainer = None
        self.agent_loop_manager = None

    def init_agent_loop_manager(self):
        from verl.trainer.ppo.v1 import AgentLoopManagerTQ
        self.agent_loop_manager = AgentLoopManagerTQ.create(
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
        assert config.trainer.v1.trainer_mode == "sync", "B1 runs the V1 sync path"
        config.transfer_queue.enable = True
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)
        self.config = config
        tq.init(config.transfer_queue)
        succeeded = False
        try:
            self.trainer = DoptTrainerSync(config=config)   # instead of get_trainer_cls (main_ppo.py:145)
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
    """python -m dopt_rl.trainer --config-path=<impl>/configs --config-name=b1 [overrides]"""
    import dopt_rl.adv      # noqa: F401  registers "dopt_b1" before validation in the driver
    from verl.trainer.main_ppo import run_ppo
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import validate_config
    from verl.utils.device import auto_set_device
    auto_set_device(config)
    validate_config(config=config, use_reference_policy=need_reference_policy(config),
                    use_critic=need_critic(config))               # main_ppo.py main()
    # run_ppo hands ray_init to ray.init through OmegaConf.to_container(resolve=False) (main_ppo.py:75-78):
    # unresolved, runtime_env.env_vars would reach the workers as literal "${oc.env:...}" strings.
    # Every variable is exported in this process (scripts/b1_stage.sh and the bundle's env.sh).
    OmegaConf.resolve(config)
    run_ppo(config, task_runner_class=DoptTaskRunner)             # main_ppo.py run_ppo


if __name__ == "__main__":
    main()
