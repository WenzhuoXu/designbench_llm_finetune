"""cbd1 (12-22, SFT_GEMINI.md 3.4-3.6 with the coordinator gate, amendments 1-8; the ONLY change against impl_mfr1's
trainer.py): dopt.mode "cbd" (_cbd_step_once). One update = 64 on-policy anchor replies (the pool's four "<f>|anchor" units,
16 each: T2pub, T4, T3, T1pub; one reply, no step) + the next 64 contrastive pairs of the plan (dopt.cbd_plan: batches of
pair indices into dopt.cbd_pairs, family-stratified, 1 epoch, batch b at update b + 1, so a resumed run continues at the
next batch). Pair rows are built from the pairs file's token ids (prompt = the exact harness prompt; y+ / y- = think,
close, answer; mask 0 on a forced close) and put into the TransferQueue beside the anchor rows. Both passes run on every
row (reference = adapter off = the merged start, actor = the current adapter, T = 1). Per pair, with span-balanced
weights w_t (1 on a+; |a+| / |z+| on z+; |a+| / |a-| on a-; |a+| / |z-| on z-; masked tokens only),
S = sum_t w_t (log pi_t - log ref_t), m = beta (S+ - S-), Z = sum over the batch's pairs of 2 |a+|, N = the update's
loss-mask tokens:
  advantages_t        = +sigma(-m) beta w_t N / Z on y+, -sigma(-m) beta w_t N / Z on y-  (gradient of the DPO term)
  rollout_is_weights_t = w_t N / Z on y+ (LUFFY term), 0 on y-; N / N_anchor on anchor tokens (KL scale)
then old_log_probs = ref_log_prob = REPLAY_LP on pair rows and one optimizer step (losses.py dopt_cbd). The think stop:
anchor think-budget rate (forced closes at the budget) above dopt.cbd_think_line (.15) on two updates in a row writes
<run>/STOP_REQUEST after that update's checkpoint and ends fit(). progress.jsonl gets one line per update (mode cbd1).

B1 trainer: the V1 sync trainer with the dopt_b1 advantage (design_v2.md sections 5-7) and the
prespecified P7 fallback (section 9), plus the TaskRunner and hydra entry point.

mfr1 (path stage 11, 12-21; STAGE11_GEMINI.md 3.3 D, 3.5 with its "Coordinator gate (12-21)"; dopt.adv_version mfr1; the ONLY
change against impl_cbr1's trainer.py):
  - advantages: adv.dopt_mfr1_advantages (budget-closed groups: model-caused failures stay members at G+ = 0, D = min(0, D);
    unclipped per-cell RMS scale to sigma_ref = the cells' median; trajectory-level DAPO term -sigma_ref x ramp centred over
    the members; T3|improve trained on j <= j_end at w_row = 1 / (j_end + 1)); adv_scale.json holds the RMS EMA;
  - E_c members, admission, injection and the K_T3|improve calibration read the same members (_fcr1_members ->
    adv.mfr1_traj: G+ after the failure override, tau* = turns 0..j_end, admission only for a trajectory without failure);
    every saved tau* carries its mean surprisal ("surp", pool.py's tie-break of the G+-ordered replay draw);
    k_table_mfr1.json;
  - T2pub|anchor rows (dopt.kl_anchor, agent_loop.py) have A = 0 and are kept through the zero-advantage drop (KL term
    only, w_row 1); they stay out of the group statistics, the progress value and the think-budget share;
  - progress.jsonl mode tag gpg_mix1_mfr1.

cbr1 (path stage 10, 12-21; STAGE10_GEMINI.md 3.2 item 3, 3.3 D, 3.5 with the coordinator gate of 12-21; dopt.cbr1 true;
the ONLY change against impl_fcr1d's trainer.py):
  - K of T3|improve: at the first update without <run>/k_table_cbr1.json, p = the share of members (valued first row,
    every trained row valid) of fixed-pool T3|improve starts (not replay starts) with G+ > 0, K = clip(round(1 / p - 1),
    1, 4), written frozen to that file before the update's advantages (impl_exr1b's rule on the cell T3|improve);
  - E_c of T1pub|repair (the j = 0 turn of tau*): admitted when G+(tau*) > 0 and the median member G+ is 0; a replay start
    is retired when at least half of its fresh members cross (G+ > 0) or the median member G+ >= G+(tau*); injection and
    replacement as before. T3|improve keeps the exr1 / fcr1 rules (its tau* holds every turn, dopt.fcr1_all_turns);
  - progress.jsonl mode tag gpg_mix1_cbr1.

fcr1 (path stage 9, 12-20; STAGE9_GEMINI.md 3.3 D, 3.5 with the coordinator's order of 12-20 09:20; dopt.adv_version fcr1):
  - advantages: adv.dopt_fcr1_advantages on flat groups (no trees): max@K_c LOO on G+ plus RLOO on D over the members,
    symmetric per-cell scale clip(A / S_cell * S_ref, +-S_ref), DAPO drop of groups without return contrast (all rows A = 0,
    so they leave the batch), the length term inside active groups centred per depth; every row of a trajectory of a cell
    in dopt.fcr1_all_turns (T1pub|repair) is trained, the first row elsewhere;
  - row weights: w_row = 1 / L_i on the trained rows of an all-turns trajectory (1 elsewhere), rescaled over the update's
    kept rows so that sum(w m) = sum(m), written as w_row x response_mask into the TransferQueue field rollout_is_weights
    (losses.py dopt_gpg_fcr1 applies it to the policy and the KL term);
  - E_c replay (exr1's injection, ratchet and admission) on the flat cells of data.dopt_flat_replay: a member is a
    trajectory (valued first row, every trained row valid); tau* = its trained rows, injected as session 99 of the group
    (no tree fields);
  - progress.jsonl: v_hat of the members' first rows of fixed-pool starts, zero-contrast groups included; mode tag
    gpg_mix1_fcr1.

exr1 (path stage 8, 12-19; STAGE8_GEMINI.md 2.3 D with the coordinator's amendments of 12-19 05:45; dopt.exr1 true):
  experience replay of each tree cell's best own trajectories (ExGRPO arXiv 2510.02245; LUFFY arXiv 2504.14945 form).
  In _balance_batch, after the deferred values are patched and before the advantages (_exr1_step):
  - injection: for a start drawn from E_c (rows carry dopt.rep, pool.py), g_on = max G+ over its valid on-policy leaf
    members (adv.py's member rule: valued first row and every row physically valid); when g_on < G*, the rows of tau*
    (its trunk, then its leaf) are put into TransferQueue under keys <uid>_99_<j> as a fifth trunk b = 4 with one leaf
    l = 0 of the same group (they share the group's baseline in adv.dopt_txr1_advantages), flagged dopt.replay_row,
    with rollout_log_probs = ref_log_prob = losses.REPLAY_LP (the loss takes LUFFY's -pi / (pi + 0.1) * A on them, no
    clip, behaviour probability 1; the KL term is zero on them; no stored behaviour log-prob is used);
  - ratchet: g_on >= G* and the median of the on-policy leaf G+ >= G*: the record is retired; else g_on > G* with the
    best leaf's D = 0: tau* is replaced by that leaf's trajectory;
  - admission: a tree start not drawn from E_c with >= 2 valid leaves: tau* = argmax G+ among its leaves with D = 0
    (ties within 1e-4: the lowest mean surprisal -log pi_rollout over its response tokens; veRL computes no per-token
    entropy in bypass mode); admitted when G* > 0 and G* > the median leaf G+; one record per start prefix (pool.py
    keeps the higher G*). The record holds the rows of tau* (TransferQueue fields with the patched extra_fields) in
    <run>/exr1_replay/<rid>.pt;
  - K of T2pub|improve: at the first update without <run>/k_table_exr1.json, p = the share of valued valid leaves of
    fixed-pool T2pub starts with G+ > 0, K = clip(round(1 / p - 1), 1, 4), written frozen to that file;
  - rows of starts drawn from E_c and injected rows stay out of pool.observe's group statistics and of
    progress.jsonl (mode tag gpg_mix1_exr1); injected rows stay out of the think-budget share.

txr1e (coordinator 12-18 04:30, generation phase): sessions hand back their rows at their last reply; their operator
waits and harness end finish in the background (agent_loop.py, DOPT_TXR1_DEFER=1). _balance_batch runs the reference
pass of every row first, then waits for the values (_patch_deferred), then proceeds as before; _compute_ref_log_prob
reuses that pass for the kept rows. Returns, advantages, drops and draws unchanged.

txr1c (coordinator 12-18 00:00): the tree advantages of adv.py txr1c (segment members, per-depth length baseline,
per-segment turn weights, pkb1's flat group rule); progress mode tag gpg_mix1_txr1c.

txr1 (path stage 7, 12-17; STAGE7_GEMINI.md 2.3 D, 2.5 with PATH.md "Stage 7 (txr1), settled 12-17 23:00"; the ONLY change
against impl_pkb1's trainer.py): dopt.adv_version txr1 = _txr1_advantages (dopt_rl.adv.dopt_txr1_advantages): T1pub tree
rows (agent_loop.py _tree) get the leaf / trunk advantages with turn weights 1/6 / 1/3, T4 / T3 first rows pkb1's estimator;
every trained row the soft overlong length term (adv.txr1_u); the progress value is v_hat of the fresh leaves (T1pub) and
of the sessions' first rows (T4 / T3) of fixed-pool starts (mode tag *_txr1). No experience replay (amendment 1).

pkb1 (path stage 6, 12-17; STAGE6_GEMINI.md): dopt.adv_version pkb1 = _pkb1_advantages: per cell K_c (dopt.pkpo_K),
max@K_c leave-one-out advantage on the session return G+ plus RLOO on D (dopt_rl.adv.dopt_pkb1_advantages), estimator g
scale (EMA .2 of p95 - p5, 12 rows, self-seeded), j = 0 rows only; progress records carry v_hat of the fixed-source rows
(mode tag *_pkb1) and think_budget, the share of the batch's rows that ended at the think budget.

Scope: method and data only.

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

imp1 (path stage 5, 12-16; the ONLY change against rs1k's trainer.py): gamma per cell. data.dopt_cell_gamma
({family: {phase: gamma}}, cell = family_id | phase0 of the row) gives the gamma of a cell's rows; a cell it does not list
takes algorithm.gamma (0.95). _group_stats passes one gamma per row to dopt_b1_advantages (the sampler's group
statistics) and to dopt_b1c_advantages (estimator c's reward-to-go and the per-cell ranges). imp1 sets T1pub|improve to 1
(coordinator 12-16 01:40 item 3); the repair cells keep 0.95.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import logging
import os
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
from dopt_rl.adv import (ADV_TOL, EPS, GAMMA, OMEGA, SCALE_MIN_ROWS_BRANCH, AdvScale, dopt_b1_advantages,
                         dopt_b1c_advantages, dopt_pkb1_advantages, dopt_txr1_advantages, learning_potential, parse_key, scale_divisors,
                         scale_ref)

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))
REPLAY_LP = 1.0e4                  # exr1: = dopt_rl/losses.py REPLAY_LP (marker log-prob of injected rows)
# fcr1d (12-20, infra rule 8): the txr1e reference pass over every row ran before the advantage / DAPO drop (1,681 rows
# for 372 trained in fcr1 update 1, ~780 s); it overlapped only the deferred operator waits, 1.3 s there. Off: the stock
# reference pass runs after the drop on the rows that enter the loss (plus the minimal pad rows), as cached steps did.
REF_EARLY_ALL = False
FSDP_WARM_ROWS = 4                 # fcr1d: rows of the adapter-on first forward (any forward sets FSDP2's dtypes)
REPLAY_SESS = 99                   # exr1: session index of injected rows (<uid>_99_<j>)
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
                    # pkb1: the session's trained return and its valuation record ride on the j = 0 row (agent_loop.py)
                    "Gp": d.get("Gp"), "D": d.get("D"), "pv": d.get("pv"), "cls": d.get("cls"),
                    "c_abs": d.get("c_abs"), "lin": d.get("lin"), "pk": d.get("pk"),
                    # txr1: tree position and the reply's thinking length (length term)
                    "tree": d.get("tree"), "think_tokens": d.get("think_tokens"), "tv": d.get("tv"),
                    # exr1: the E_c record of a replay draw / an injected row of tau*
                    "rep": d.get("rep"), "replay_row": bool(d.get("replay_row")),
                    "kl_anchor": bool(d.get("kl_anchor"))})          # mfr1: T2pub|anchor, KL only
    return out


def _patch_deferred(efs: List[dict], metrics: dict) -> int:
    """txr1e: sessions whose operator waits and harness end ran after their rows were handed back
    (dopt_rl/agent_loop.py _defer_start) carry dopt.defer = the file of their values. Waits for every file, then writes
    into the rows exactly what the synchronous path stamps: the first row's Gp / D / pv (/ tv / pk), the per-row reward
    updates and reward_extra_info (flat sessions), the session record (dopt_session). A finish that failed leaves its
    first row unvalued (pv False) and no session record."""
    paths = {(e.get("dopt") or {}).get("defer") for e in efs} - {None}
    if not paths:
        return 0
    t0 = time.time()
    limit = float(os.environ.get("DOPT_LS_WAIT_S", "3600")) + 900.0
    left = set(paths)
    while left and time.time() - t0 < limit:
        left = {p for p in left if not os.path.exists(p)}
        if left:
            time.sleep(5.0)
    got = {}
    for p in paths:
        try:
            with open(p, encoding="utf-8") as fh:
                got[p] = json.load(fh)
        except Exception as e:                              # noqa: BLE001
            got[p] = {"error": f"no value file: {e!r}"}
    for e in efs:
        d = e.get("dopt") or {}
        p = d.get("defer")
        if not p:
            continue
        res = got[p]
        first = bool((d.get("tree") or {}).get("first")) if d.get("tree") else int(d.get("j", 0)) == 0
        if "d0" not in res:
            if first:
                d.update({"Gp": 0.0, "D": 0.0, "pv": False})
        else:
            if first:
                d.update(res["d0"])
            r_upd = res.get("r") or {}
            if not d.get("tree") and str(int(d.get("j", 0))) in r_upd:
                d["r"] = float(r_upd[str(int(d.get("j", 0)))])
            if "rei" in res:
                e["reward_extra_info"] = dict(res["rei"])
        sr = e.get("dopt_session")
        if isinstance(sr, dict) and sr.get("defer"):
            e["dopt_session"] = res.get("session")
    metrics["txr1/defer_wait_s"] = time.time() - t0
    metrics["txr1/defer_files"] = float(len(paths))
    metrics["txr1/defer_errors"] = float(sum(1 for v in got.values() if "d0" not in v))
    return len(paths)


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
        if self.dopt_mode not in ("gpg", "pair", "cbd"):
            raise ValueError(f"dopt.mode must be gpg, pair or cbd, got {self.dopt_mode!r}")
        if self.dopt_mode == "cbd":                         # cbd1 (module docstring)
            self.cbd_pairs_path = str(d.get("cbd_pairs"))
            self.cbd_plan_path = str(d.get("cbd_plan"))
            self.cbd_beta = float(d.get("cbd_beta"))
            self.cbd_think_line = float(d.get("cbd_think_line", 0.15))
            with open(self.cbd_plan_path, encoding="utf-8") as f:
                self.cbd_plan = json.load(f)
            self.cbd_offsets = []                           # byte offset of every line of the pairs file
            with open(self.cbd_pairs_path, "rb") as f:
                off = 0
                for line in f:
                    self.cbd_offsets.append(off)
                    off += len(line)
            assert max((i for b in self.cbd_plan["batches"] for i in b), default=-1) < len(self.cbd_offsets), \
                "plan indexes past the pairs file"
            self.cbd_rates: List[float] = []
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
        cg = (config.get("data", None) or {}).get("dopt_cell_gamma", None) or {}   # imp1: gamma per cell
        self.cell_gamma = {f"{f}|{p}": float(g) for f, dd in dict(cg).items() for p, g in dict(dd).items()}
        # 12-04 audit: estimator "c" (reward-to-go, present-sibling baseline, per-cell scale-down; adv.py)
        self.adv_version = str(d.get("adv_version", "b1"))
        if self.adv_version not in ("b1", "c", "pkb1", "txr1", "fcr1", "mfr1"):
            raise ValueError(f"dopt.adv_version must be b1, c, pkb1, txr1, fcr1 or mfr1, got {self.adv_version!r}")
        self.mfr1 = self.adv_version == "mfr1"
        self._adv_scale = (AdvScale(os.path.join(self.dopt_run, "adv_scale.json"))
                           if self.adv_version in ("c", "pkb1", "txr1", "fcr1", "mfr1") else None)
        self.fcr1_all_turns = frozenset(str(c) for c in (d.get("fcr1_all_turns", None) or []))   # fcr1
        self._dopt_w: Dict[str, float] = {}
        # pkb1: K_c per cell {"<family_id>|<phase>": K} (STAGE6_GEMINI.md 2.2 C); a cell not listed: K = 1 (RLOO)
        self.pkpo_K = {str(k): int(v) for k, v in dict(d.get("pkpo_K", None) or {}).items()}
        if self.adv_version in ("pkb1", "txr1", "fcr1", "mfr1") and not self.pkpo_K:
            raise ValueError("dopt.adv_version pkb1 needs dopt.pkpo_K")
        self.exr1 = bool(d.get("exr1", False))              # exr1: experience replay + K_T2pub calibration
        self.exr1_dir = os.path.join(self.dopt_run, "exr1_replay")
        self.exr1b = bool(d.get("exr1b", False))   # exr1b (12-19 07:55): uncapped fin_t2cd; own mode tag and K file
        self.cbr1 = bool(d.get("cbr1", False))     # cbr1: K_T3|improve calibration, T1pub|repair E_c rule, mode tag
        self.k_table_path = os.path.join(self.dopt_run, "k_table_mfr1.json" if self.mfr1 else
                                         "k_table_cbr1.json" if self.cbr1 else
                                         "k_table_exr1b.json" if self.exr1b else "k_table_exr1.json")
        self._replay_keys: set = set()
        if self.exr1:
            os.makedirs(self.exr1_dir, exist_ok=True)
            if os.path.exists(self.k_table_path):
                with open(self.k_table_path, encoding="utf-8") as f:
                    self.pkpo_K.update({str(k): int(v) for k, v in json.load(f).get("K", {}).items()})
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

    def _compute_metrics(self, batch, metrics, timing_raw, global_steps, epoch):
        if self.dopt_mode != "cbd":
            return super()._compute_metrics(batch, metrics, timing_raw, global_steps, epoch)
        # cbd1: pair rows have no reward fields; the step's own metrics (set in _cbd_step_once) plus the phase times
        for k, v in timing_raw.items():
            metrics[f"timing_s/{k}"] = float(v)
        metrics["training/global_step"] = int(global_steps)
        metrics["training/epoch"] = int(epoch)

    def on_step_end(self):
        if self.dopt_mode == "cbd":
            self._cbd_step_end()
            if self.total_training_steps == self.global_steps:
                return                                      # last batch or think stop: the process ends, no sync
            return super().on_step_end()                    # update_weights for the next update's anchor replies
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

    # ── shared: group statistics and the sampler feed ─────────────────────────
    def _group_stats(self, rows: List[dict], metrics: dict, observe: bool, session_level: bool = False,
                     progress: bool = False):
        """session_level: the batch holds branch rows only (pair-mode round 1), so the group
        statistics come from the stored session returns (_session_stats); no advantage is computed."""
        if session_level:
            adv, stats = np.zeros(len(rows), dtype=np.float64), _session_stats(rows)
        elif self.adv_version == "pkb1":
            adv, stats = self._pkb1_advantages(rows, metrics)
        elif self.adv_version == "txr1":
            adv, stats = self._txr1_advantages(rows, metrics)
        elif self.adv_version in ("fcr1", "mfr1"):
            adv, stats = self._fcr1_advantages(rows, metrics)
        else:
            # imp1: the row's cell gamma (data.dopt_cell_gamma), algorithm.gamma where the cell is not listed
            gam = [self.cell_gamma.get(f"{r['family_id']}|{r['phase0']}", self.gamma) for r in rows]
            adv, stats = dopt_b1_advantages([r["uid"] for r in rows], [r["sess"] for r in rows],
                                            [r["j"] for r in rows], [r["c"] for r in rows],
                                            [r["r"] for r in rows], [r["u"] for r in rows],
                                            gamma=gam, omega=OMEGA)
            if self.adv_version == "c":
                # group statistics (signal, sampler feed) keep their definition; only the advantage changes
                cells = [f"{r['family_id']}|{r['phase0']}" for r in rows]
                S = self._adv_scale.S
                cols = ([r["uid"] for r in rows], [r["sess"] for r in rows], [r["j"] for r in rows],
                        [r["c"] for r in rows], [r["r"] for r in rows], [r["u"] for r in rows], cells)
                # rs1: a cell the seed file does not carry (T1pub|repair: no RL update has run on it) is divided by
                # its own range of this update, as r3 / r3h / cap4v did for a run without a seed (the ranges do not
                # depend on S); AdvScale.update below then stores the same value as the cell's S (EMA start)
                _a, own, _n = dopt_b1c_advantages(*cols, {}, gamma=gam, omega=OMEGA)
                for k, v in own.items():
                    if k not in S and v > 0.0:
                        S[k] = float(v)
                        metrics[f"dopt/adv_self_seeded/{k}"] = float(v)
                adv, ranges, counts = dopt_b1c_advantages(
                    *cols, S, gamma=gam, omega=OMEGA, gain=self._adv_scale.gain)
                metrics["dopt/adv_gain"] = self._adv_scale.gain
                for k, v in scale_divisors(S).items():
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
            if r.get("rep") or r.get("replay_row") or r.get("kl_anchor"):   # exr1: replay starts; mfr1: anchors
                continue
            if uu in stats and uu not in groups and r["prefix_id"] is not None:
                groups[uu] = {"prefix_id": r["prefix_id"], "stratum": r["stratum"], "family_id": r["family_id"],
                              "phase0": r["phase0"], "value": learning_potential(stats[uu]),
                              "signal": bool(stats[uu]["signal"])}
        sessions = [r["session"] for r in rows if r["session"] and not r.get("replay_row")]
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

    # ── pkb1 (STAGE6_GEMINI.md 2.2 C, 2.4): Pass@K_c on G+ plus RLOO on D, on the sessions' first rows ──
    def _pkb1_advantages(self, rows: List[dict], metrics: dict):
        """Advantage per row and the per-uid statistics the sampler reads. Only a session's first row (j = 0) carries a
        return: Gp and D (agent_loop.py: pkval.session_value on an improve-origin session; the lineage reward-to-go of
        the rs1k per-call reward on a repair-origin session, D = 0). adv.dopt_pkb1_advantages with K_c per cell from
        dopt.pkpo_K; rows at j >= 1 get A = 0 and are dropped before any model pass (_balance_batch, |A| <= ADV_TOL).
        A group with an unvalued session is left out of the return term (phys_valid False on its rows), as impl_t4d1.
        S: adv_scale.json (seed {"S": {}}: every cell self-seeds on the first update with SCALE_MIN_ROWS_BRANCH contrast
        rows of the cell, then the EMA). v_hat (the progress value) is stored on the row as r["vhat"]."""
        n = len(rows)
        adv = np.zeros(n, dtype=np.float64)
        idx = [i for i, r in enumerate(rows) if int(r["j"]) == 0 and not str(r["uid"]).startswith("pad")]
        bad = {str(rows[i]["uid"]) for i in idx if not rows[i].get("pv") or rows[i].get("Gp") is None}
        cells = [f"{rows[i]['family_id']}|{rows[i]['phase0']}" for i in idx]
        cols = ([str(rows[i]["uid"]) for i in idx], [float(rows[i].get("Gp") or 0.0) for i in idx],
                [float(rows[i].get("D") or 0.0) for i in idx], [float(rows[i]["u"]) for i in idx], cells, self.pkpo_K)
        kw = dict(gain=self._adv_scale.gain, min_rows=SCALE_MIN_ROWS_BRANCH,
                  phys_valid=[str(rows[i]["uid"]) not in bad for i in idx])
        S = self._adv_scale.S
        _a, own, _n, _v = dopt_pkb1_advantages(*cols, {}, **kw)
        for k, v in own.items():
            if k not in S and v > 0.0:
                S[k] = float(v)
                metrics[f"dopt/adv_self_seeded/{k}"] = float(v)
        cst: dict = {}
        uid_sig: set = set()
        a, ranges, _counts, vhat = dopt_pkb1_advantages(*cols, S, stats=cst, uid_contrast=uid_sig, **kw)
        for q, i in enumerate(idx):
            adv[i] = a[q]
            rows[i]["vhat"] = vhat[q]
        ref_ = scale_ref(S)
        if ref_ is not None:
            metrics["dopt/adv_ref"] = float(ref_)
        metrics["dopt/adv_gain"] = self._adv_scale.gain
        for k, v in scale_divisors(S).items():
            metrics[f"dopt/adv_div/{k}"] = float(v)
        for k, v in ranges.items():
            metrics[f"dopt/adv_range/{k}"] = float(v)
        for k, v in cst.items():
            metrics[f"dopt/adv_clipfrac/{k}"] = v["clip_all"] / max(1, v["rows"])
            metrics[f"g/abs_a_ret/{k}"] = v["abs_ret"] / max(1, v["rows"])
            metrics[f"g/rows/{k}"] = float(v["rows"])
        try:
            self._adv_scale.update(int(getattr(self, "global_steps", 0)), ranges)
        except Exception:                                   # the scale record must never stop training
            logger.exception("adv scale: update failed")
        agg = defaultdict(float)
        by_cls_g, by_cls_d = defaultdict(list), defaultdict(list)
        for i in idx:
            r = rows[i]
            key = f"{r['family_id']}|{r['phase0']}" + (f"#{r['cls']}" if r.get("cls") and r["phase0"] != "repair" else "")
            if str(r["uid"]) not in bad:
                by_cls_g[key].append(float(r.get("Gp") or 0.0))
                by_cls_d[key].append(float(r.get("D") or 0.0))
            pk = r.get("pk") or {}
            for k_ in ("resid_cut", "resid_missing", "drop_cut", "fin_missing", "ls_runs"):
                agg[k_] += float(pk.get(k_) or 0.0)
            if pk:
                agg["sessions"] += 1.0
        for k_, v in agg.items():
            metrics[f"pkb1/{k_}"] = float(v)
        metrics["pkb1/groups_unvalued"] = float(len(bad))
        for k_, v in by_cls_g.items():
            metrics[f"pkb1/Gp_mean/{k_}"] = float(np.mean(v))
            metrics[f"pkb1/Gp_pos_frac/{k_}"] = float(np.mean([x > 0.0 for x in v]))
            metrics[f"pkb1/D_mean/{k_}"] = float(np.mean(by_cls_d[k_]))
            metrics[f"pkb1/D_neg_frac/{k_}"] = float(np.mean([x < 0.0 for x in by_cls_d[k_]]))
        sib = defaultdict(int)
        for i in idx:
            sib[str(rows[i]["uid"])] += 1
        stats = {u: {"n_sib": c, "signal": u in uid_sig} for u, c in sib.items()}
        return adv, stats

    # ── txr1 (STAGE7_GEMINI.md 2.3 D): tree advantages on T1pub, pkb1's on T4 / T3, soft overlong term everywhere ──
    def _txr1_advantages(self, rows: List[dict], metrics: dict):
        S = self._adv_scale.S
        kw = dict(gain=self._adv_scale.gain, min_rows=SCALE_MIN_ROWS_BRANCH)
        _a, own, _v = dopt_txr1_advantages(rows, self.pkpo_K, {}, **kw)
        for k, v in own.items():
            if k not in S and v > 0.0:
                S[k] = float(v)
                metrics[f"dopt/adv_self_seeded/{k}"] = float(v)
        cst: dict = {}
        uid_sig: set = set()
        adv, ranges, vhat = dopt_txr1_advantages(rows, self.pkpo_K, S, stats=cst, uid_contrast=uid_sig, **kw)
        for i, v in enumerate(vhat):
            rows[i]["vhat"] = v
        ref_ = scale_ref(S)
        if ref_ is not None:
            metrics["dopt/adv_ref"] = float(ref_)
        metrics["dopt/adv_gain"] = self._adv_scale.gain
        for k, v in scale_divisors(S).items():
            metrics[f"dopt/adv_div/{k}"] = float(v)
        for k, v in ranges.items():
            metrics[f"dopt/adv_range/{k}"] = float(v)
        for k, v in cst.items():
            metrics[f"dopt/adv_clipfrac/{k}"] = v["clip_all"] / max(1, v["rows"])
            metrics[f"g/abs_a_ret/{k}"] = v["abs_ret"] / max(1, v["rows"])
            metrics[f"g/rows/{k}"] = float(v["rows"])
        try:
            self._adv_scale.update(int(getattr(self, "global_steps", 0)), ranges)
        except Exception:                                   # the scale record must never stop training
            logger.exception("adv scale: update failed")
        g_by, d_by, pos_by = defaultdict(list), defaultdict(list), defaultdict(list)
        n_tree, n_leaf, n_unval = 0, 0, 0
        for r in rows:
            t = r.get("tree")
            first = (t and t.get("first") and t.get("seg") in ("leaf", "solo")) or (not t and int(r["j"]) == 0)
            if not first or str(r["uid"]).startswith("pad"):
                continue
            key = f"{r['family_id']}|{r['phase0']}" + ("#leaf" if t else "")
            if not r.get("pv"):
                n_unval += 1
                continue
            g_by[key].append(float(r.get("Gp") or 0.0))
            d_by[key].append(float(r.get("D") or 0.0))
            pos_by[key].append(float((r.get("Gp") or 0.0) > 0.0))
            if t:
                n_leaf += 1
        n_tree = len({r["uid"] for r in rows if r.get("tree")})
        metrics["txr1/tree_starts"] = float(n_tree)
        metrics["txr1/leaves_valued"] = float(n_leaf)
        metrics["txr1/segments_unvalued"] = float(n_unval)
        for k_, v in g_by.items():
            metrics[f"txr1/Gp_mean/{k_}"] = float(np.mean(v))
            metrics[f"txr1/Gp_pos_frac/{k_}"] = float(np.mean(pos_by[k_]))
            metrics[f"txr1/D_mean/{k_}"] = float(np.mean(d_by[k_]))
        sib = defaultdict(int)
        for r in rows:
            if not str(r["uid"]).startswith("pad"):
                sib[str(r["uid"])] += 1
        stats = {u: {"n_sib": c, "signal": u in uid_sig} for u, c in sib.items()}
        return adv, stats

    # ── fcr1 (STAGE9_GEMINI.md 3.3 D): flat groups, symmetric scale, DAPO drop, row weights ──
    def _fcr1_advantages(self, rows: List[dict], metrics: dict):
        from dopt_rl.adv import dopt_fcr1_advantages, dopt_mfr1_advantages
        if self.mfr1:                                       # mfr1: same call form, mfr1 estimator (module docstring)
            dopt_fcr1_advantages = dopt_mfr1_advantages     # noqa: F811
        S = self._adv_scale.S
        kw = dict(gain=self._adv_scale.gain, min_rows=SCALE_MIN_ROWS_BRANCH, all_turns=self.fcr1_all_turns)
        _a, own, _v, _w = dopt_fcr1_advantages(rows, self.pkpo_K, {}, **kw)
        for k, v in own.items():
            if k not in S and v > 0.0:
                S[k] = float(v)
                metrics[f"dopt/adv_self_seeded/{k}"] = float(v)
        cst: dict = {}
        uid_sig: set = set()
        adv, ranges, vhat, wrow = dopt_fcr1_advantages(rows, self.pkpo_K, S, stats=cst, uid_contrast=uid_sig, **kw)
        for i, v in enumerate(vhat):
            rows[i]["vhat"] = v
            rows[i]["wrow"] = float(wrow[i])
        ref_ = scale_ref(S)
        if ref_ is not None:
            metrics["dopt/adv_ref"] = float(ref_)
            for k, v in S.items():
                if v > 0.0:
                    metrics[f"dopt/adv_mult/{k}"] = float(ref_) / float(v)
        metrics["dopt/adv_gain"] = self._adv_scale.gain
        for k, v in ranges.items():
            metrics[f"dopt/adv_range/{k}"] = float(v)
        for k, v in cst.items():
            metrics[f"dopt/adv_clipfrac/{k}"] = v["clip_all"] / max(1, v["rows"])
            metrics[f"g/abs_a_ret/{k}"] = v["abs_ret"] / max(1, v["rows"])
            metrics[f"g/rows/{k}"] = float(v["rows"])
            metrics[f"fcr1/groups/{k}"] = float(v["groups"])
            metrics[f"fcr1/groups_active/{k}"] = float(v["groups_active"])
            if self.mfr1:
                metrics[f"mfr1/members/{k}"] = float(v.get("members", 0))
                metrics[f"mfr1/failed_members/{k}"] = float(v.get("failed", 0))
                metrics[f"mfr1/infra_excluded/{k}"] = float(v.get("infra", 0))
        try:
            self._adv_scale.update(int(getattr(self, "global_steps", 0)), ranges)
        except Exception:                                   # the scale record must never stop training
            logger.exception("adv scale: update failed")
        g_by, d_by, pos_by = defaultdict(list), defaultdict(list), defaultdict(list)
        n_unval = 0
        for r in rows:
            if int(r["j"]) != 0 or str(r["uid"]).startswith("pad") or r.get("replay_row") or r.get("kl_anchor"):
                continue
            key = f"{r['family_id']}|{r['phase0']}"
            if not r.get("pv"):
                n_unval += 1
                continue
            g_by[key].append(float(r.get("Gp") or 0.0))
            d_by[key].append(float(r.get("D") or 0.0))
            pos_by[key].append(float((r.get("Gp") or 0.0) > 0.0))
        metrics["fcr1/sessions_unvalued"] = float(n_unval)
        for k_, v in g_by.items():
            metrics[f"fcr1/Gp_mean/{k_}"] = float(np.mean(v))
            metrics[f"fcr1/Gp_pos_frac/{k_}"] = float(np.mean(pos_by[k_]))
            metrics[f"fcr1/D_mean/{k_}"] = float(np.mean(d_by[k_]))
        sib = defaultdict(int)
        for r in rows:
            if not str(r["uid"]).startswith("pad"):
                sib[str(r["uid"])] += 1
        stats = {u: {"n_sib": c, "signal": u in uid_sig} for u, c in sib.items()}
        return adv, stats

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
            pkb1 = getattr(self, "adv_version", "b1") in ("pkb1", "txr1", "fcr1", "mfr1")
            txr1 = getattr(self, "adv_version", "b1") in ("txr1", "fcr1", "mfr1")   # fcr1: v_hat sits on members' first rows only
            for r in rows:
                if r.get("rep") or r.get("replay_row") or r.get("kl_anchor"):   # exr1 replay; mfr1 anchors stay out
                    continue
                if src.get(r.get("prefix_id")) in (("initial", "base", "teacher") if pkb1 else ("initial", "base")):
                    if not pkb1:
                        by_st[r["stratum"]].append(float(r["r"]))
                    elif (txr1 or int(r["j"]) == 0) and r.get("vhat") is not None:
                        # txr1: v_hat sits on the first row of each valued fresh leaf (T1pub) or session (T4 / T3)
                        # pkb1 (STAGE6_GEMINI.md 2.4): v_hat = (n / K^2) s_i + D_i of the session's first row
                        by_st[r["stratum"]].append(float(r["vhat"]))
            st_means = {k: float(np.mean(v)) for k, v in by_st.items() if len(v) >= 4}
            for k, v in st_means.items():
                by_fam[k.split("|")[0]].append(v)
            # mix1 (12-04): batches drawn by the fixed/learner allocation carry their own tag, so the stop rule
            # reads them apart from the first updates (dopt_rl/pool.py _mix_init)
            tag = self.dopt_mode + ("_mix1" if self.dopt_mode == "gpg" and getattr(ds, "mix_version", 0) else "")
            if self.dopt_mode == "gpg" and getattr(self, "adv_version", "b1") == "c":
                tag += "_advc"                              # the stop rule counts this estimator's updates apart
            if self.dopt_mode == "gpg" and getattr(self, "adv_version", "b1") == "mfr1":
                tag += "_mfr1"                              # mfr1: own mode tag
            elif self.dopt_mode == "gpg" and getattr(self, "adv_version", "b1") == "fcr1":
                tag += "_cbr1" if getattr(self, "cbr1", False) else "_fcr1"   # fcr1 / cbr1: own mode tags
            elif self.dopt_mode == "gpg" and pkb1:
                tag += (("_exr1b" if getattr(self, "exr1b", False) else "_exr1") if getattr(self, "exr1", False) else "_txr1c") if txr1 else "_pkb1"   # own mode tags
            rec = {"time": time.time(), "mode": tag, "step": int(getattr(self, "global_steps", 0)),
                   "rows": len(rows), "fixed_rows": int(sum(len(v) for v in by_st.values())),
                   "progress": float(np.mean(list(st_means.values()))) if st_means else None,
                   "by_family": {f: float(np.mean(v)) for f, v in by_fam.items()},
                   "strata": len(st_means),
                   # pkb1: the standing think line (STAGE6_GEMINI.md section 2.2): share of the batch's rows whose
                   # reply ended at the think budget; the stage touches STOP_REQUEST after two updates above .15
                   # mfr1: over the 5 RL cells (T2pub|anchor rows out)
                   "think_budget": (sum(1 for r in rows if str(r.get("think_end")) == "budget" and not r.get("replay_row")
                                        and not r.get("kl_anchor"))
                                    / max(1, sum(1 for r in rows if not r.get("replay_row") and not r.get("kl_anchor")))
                                    if rows else None)}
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
        if any((e.get("dopt") or {}).get("defer") for e in efs):
            # txr1e: the reference pass of every row runs while the deferred operator waits finish; the rows kept below
            # are a subset of these (the next _compute_ref_log_prob reads them), pad rows get no ref pass
            self._ref_early = None
            if REF_EARLY_ALL and not getattr(self, "_cached_step", False) and getattr(self, "use_reference_policy", False):
                t = time.time()
                self._ref_early = None
                try:
                    full = super()._balance_batch(
                        KVBatchMeta(partition_id=pid, keys=list(keys), tags=list(tags),
                                    extra_info=dict(getattr(batch, "extra_info", None) or {})),
                        metrics, logging_prefix="global_seqlen_all")
                    self._compute_ref_log_prob(full, metrics)
                    self._ref_early = set(full.keys)
                    kset = set(keys)
                    pads = [k for k in full.keys if k not in kset]
                    if pads:
                        tq.kv_clear(keys=pads, partition_id=pid)
                except Exception:                           # noqa: BLE001  the stock reference pass runs later
                    self._ref_early = None
                    logger.exception("txr1e: reference pass on every row failed; the stock pass runs on the kept rows")
                metrics["timing_s/ref_all_rows"] = time.time() - t
            _patch_deferred(efs, metrics)
        rows = _row_table(keys, efs)
        ds = getattr(self, "train_dataset", None)
        if self.exr1 and not getattr(self, "_cached_step", False):
            try:
                keys, tags, efs, rows = self._exr1_step(pid, keys, tags, efs, rows, ds, metrics)
            except Exception:                               # noqa: BLE001  replay must never stop training
                logger.exception("exr1: replay step failed; this update runs without injection / E_c changes")
                metrics["exr1/step_failed"] = 1.0
        self._replay_keys = {k for k, r in zip(keys, rows) if r.get("replay_row")}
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
        self._dopt_adv = {k: float(a) for k, a in zip(keys, adv)}
        self._dopt_w = {k: float(r.get("wrow", 1.0)) for k, r in zip(keys, rows)}   # fcr1: row weights (1 elsewhere)
        self._dopt_contrast = n_sig
        if self._trigger_pending() and self.keep_branch_rows:
            self._retain_branch_rows(pid, keys, tags, rows, metrics)
        if not getattr(self, "_cached_step", False):
            self._save_rollout_cache(pid, keys, tags)       # 12-03: a crash after this point reuses the rollout

        # mfr1: T2pub|anchor rows (A = 0) stay for the KL term
        keep = [i for i in range(len(keys)) if abs(adv[i]) > ADV_TOL or rows[i].get("kl_anchor")]
        metrics["mfr1/anchor_rows"] = float(sum(1 for i in keep if rows[i].get("kl_anchor")))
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

    # ── exr1 (STAGE8_GEMINI.md 2.3 D; module docstring) ──────────────────────────────────────────────────────────
    def _fcr1_members(self, rows: List[dict], ids: List[int], cell: str) -> List[dict]:
        """fcr1: the members of one flat start among its on-policy rows (adv.dopt_fcr1_advantages' rule): trajectories with
        a valued first row whose trained rows (every row in an all-turns cell, else the first) are physically valid:
        [{b: session, l: None, G, D, first, rows (the trained rows), trunk_ok True}]."""
        from dopt_rl.adv import mfr1_traj, txr1_valid
        traj: Dict[int, List[int]] = defaultdict(list)
        for i in sorted(ids, key=lambda i: int(rows[i]["j"])):
            if not rows[i].get("replay_row") and not rows[i].get("tree"):
                traj[int(rows[i]["sess"])].append(i)
        out = []
        if self.mfr1:                                       # mfr1: the members of adv.dopt_mfr1_advantages
            for s, rr in sorted(traj.items()):
                x = mfr1_traj(rows, rr, cell in self.fcr1_all_turns)
                if x is None or x["infra"]:
                    continue
                out.append({"b": s, "l": None, "G": x["G"], "D": x["D"], "first": x["first"], "rows": x["rows"],
                            "trunk_ok": not x["failed"]})
            return out
        for s, rr in sorted(traj.items()):
            f = rr[0]
            if int(rows[f]["j"]) != 0 or not rows[f].get("pv") or rows[f].get("Gp") is None:
                continue
            tr = list(rr) if cell in self.fcr1_all_turns else [f]
            if not all(txr1_valid(rows[i].get("kind"), rows[i].get("think_end"), rows[i].get("think_tokens")) for i in tr):
                continue
            out.append({"b": s, "l": None, "G": float(rows[f]["Gp"]), "D": float(rows[f].get("D") or 0.0), "first": f,
                        "rows": tr, "trunk_ok": True})
        return out

    @staticmethod
    def _exr1_leaves(rows: List[dict], ids: List[int]) -> List[dict]:
        """Leaf members of one tree start among its on-policy rows (adv.dopt_txr1_advantages' rule: valued first row,
        every leaf row physically valid): [{b, l, G, D, first, rows (trunk b, then the leaf), trunk_ok}]."""
        from dopt_rl.adv import txr1_valid
        seg: Dict[tuple, List[int]] = defaultdict(list)
        for i in sorted(ids, key=lambda i: int(rows[i]["j"])):
            t = rows[i].get("tree")
            if t and not rows[i].get("replay_row"):
                seg[(int(t["b"]), str(t["seg"]), t.get("l"))].append(i)

        def ok(rr):
            return all(txr1_valid(rows[i].get("kind"), rows[i].get("think_end"), rows[i].get("think_tokens")) for i in rr)
        out = []
        for (b, sg, l), rr in seg.items():
            if sg != "leaf":
                continue
            f = next((i for i in rr if rows[i]["tree"].get("first")), None)
            if f is None or not rows[f].get("pv") or rows[f].get("Gp") is None or not ok(rr):
                continue
            tr = [i for (b2, sg2, _l2), r2 in seg.items() if b2 == b and sg2 == "trunk" for i in r2]
            out.append({"b": b, "l": l, "G": float(rows[f]["Gp"]), "D": float(rows[f].get("D") or 0.0), "first": f,
                        "rows": sorted(tr, key=lambda i: int(rows[i]["j"])) + rr, "trunk_ok": bool(tr) and ok(tr)})
        return out

    def _exr1_surprisal(self, pid: str, ks: List[str]) -> float:
        d = tq.kv_batch_get(keys=ks, partition_id=pid, select_fields=["rollout_log_probs", "response_mask"])
        t = d.to_padded_tensor()
        lp, m = t["rollout_log_probs"].float(), t["response_mask"].float()
        return float(-(lp * m).sum() / m.sum().clamp(min=1.0))

    def _exr1_mark(self, pid: str, ks: List[str]) -> None:
        """rollout_log_probs = ref_log_prob = REPLAY_LP on injected rows (losses.py: LUFFY term, KL 0)."""
        if not ks:
            return
        data = tq.kv_batch_get(keys=ks, partition_id=pid, select_fields=["response_mask"])
        nm = data["response_mask"]
        m = data.to_padded_tensor()["response_mask"].float()
        full = torch.full_like(m, REPLAY_LP)
        out = TensorDict({"rollout_log_probs": response_to_nested(full, nm),
                          "ref_log_prob": response_to_nested(full.clone(), nm)}, batch_size=len(ks))
        tq.kv_batch_put(keys=ks, partition_id=pid, fields=out)

    def _exr1_save(self, pid: str, keys: List[str], efs: List[dict], cand: dict, uu: str) -> tuple:
        """tau* = the rows of trunk b and leaf (b, l), every TransferQueue field, extra_fields as patched."""
        ks = [keys[i] for i in cand["rows"]]
        # fcr1c (12-20 11:20): a one-row fetch returns the 3-D position_ids with offsets over its 4 rope rows, which
        # maybe_fix_3d_position_ids then reads along the sequence (td[0] raised split_with_sizes in update 1 of
        # impl_fcr1b on a flat one-row tau*); a second row of the batch makes the fetch the multi-row form exr1 used
        extra = [next(k for k in keys if k not in ks)] if len(ks) == 1 and any(k not in ks for k in keys) else []
        td = tq.kv_batch_get(keys=ks + extra, partition_id=pid)
        maybe_fix_3d_position_ids(td)
        full = []
        for n, i in enumerate(cand["rows"]):
            one = td[n]
            row = {f: (one[f].clone() if isinstance(one[f], torch.Tensor) else copy.deepcopy(one[f])) for f in one.keys()}
            row["extra_fields"] = copy.deepcopy(efs[i])
            full.append(row)
        self._exr1_last_surp = None                         # mfr1: mean surprisal of tau* (pool.py replay tie-break)
        try:
            num = den = 0.0
            for row in full:
                lp = row["rollout_log_probs"].float().reshape(-1)
                m = row["response_mask"].float().reshape(-1)
                n_ = min(lp.numel(), m.numel())
                num += float(-(lp[:n_] * m[:n_]).sum())
                den += float(m[:n_].sum())
            self._exr1_last_surp = num / den if den > 0 else None
        except Exception:                                   # noqa: BLE001  the tie-break falls back to random
            logger.exception("mfr1: surprisal of tau* not computed")
        rid = hashlib.sha1(f"{int(self.global_steps)}|{uu}|{cand['b']}|{cand['l']}".encode()).hexdigest()[:16]
        path = os.path.join(self.exr1_dir, f"{rid}.pt")
        _atomic_torch(path, {"keys": ks, "rows": full, "G": cand["G"], "D": cand["D"], "update": int(self.global_steps),
                             "uid": uu, "b": cand["b"], "l": cand["l"]})
        return path, rid

    def _cbr1_k(self, rows: List[dict], by_uid: Dict[str, List[int]], ds, metrics: dict) -> None:
        """cbr1: K of T3|improve from the first update's fixed-pool T3|improve members (frozen in k_table_cbr1.json)."""
        cell = "T3|improve"
        if os.path.exists(self.k_table_path) or ds is None:
            return
        vals = []
        for uu, ids in by_uid.items():
            r0 = rows[ids[0]]
            if f"{r0['family_id']}|{r0['phase0']}" != cell or any(rows[i].get("rep") for i in ids):
                continue
            pfx = r0.get("prefix_id")
            if pfx not in ds.by_id or ds.entries[ds.by_id[pfx]].get("source") not in ("initial", "base", "teacher"):
                continue
            vals.extend(float(x["G"] > 0.0) for x in self._fcr1_members(rows, ids, cell))
        if not vals:
            metrics["cbr1/K_T3i_pending"] = 1.0
            return
        p = float(np.mean(vals))
        K = int(min(4, max(1, round(1.0 / max(p, 1e-6) - 1.0))))
        self.pkpo_K[cell] = K
        _atomic_json(self.k_table_path, {"K": {cell: K}, "p_hat": p, "members": len(vals),
                                         "update": int(self.global_steps),
                                         "rule": "K = clip(round(1 / p - 1), 1, 4), p = share of valid fixed-pool "
                                                 "T3|improve members with G+ > 0 (STAGE10_GEMINI.md 3.3 D 1)"})
        metrics["cbr1/K_T3i"] = float(K)
        metrics["cbr1/K_T3i_p_hat"] = p

    def _exr1_k(self, rows: List[dict], by_uid: Dict[str, List[int]], ds, metrics: dict) -> None:
        """K of T2pub|improve from the first update's fixed-pool T2pub leaves (frozen in k_table_exr1.json)."""
        if self.cbr1:
            return self._cbr1_k(rows, by_uid, ds, metrics)
        if os.path.exists(self.k_table_path) or ds is None or "T2pub|improve" not in (getattr(ds, "cell_tree", {}) or {}):
            return
        vals = []
        for uu, ids in by_uid.items():
            r0 = rows[ids[0]]
            if f"{r0['family_id']}|{r0['phase0']}" != "T2pub|improve" or r0.get("rep"):
                continue
            pfx = r0.get("prefix_id")
            if pfx not in ds.by_id or ds.entries[ds.by_id[pfx]].get("source") not in ("initial", "base", "teacher"):
                continue
            vals.extend(float(x["G"] > 0.0) for x in self._exr1_leaves(rows, ids))
        if not vals:
            metrics["exr1/K_T2pub_pending"] = 1.0
            return
        p = float(np.mean(vals))
        K = int(min(4, max(1, round(1.0 / max(p, 1e-6) - 1.0))))
        self.pkpo_K["T2pub|improve"] = K
        _atomic_json(self.k_table_path, {"K": {"T2pub|improve": K}, "p_hat": p, "leaves": len(vals),
                                         "update": int(self.global_steps),
                                         "rule": "K = clip(round(1 / p - 1), 1, 4), p = share of valued valid fixed-pool "
                                                 "T2pub leaves with G+ > 0 (STAGE8_GEMINI.md 2.2)"})
        metrics["exr1/K_T2pub"] = float(K)
        metrics["exr1/K_T2pub_p_hat"] = p

    def _exr1_step(self, pid: str, keys: List[str], tags: List[dict], efs: List[dict], rows: List[dict], ds,
                   metrics: dict):
        """Injection, ratchet, admission and the K_T2pub calibration (module docstring). Returns keys, tags, efs, rows
        with the injected rows appended."""
        if any(parse_key(k)[1] == REPLAY_SESS for k in keys):
            return keys, tags, efs, rows                    # already injected (a repeated pass over this rollout)
        by_uid: Dict[str, List[int]] = defaultdict(list)
        for i, r in enumerate(rows):
            if not str(r["uid"]).startswith("pad"):
                by_uid[str(r["uid"])].append(i)
        self._exr1_k(rows, by_uid, ds, metrics)
        if ds is None or not hasattr(ds, "replay_update"):
            return keys, tags, efs, rows
        cell_tree = getattr(ds, "cell_tree", {}) or {}
        flat_rep = getattr(ds, "flat_replay", frozenset()) or frozenset()     # fcr1
        ops, inject = [], []
        n = defaultdict(float)
        for uu, ids in by_uid.items():
            r0 = rows[ids[0]]
            cell = f"{r0['family_id']}|{r0['phase0']}"
            flat = cell in flat_rep
            if not flat and (cell not in cell_tree or not any(rows[i].get("tree") for i in ids)):
                continue
            lv = self._fcr1_members(rows, ids, cell) if flat else self._exr1_leaves(rows, ids)
            rp = next((rows[i]["rep"] for i in ids if rows[i].get("rep")), None)
            Gs = [x["G"] for x in lv]
            if rp:
                n["replay_starts"] += 1
                Gst = float(rp["G"])
                g_on = max(Gs) if Gs else float("-inf")
                g_med = float(np.median(Gs)) if Gs else float("-inf")
                if g_on < Gst:
                    inject.append((uu, rp, ids[0]))
                hard = self.cbr1 and cell == "T1pub|repair"   # cbr1: the hard-start rule of T1pub|repair
                if hard and Gs and (sum(1 for g_ in Gs if g_ > 0.0) >= len(Gs) / 2.0 or g_med >= Gst):
                    ops.append({"op": "retire", "cell": rp["cell"], "start": rp["start"]})
                elif not hard and Gs and g_on >= Gst and g_med >= Gst:
                    ops.append({"op": "retire", "cell": rp["cell"], "start": rp["start"]})
                elif Gs and g_on > Gst:
                    best = max(lv, key=lambda x: x["G"])
                    if abs(best["D"]) <= 1e-12 and best["trunk_ok"]:
                        path, rid = self._exr1_save(pid, keys, efs, best, uu)
                        ops.append({"op": "replace", "cell": rp["cell"], "start": rp["start"], "path": path,
                                    "G": best["G"], "rid": rid, "surp": getattr(self, "_exr1_last_surp", None)})
                continue
            if len(lv) < 2:
                continue
            cand = [x for x in lv if abs(x["D"]) <= 1e-12 and x["trunk_ok"]]
            if not cand:
                continue
            gmax = max(x["G"] for x in cand)
            ties = [x for x in cand if gmax - x["G"] <= 1e-4]
            best = ties[0] if len(ties) == 1 else min(
                ties, key=lambda x: self._exr1_surprisal(pid, [keys[i] for i in x["rows"]]))
            if self.cbr1 and cell == "T1pub|repair":         # cbr1: hard starts only (median member G+ = 0)
                if not (best["G"] > 0.0 and float(np.median(Gs)) <= 0.0):
                    continue
            elif not (best["G"] > 0.0 and best["G"] > float(np.median(Gs))):
                continue
            pfx = r0.get("prefix_id")
            if pfx is None or pfx not in ds.by_id:
                continue
            old = (ds.replay.get(cell) or {}).get(str(pfx))
            if old is not None and float(old["G"]) >= best["G"]:
                continue
            path, rid = self._exr1_save(pid, keys, efs, best, uu)
            ops.append({"op": "admit", "cell": cell, "start": str(pfx), "entry": dict(ds.entries[ds.by_id[pfx]]),
                        "path": path, "G": best["G"], "rid": rid, "surp": getattr(self, "_exr1_last_surp", None)})
        # injection: tau* as trunk b = 4 with leaf l = 0 of the replay start's group
        nk, nt, ne = [], [], []
        # fcr1c: every injected row of the update goes into one put (list_of_dict_to_tensordict stacks a one-row list
        # into dense fields where the batch holds jagged ones); a lone injected row is not put
        all_puts, all_ks, all_tags, all_ef, n_starts = [], [], [], [], 0
        for uu, rp, i0 in inject:
            try:
                blob = torch.load(rp["path"], weights_only=False)
            except Exception:                               # noqa: BLE001
                logger.exception("exr1: tau* file %s unreadable", rp.get("path"))
                n["inject_failed"] += 1
                continue
            puts, ks = [], []
            for k0, row in zip(blob["keys"], blob["rows"]):
                j = parse_key(k0)[2]
                row = dict(row)
                ef = copy.deepcopy(_unwrap(row.get("extra_fields")))
                d = ef.setdefault("dopt", {})
                if d.get("tree"):                           # exr1: a tree's tau* is trunk b = 4 with leaf 0
                    t = dict(d.get("tree") or {})
                    t["b"] = 4
                    if t.get("seg") == "leaf":
                        t["l"] = 0
                    d["tree"] = t
                d.update({"replay_row": True, "rep": None, "defer": None})   # fcr1: a flat tau* keeps no tree
                ef["dopt_session"] = None
                row["extra_fields"] = ef
                if isinstance(row.get("uid"), str):
                    row["uid"] = uu
                puts.append(row)
                ks.append(f"{uu}_{REPLAY_SESS}_{j}")
                all_ef.append(ef)
            all_puts.extend(puts)
            all_ks.extend(ks)
            all_tags.extend(copy.deepcopy(tags[i0]) for _ in ks)
            n_starts += 1
        if len(all_ks) >= 2:
            tq.kv_batch_put(keys=all_ks, partition_id=pid, fields=list_of_dict_to_tensordict(all_puts), tags=all_tags)
            self._exr1_mark(pid, all_ks)
            nk.extend(all_ks)
            nt.extend(copy.deepcopy(x) for x in all_tags)
            ne.extend(all_ef)
            n["injected_starts"] += n_starts
            n["injected_rows"] += len(all_ks)
        elif all_ks:
            n["inject_single_skipped"] += 1
        if nk:
            keys, tags, efs = keys + nk, tags + nt, efs + ne
            rows = rows + _row_table(nk, ne)
        got = ds.replay_update(ops)
        for k_, v in got.items():
            n[k_] += float(v)
        n["admit_ops"] = float(sum(1 for o in ops if o["op"] == "admit"))
        for k_, v in n.items():
            metrics[f"exr1/{k_}"] = float(v)
        return keys, tags, efs, rows

    def _compute_advantage(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        if self.dopt_mode != "gpg":
            raise RuntimeError("pair mode computes its own coefficients (_pair_step_once)")
        if self.adv_version in ("fcr1", "mfr1"):
            put = self._write_fcr1(batch.partition_id, list(batch.keys), metrics)
        else:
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

    def _write_fcr1(self, partition_id: str, keys: List[str], metrics: dict) -> KVBatchMeta:
        """fcr1: advantages = returns = A x mask (as _write_scalar_adv) and rollout_is_weights = w' x mask, where
        w' = w_row x sum(m) / sum(w_row m) over the batch's rows (pad rows: w = 0), so sum(w' m) = sum(m) (losses.py)."""
        data = tq.kv_batch_get(keys=keys, partition_id=partition_id, select_fields=["response_mask"])
        nested_mask = data["response_mask"]
        mask = data.to_padded_tensor()["response_mask"].float()
        a = torch.tensor([float(self._dopt_adv.get(k, 0.0)) for k in keys], dtype=torch.float32)
        w = torch.tensor([0.0 if str(k).startswith("pad") else float(self._dopt_w.get(k, 1.0)) for k in keys],
                         dtype=torch.float32)
        tok = mask.sum(dim=1)
        den = float((w * tok).sum())
        scale = float(tok.sum()) / den if den > 0.0 else 1.0
        w = w * scale
        adv = a[:, None] * mask
        out = TensorDict({"advantages": response_to_nested(adv, nested_mask),
                          "returns": response_to_nested(adv.clone(), nested_mask),
                          "rollout_is_weights": response_to_nested(w[:, None] * mask, nested_mask)}, batch_size=len(keys))
        metrics["fcr1/row_weight_scale"] = scale
        metrics["fcr1/row_weight_min"] = float(w.min()) if len(keys) else 0.0
        return tq.kv_batch_put(keys=keys, partition_id=partition_id, fields=out)

    def _compute_ref_log_prob(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """t4d1 (plan A3: KL to the start model; reference = veRL's adapter-off pass on model.path = the merged start).
        impl_cap5fv2's override, unchanged (stage 66 start 12-11 06:22, rc 7): FSDP2 fixes each parameter group's
        original and reduce dtype at its first forward, from the parameters that require grad at that moment. With
        bypass_mode the first forward of a worker process is the KL reference pass, which runs inside PEFT
        disable_adapter (requires_grad False on every LoRA weight): gradients are then reduced in bf16 and assigning them
        to the fp32 LoRA weights fails in the first backward. One adapter-on forward of this batch before the first
        reference pass of the process makes the first forward see the LoRA weights trainable; it writes only
        `log_probs`, the field the stock reference pass overwrites next."""
        early = getattr(self, "_ref_early", None)
        if early is not None:                               # txr1e: computed on every row in _balance_batch
            self._ref_early = None
            missing = [k for k in batch.keys if k not in early]
            if all(str(k).startswith("pad") for k in missing):
                try:
                    if missing:                             # synthetic pad rows (no loss): any finite values
                        self._copy_field(batch.partition_id, missing, "rollout_log_probs", "ref_log_prob")
                    metrics["txr1/ref_pad_rows"] = float(len(missing))
                    self._exr1_mark(batch.partition_id, [k for k in batch.keys if k in self._replay_keys])
                    return batch
                except Exception:                           # noqa: BLE001
                    logger.exception("txr1e: pad rows' reference values not copied: computing the pass here")
            elif all(str(k).startswith("pad") or k in self._replay_keys for k in missing):
                pads = [k for k in missing if str(k).startswith("pad")]
                if pads:
                    self._copy_field(batch.partition_id, pads, "rollout_log_probs", "ref_log_prob")
                self._exr1_mark(batch.partition_id, [k for k in batch.keys if k in self._replay_keys])
                metrics["txr1/ref_pad_rows"] = float(len(pads))
                return batch
            else:
                logger.warning("txr1e: %d kept rows lack the early reference pass: computing it here", len(missing))
        if getattr(self, "ref_in_actor", False) and not getattr(self, "_fsdp_mp_warm", False):
            t = time.time()
            # fcr1d: the warm-up forward only has to be the process's first forward with the LoRA weights trainable;
            # impl_fcr1c ran it over the whole batch (967 s in fcr1 update 1, again at every trainer start). It now
            # runs on FSDP_WARM_ROWS real rows; it writes `log_probs` of those rows only, which no loss reads.
            wk = [i for i, k in enumerate(batch.keys) if not str(k).startswith("pad")][:FSDP_WARM_ROWS] or [0]
            warm = KVBatchMeta(partition_id=batch.partition_id, keys=[batch.keys[i] for i in wk],
                               tags=[batch.tags[i] for i in wk],
                               extra_info={**dict(getattr(batch, "extra_info", None) or {}),
                                           "calculate_entropy": False, "compute_loss": False, "no_lora_adapter": False,
                                           "temperature": self.config.actor_rollout_ref.rollout.temperature})
            out = self.actor_rollout_wg.compute_log_prob(warm)
            assert len(out) == len(warm)
            self._fsdp_mp_warm = True
            metrics["timing_s/fsdp_first_forward"] = time.time() - t
            logger.warning("t4d1: adapter-on first forward before the first KL reference pass (%.1f s)", time.time() - t)
        out = super()._compute_ref_log_prob(batch, metrics)
        rk = [k for k in batch.keys if k in self._replay_keys]
        if rk:                                              # exr1: injected rows keep the marker (KL 0 on them)
            self._exr1_mark(batch.partition_id, rk)
        return out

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
        if self.dopt_mode == "cbd":
            return self._cbd_step_once(metrics, timing_raw, sample_batch_size)
        if self.dopt_mode == "gpg":
            if getattr(self, "_cached_step", False):
                stock = self.replay_buffer.sample           # the stock step runs unchanged around the cached batch
                self.replay_buffer.sample = lambda **kw: (self._put_cached_rollout(), {})
                try:
                    return super()._step_once(metrics, timing_raw, sample_batch_size)
                finally:
                    self.replay_buffer.sample = stock
            return super()._step_once(metrics, timing_raw, sample_batch_size)
        return self._pair_step_once(metrics, timing_raw, sample_batch_size)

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


    # ═══════════════════════════════ cbd mode (cbd1) ═══════════════════════════════
    def _cbd_pairs(self, idx: List[int]) -> List[dict]:
        out = []
        with open(self.cbd_pairs_path, "rb") as f:
            for i in idx:
                f.seek(self.cbd_offsets[i])
                out.append(json.loads(f.readline()))
        return out

    @staticmethod
    def _cbd_row(tpl: dict, tpl_lens, prompt: List[int], resp: List[int], mask: List[int], uid: str, ef: dict) -> dict:
        """A row in the stored form of an anchor row (tpl, one TransferQueue row): every tensor field whose last dimension
        is the template's response / prompt / sequence length is rebuilt for the new ids (ids, masks; zeros for the
        rest; position ids 0..L-1 on every leading row), every other field copied."""
        lp0, lr0 = tpl_lens
        lp, lr = len(prompt), len(resp)
        row = {}
        for f, v in tpl.items():
            if isinstance(v, torch.Tensor) and v.dim() >= 1:
                n = int(v.shape[-1])
                if f == "prompts":
                    row[f] = torch.tensor(prompt, dtype=v.dtype)
                elif f == "responses":
                    row[f] = torch.tensor(resp, dtype=v.dtype)
                elif f == "input_ids":
                    row[f] = torch.tensor(prompt + resp, dtype=v.dtype)
                elif f in ("response_mask", "loss_mask"):
                    row[f] = torch.tensor(mask, dtype=v.dtype)
                elif f == "attention_mask":
                    row[f] = torch.ones(lp + lr, dtype=v.dtype)
                elif f == "position_ids":
                    ar = torch.arange(lp + lr, dtype=v.dtype)
                    row[f] = ar if v.dim() == 1 else ar.unsqueeze(0).expand(*v.shape[:-1], lp + lr).clone()
                elif n == lr0 and n != lp0 and n != lp0 + lr0:
                    row[f] = torch.zeros(*v.shape[:-1], lr, dtype=v.dtype)
                elif n == lp0 + lr0 and n != lr0:
                    row[f] = torch.zeros(*v.shape[:-1], lp + lr, dtype=v.dtype)
                elif n == lp0 and n != lr0:
                    row[f] = torch.zeros(*v.shape[:-1], lp, dtype=v.dtype)
                else:
                    row[f] = v.clone()
            else:
                row[f] = copy.deepcopy(v)
        if isinstance(row.get("uid"), str):                 # as exr1's injected rows
            row["uid"] = uid
        row["extra_fields"] = ef
        return row

    def _cbd_step_once(self, metrics: dict, timing_raw: dict, sample_batch_size: int) -> KVBatchMeta:
        b = int(self.global_steps) - 1                      # plan batch of this update (resume: global_steps restored)
        batches = self.cbd_plan["batches"]
        if b >= len(batches):
            raise RuntimeError(f"update {self.global_steps} past the plan's {len(batches)} batches")
        ds = getattr(self, "train_dataset", None)
        if ds is not None:
            ds.update = int(self.global_steps)              # anchor draws: least recently drawn problem per family
        pid = "train"
        with marked_timer("gen", timing_raw, color="red"):
            self.on_sample_begin()
            batch, off_policy_metrics = self.replay_buffer.sample(
                global_steps=self.global_steps, partition_id=pid, batch_size=sample_batch_size)
            metrics.update(off_policy_metrics)
            self.on_sample_end()
        pid = batch.partition_id
        keys, tags = list(batch.keys), list(batch.tags)
        efs = _extra_fields(pid, keys)
        anc = [i for i, e in enumerate(efs) if (e.get("dopt") or {}).get("kl_anchor")]
        other = [keys[i] for i in range(len(keys)) if i not in set(anc)]
        if other:                                           # cbd draws anchors only; anything else stays out
            tq.kv_clear(keys=other, partition_id=pid)
        if not anc:
            raise RuntimeError("cbd: no anchor row in this update's sample")
        akeys, atags = [keys[i] for i in anc], [tags[i] for i in anc]
        aefs = [efs[i] for i in anc]
        # think line: forced closes at the budget among the anchor replies, overall and per family
        te = [((e.get("dopt") or {}).get("family_id"), (e.get("dopt") or {}).get("think_end")) for e in aefs]
        rate = sum(1 for _, t in te if t == "budget") / len(te)
        self._cbd_rate = rate
        metrics["cbd/anchor_rows"] = float(len(akeys))
        metrics["cbd/anchor_think_budget_rate"] = rate
        for f in sorted({f for f, _ in te}):
            xs = [t for g, t in te if g == f]
            metrics[f"cbd/anchor_think_budget_rate_{f}"] = sum(1 for t in xs if t == "budget") / len(xs)
            metrics[f"cbd/anchor_rows_{f}"] = float(len(xs))
        # pair rows
        P = self._cbd_pairs(list(batches[b]))
        # two rows: a one-row fetch returns 3-D position_ids that maybe_fix_3d_position_ids misreads (fcr1c, _exr1_save)
        td = tq.kv_batch_get(keys=akeys[:2] if len(akeys) > 1 else akeys, partition_id=pid)
        maybe_fix_3d_position_ids(td)
        one = td[0]
        tpl = {f: (one[f].clone() if isinstance(one[f], torch.Tensor) else copy.deepcopy(one[f])) for f in one.keys()}
        tpl_lens = (int(tpl["prompts"].shape[-1]), int(tpl["responses"].shape[-1]))
        pkeys, ptags, prows, meta = [], [], [], []
        for i, p in enumerate(P):
            for side in ("pos", "neg"):
                sd = p[side]
                uid = f"cbd{int(self.global_steps):05d}p{i:03d}{'a' if side == 'pos' else 'b'}"
                ef = copy.deepcopy(_unwrap(tpl.get("extra_fields")))
                ef["dopt"] = {"j": 0, "c": 0, "r": 0.0, "u": 0.0, "kind": "cbd_pair", "kl_anchor": False,
                              "family_id": p["family"], "phase0": p.get("phase"), "cbd": {
                                  "pair": p["pair_id"], "side": side, "z_len": int(sd["z_len"]), "stream": p["stream"]}}
                ef["dopt_session"] = None
                prows.append(self._cbd_row(tpl, tpl_lens, list(p["prompt_ids"]), list(sd["ids"]), list(sd["mask"]),
                                           uid, ef))
                k = f"{uid}_0_0"
                pkeys.append(k)
                ptags.append(copy.deepcopy(atags[0]))      # as exr1's injected rows: the source row's tags
            meta.append(p)
        tq.kv_batch_put(keys=pkeys, partition_id=pid, fields=list_of_dict_to_tensordict(prows), tags=ptags)
        allk, allt = self._pad_to_dp(pid, akeys + pkeys, atags + ptags)
        # actor pass first: FSDP2 fixes its dtypes at the process's first forward, which must see the LoRA weights
        # trainable (the _compute_ref_log_prob note); the adapter-off reference pass follows
        with self._acc(timing_raw, "old_log_prob"):
            self._pair_logprob(pid, allk, allt, "old_log_probs", ref=False)
        with self._acc(timing_raw, "ref"):
            self._pair_logprob(pid, allk, allt, "ref_log_prob", ref=True)
        with self._acc(timing_raw, "adv"):
            st = self._cbd_coefficients(pid, allk, set(akeys), pkeys, meta)
        metrics.update(st)
        try:
            _atomic_json(os.path.join(self.dopt_run, UPDATE_MARK), {"update": int(self.global_steps), "time": time.time()})
        except OSError as e:
            logger.warning("update mark not written: %s", e)
        with self._acc(timing_raw, "update_actor"):
            um = self._pair_update(pid, allk, allt, n_pairs=len(allk))
        metrics.update({k: float(v) for k, v in um.items() if isinstance(v, (int, float))})
        a_resp = sum(int((e.get("dopt") or {}).get("think_tokens") or 0) + int((e.get("dopt") or {}).get("answer_tokens") or 0)
                     for e in aefs)
        a_prm = sum(int((e.get("dopt") or {}).get("prompt_len") or 0) for e in aefs)
        p_tok = sum(len(p["prompt_ids"]) + len(p[sd]["ids"]) for p in P for sd in ("pos", "neg"))
        metrics.update({"cbd/pairs": float(len(P)), "cbd/batch": float(b), "cbd/batches": float(len(batches)),
                        "dopt/update_skipped": 0.0, "cbd/rows": float(len(allk)),
                        "cbd/anchor_resp_tokens": float(a_resp), "cbd/anchor_prompt_tokens": float(a_prm),
                        "cbd/pair_tokens": float(p_tok), "cbd/total_tokens": float(a_resp + a_prm + p_tok)})
        for f in sorted({p["family"] for p in P}):
            metrics[f"cbd/pairs_{f}"] = float(sum(1 for p in P if p["family"] == f))
        self._cbd_metrics = dict(metrics)
        return KVBatchMeta(partition_id=pid, keys=allk, tags=allt)

    def _cbd_coefficients(self, pid: str, keys: List[str], anchors: set, pkeys: List[str], meta: List[dict]) -> dict:
        data = tq.kv_batch_get(keys=keys, partition_id=pid,
                               select_fields=["old_log_probs", "ref_log_prob", "response_mask"])
        nested_mask = data["response_mask"]
        pad = data.to_padded_tensor()
        m = pad["response_mask"].double()
        N = float(m.sum())                                   # the update's loss tokens (token-mean's divisor)
        lp, lr = pad["old_log_probs"].double(), pad["ref_log_prob"].double()
        idx = {k: i for i, k in enumerate(keys)}
        L = m.shape[1]
        adv = torch.zeros_like(m)
        riw = torch.zeros_like(m)
        n_anc = float(sum(float(m[idx[k]].sum()) for k in keys if k in anchors))
        for k in keys:
            if k in anchors:
                riw[idx[k]] = m[idx[k]] * (N / max(n_anc, 1.0))
        Z = 0.0
        W = []
        for i, p in enumerate(meta):
            ip, ineg = idx[pkeys[2 * i]], idx[pkeys[2 * i + 1]]
            zp, zn = int(p["pos"]["z_len"]), int(p["neg"]["z_len"])
            pos_z = m[ip, :zp].sum()
            pos_a = m[ip, zp:].sum()
            neg_z = m[ineg, :zn].sum()
            neg_a = m[ineg, zn:].sum()
            a_plus = float(pos_a)
            wp = torch.zeros(L, dtype=torch.float64)
            wn = torch.zeros(L, dtype=torch.float64)
            wp[:zp] = a_plus / float(pos_z) if float(pos_z) > 0 else 0.0
            wp[zp:] = 1.0
            wn[:zn] = a_plus / float(neg_z) if float(neg_z) > 0 else 0.0
            wn[zn:] = a_plus / float(neg_a) if float(neg_a) > 0 else 0.0
            wp, wn = wp * m[ip], wn * m[ineg]
            W.append((ip, ineg, wp, wn))
            Z += 2.0 * a_plus
        Z = max(Z, 1.0)
        ms, sg, dl, sp, sn = [], [], [], [], []
        for ip, ineg, wp, wn in W:
            s_pos = float((wp * (lp[ip] - lr[ip])).sum())
            s_neg = float((wn * (lp[ineg] - lr[ineg])).sum())
            mm = self.cbd_beta * (s_pos - s_neg)
            sig = 1.0 / (1.0 + np.exp(mm))                   # sigma(-m)
            adv[ip] = sig * self.cbd_beta * wp * N / Z
            adv[ineg] = -sig * self.cbd_beta * wn * N / Z
            riw[ip] = wp * N / Z
            ms.append(mm)
            sg.append(sig)
            dl.append(float(np.logaddexp(0.0, -mm)))         # -log sigma(m)
            sp.append(s_pos)
            sn.append(s_neg)
        out = TensorDict({"advantages": response_to_nested(adv.float(), nested_mask),
                          "returns": response_to_nested(adv.float().clone(), nested_mask),
                          "rollout_is_weights": response_to_nested(riw.float(), nested_mask)}, batch_size=len(keys))
        tq.kv_batch_put(keys=keys, partition_id=pid, fields=out)
        # pair rows: replay marker in the actor and reference log-probs (losses.py dopt_cbd; KL 0 on them)
        pd = tq.kv_batch_get(keys=pkeys, partition_id=pid, select_fields=["response_mask"])
        pm = pd.to_padded_tensor()["response_mask"].float()
        full = torch.full_like(pm, REPLAY_LP)
        tq.kv_batch_put(keys=pkeys, partition_id=pid, fields=TensorDict(
            {"old_log_probs": response_to_nested(full, pd["response_mask"]),
             "rollout_log_probs": response_to_nested(full.clone(), pd["response_mask"]),
             "ref_log_prob": response_to_nested(full.clone(), pd["response_mask"])}, batch_size=len(pkeys)))
        return {"cbd/dpo_loss": float(np.mean(dl)) if dl else 0.0, "cbd/margin_mean": float(np.mean(ms)) if ms else 0.0,
                "cbd/sigma_mean": float(np.mean(sg)) if sg else 0.0, "cbd/S_pos_mean": float(np.mean(sp)) if sp else 0.0,
                "cbd/S_neg_mean": float(np.mean(sn)) if sn else 0.0, "cbd/Z": Z, "cbd/N_tokens": N,
                "cbd/N_anchor_tokens": n_anc}

    def _cbd_step_end(self):
        rate = float(getattr(self, "_cbd_rate", 0.0))
        self.cbd_rates.append(rate)
        rec = {"step": int(self.global_steps), "mode": "cbd1", "think_budget": rate,
               "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        rec.update({k: v for k, v in (getattr(self, "_cbd_metrics", None) or {}).items()
                    if str(k).startswith(("cbd/", "actor/"))})
        try:
            with open(os.path.join(self.dopt_run, "progress.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        except OSError as e:
            logger.warning("progress.jsonl not written: %s", e)
        last = self.cbd_rates[-2:]
        if len(last) == 2 and all(x > self.cbd_think_line for x in last):
            _atomic_json(os.path.join(self.dopt_run, "STOP_REQUEST"),
                         {"rule": f"anchor think-budget rate > {self.cbd_think_line} on two updates in a row",
                          "rates": last, "update": int(self.global_steps), "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
            logger.warning("cbd1 think stop at update %d: rates %s", self.global_steps, last)
            self.total_training_steps = self.global_steps   # fit() leaves its loop after this step (checkpoint saved)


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
