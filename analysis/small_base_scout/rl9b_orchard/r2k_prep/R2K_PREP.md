# 9B RL run2k: run2's recipe + KL 0.05 to the SFT start, continued from run2 step 24 (prepared 12-07, not installed)

Scope: method and data only. **Nothing is installed in stages.** run2 and its files are untouched (read only).

## Files (Orchard `/project/community/wxu2`)

| where | what | md5 |
|---|---|---|
| `dopt_sft/pending/57_b1_9b_r2k.sh` | stage file (local `chain/57_b1_9b_r2k.sh`), `bash -n` OK | ce19c571 |
| `dopt_b1_9b/impl_r2k/` | impl_r2 copy (no `__pycache__`), `MD5SUMS` (24 files; differs from impl_r2's in the config line only) | MD5SUMS e6238fd1 |
| `dopt_b1_9b/impl_r2k/configs/b1_9b.yaml` | local `overlay/configs/b1_9b_r2k.yaml` | 30beefc1 |
| `dopt_b1_9b/run2k/` | seeded 12-07 23:40; `SEED.md5` (27 files) checked by 57 before its first start; `md5sum -c` OK | SEED.md5 3ac9dcf0 |
| `dopt_b1_9b/run2k/adv_scale.json` | run2's S after update 24 (replayed) | 62877001 |
| `dopt_b1_9b/r2k_prep/build_run2k_seed.sh` | seed builder (ran on the login node: Drive download, copies, checks); log `build_run2k_seed.log` | b2fbc4c4 |
| `dopt_b1_9b/r2k_prep/replay_adv_scale.py` | adv_scale replay with two checks | fa3ffaf0 |
| `dopt_b1_9b/r2k_prep/div_by_update.py` | per-update divisor comparison (found update 29, below) | — |
| Drive `orchard/project/dopt_b1_9b/run2k/seed/` | adv_scale.json, trigger.json, progress.jsonl, SEEDED_FROM.json, SEED.md5, ckpt_backed.list (gbk.sh check=ok) | |

## What differs from impl_r2 / run2

1. `configs/b1_9b.yaml`, three keys in `actor_rollout_ref.actor` (plus the header comment); every other line is run2's (md5 bc51e26e):
   - `use_kl_loss` false → true
   - `kl_loss_coef` 0.05 (new; the line marked "SET HERE", a config value)
   - `kl_loss_type` low_var_kl (new; veRL's default)
2. Run dir `run2k` (Drive folder `orchard/project/dopt_b1_9b/run2k`, from the run dir's basename in `b1_stage_9b.sh`).
3. Start state = run2's global_step_24 instead of a fresh LoRA (below).

Unchanged: trainer.py 326a2421, adv.py 8e341b68 (estimator c, gain 1.0, β 0.2), losses.py 7eb47ad1, pool.py, agent_loop.py, reward.py, agent_loops_9b.yaml (two-call window), b1_stage_9b.sh 78b6d004, progress_rule.py, ckpt_backup_loop.sh; 128 starts × 4, ppo_mini_batch_size 384 (one optimizer step), lr 1e-5, seq-mean-token-mean, dopt_gpg, bypass_mode false, mix1 pool_v1_9b, SWITCH.env MODEL (merged_run3), save_freq 1, keep 2.

Hydra composition on the login node (`kl_prep/compose_r2kl.py`, run on impl_r2 and impl_r2k):
- impl_r2k: use_kl_loss True, 0.05, low_var_kl (dataclass accepts them), seq-mean-token-mean, need_reference_policy True, ref_in_actor True, use_kl_in_reward False, bypass False, mini-batch 384, lr 1e-5, dopt_gpg, adv c, resume_mode auto.
- impl_r2 composes as before (use_kl_loss False).

## Start state (run2k, seeded from run2 step 24)

| item | source | check |
|---|---|---|
| `ckpt_gpg/global_step_24/` (20 files: LoRA, Adam moments, extra_state = lr scheduler + RNG, per rank; fsdp_config, lora_train_meta, huggingface/, data.pt) | run2's Drive backup (12-07 12:33, check=ok then) | `rclone check` = Drive; the 6 actor files = md5s of the Orchard originals (the step-24 measurement's `ckpt_g24.md5`); data.pt byte-equal to run2's own `global_step_24/data.pt` (still on disk) |
| sampler + learner pool | `data.pt` (StatefulDataLoader state incl. `dataset_state`) | sampler update 24, 1,401 learner entries: the exact step-24 state, nothing rebuilt |
| `latest_checkpointed_iteration.txt` | 24 | veRL resume_mode auto loads step 24 and runs update 25 |
| `adv_scale.json` | replayed (below) | replay to update 41 = run2's file exactly (max \|dS\| 0); divisors = those logged at all 41 updates (max diff 4.4e-16) |
| `trigger.json` (gpg, decided at update 1), `fallback/` | run2's | copied |
| `progress.jsonl` | run2's lines with step ≤ 24 | the progress rule sees updates 1–24 |
| `ckpt_backed.list` | 24 | step 24 is on Drive in run2's folder |

**adv_scale.json.** run2's file holds only the current S. AdvScale.update (adv.py:246-259) folds each update's per-cell ranges once per step, and trainer.py:307-317 logs exactly those ranges as `dopt/adv_range/<cell>`. S after update 24 = the EMA (β 0.2) from run2's seed (`impl_r2/configs/adv_scale_seed_9b_u1.json`) over the logged ranges of updates 1–24. Checks:
1. the replay over every logged update reproduces run2's current `adv_scale.json` S and steps;
2. the divisors of the replayed S equal `dopt/adv_div/<cell>` logged at every update (the divisors that update used).

Result: check 1 exact at update 41 (max |dS| 0.0); check 2 holds at all 41 updates (max diff 4.4e-16). 40 updates divided by S after the previous update. Update 29 divided by S after 29 itself: the chain's USR1 stopped run2 at 14:45 inside update 29, after its ranges were folded, and the 14:57 resume (from step 28) replayed update 29 from the cached rollout with that S (`run2/LOG.txt` lines 21, 24; the one-update-ahead case in KL_PREP.md). It is after step 24 and does not change S after 24.

S after update 24 (gain 1.0, β 0.2, steps 1–24): T1|improve .15698, T2|improve .10923, T3|improve .05247, T4|improve .11351, T1|repair .59581, T2|repair 1.06545, T3|repair .98477, T4|repair 1.64624. run2k's update 25 divides by the same S as run2's update 25 did.

No rollout is cached for update 25: run2k generates it.

## KL hazard check for this code path (bypass_mode false): holds

Order in `_step_once` (veRL 4f8f090a, v1/trainer_base.py:583-592): balance → old_log_prob (step 4) → ref (step 5) → advantage (7) → update (9).
1. **Old-log-prob pass** (1652-1669): sets extra_info calculate_entropy True, compute_loss False, temperature; the actor's `compute_log_prob` writes `log_probs`/`entropy`; the trainer stores `old_log_probs` and `entropy` and returns the meta of that put.
2. **Reference pass** (1696-1719): updates that meta's extra_info (calculate_entropy False, compute_loss False, temperature, `no_lora_adapter` True); the same `compute_log_prob` runs inside `disable_adapter()` and overwrites `log_probs`; the trainer stores them as `ref_log_prob`. `old_log_probs` is a separate field, so it is kept.
3. **Our `_compute_advantage`** (impl trainer.py:444-457) returns a meta with `fields` from its own advantages put (every stored field, so `old_log_probs` and `ref_log_prob`) and `extra_info=dict(batch.extra_info)`, so `no_lora_adapter` and `compute_loss` ride into the update meta.
4. **`_update_actor`** (1851-1865) overwrites calculate_entropy and temperature and adds the mini-batch keys. Worker side: `update_actor` → `train_mini_batch` → `train_batch` (engine_workers.py:765-767, 275-412); `no_lora_adapter` and `compute_loss` are read only in `infer_batch` (433-435, 457), which the update path never calls. The update runs with the adapter on.
5. **Loss**: `ppo_loss` (workers/utils/losses.py:101-102, 171-182) adds `0.05 × agg_loss(k3, response_mask, seq-mean-token-mean, global_batch_info)` to dopt_gpg; no losses.py change.
6. **Reference** = merged_run3 with the RL LoRA off (rank 64 → ref_in_actor; no reference model loaded), T 1.0. Unlike a fresh start, the adapter at step 24 is not zero, so the KL is nonzero from update 25.

**Relative size at 0.05** (KL_PREP.md §5 numbers): per token, KL gradient / gpg gradient = 0.05 × (1 − e^−δ)/|A|, δ = log π − log π_ref. With run2's mean |A| ≈ .056 on trained rows this is ≈ 0.9 × (1 − e^−δ): about 0.09 at δ = 0.1 and 0.57 at δ = 1 (0.001 gave 1.8% × δ).

## Time per update

run2, updates 25–39 (train_gpg.log): step 2,213–2,476 s; gen 681–848 s; old_log_prob 286–330 s; update_actor 1,166–1,332 s; save 13–18 s; weight sync 16–18 s. (Update 40: 2,781 s, gen 982 s.)
The reference pass is one more forward over the same rows at the same token budget, without entropy: ≈ 286–330 s.
**Expected: ≈ 2,500–2,800 s ≈ 42–47 min per update** (run2's 37–41 min + ≈ 5 min).

## Install (for the coordinator)

1. `touch /project/community/wxu2/dopt_b1_9b/run2/STOP_REQUEST`; wait for "B1 finished by the progress rule" in `run2/LOG.txt` (≤ ~10.5 min).
2. Clean up leftover Ray/vLLM processes as in `kl_prep/KL_PREP.md` (srun --overlap into the chain job, pkill the trainer's session, check nvidia-smi is empty).
3. `cp pending/57_b1_9b_r2k.sh stages/.57_b1_9b_r2k.sh.tmp && mv stages/.57_b1_9b_r2k.sh.tmp stages/57_b1_9b_r2k.sh`.
57 checks SWITCH.env, merged weights, impl_r2k's MD5SUMS and KL keys, the pool, then `run2k/SEED.md5` once, and execs b1_stage_9b.sh. Changing the coefficient before the first start: edit `impl_r2k/configs/b1_9b.yaml` (temp name + mv), then regenerate `impl_r2k/MD5SUMS`.

## Not verifiable without a GPU

- That the adapter-off pass under FSDP2 with offload returns merged_run3's log-probs, and its time and peak memory (estimated above from the old_log_prob pass).
- The size of `actor/kl_loss` at update 25 (the step-24 adapter's distance from merged_run3) and the KL term's share of the batch gradient at 0.05.
- The resume from the seeded directory on this node (same files and code as run2's in-place resumes; the 27B resumed in place three times on this checkpoint layout).
