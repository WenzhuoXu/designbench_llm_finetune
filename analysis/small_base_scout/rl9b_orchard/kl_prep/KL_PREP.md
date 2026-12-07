# 9B RL run2kl: run2 resumed with a KL term to the SFT start (prepared 2026-12-07, not installed)

Scope: method and data only.

## What it is

- **Resume, not restart.** run2kl starts from run2's newest checkpoint: the LoRA, the Adam moments, the lr scheduler, the RNG and the sampler (`data.pt`), through veRL `resume_mode: auto`.
- **What changes:** three keys in `actor_rollout_ref.actor`:
  - `use_kl_loss: true`
  - `kl_loss_coef: 0.001`
  - `kl_loss_type: low_var_kl`
- **What stays as in run2:** one optimizer step per update (mini-batch 384 × n 4), lr 1e-5, alpha 128 / r 64, estimator c, `dopt_gpg`, `bypass_mode` false.
- **Where the coefficient comes from:**
  - `analysis/dopt_b1/lr_lit.md:26` (L2): veRL's own LoRA example, `examples/tuning/lora/run_qwen3_8b_fsdp.sh`, Qwen3-8B with FSDP, "KL loss 0.001 (low_var_kl)".
  - The same value is DeepSeek-R1's (`lr_lit.md:52`, F1) and veRL's default (`verl/trainer/config/actor/actor.yaml:113`, :116).

## Code path, from the reference pass to the loss (veRL 4f8f090a, `/project/community/wxu2/repo_verl`)

1. **The reference is the SFT start, and no extra model is loaded.**
   - LoRA rank 64 sets `ref_in_actor` (`v1/trainer_base.py:238`). The worker role stays `ActorRollout` (805), so no reference engine is built and no extra weights are loaded (`engine_workers.py:580` builds one only for a role containing "ref").
   - `use_reference_policy` becomes true (`trainer/ppo/utils.py:79`), so `_step_once` runs step 5, `_compute_ref_log_prob` (`trainer_base.py:589-592`). This comes after old_log_prob (step 4) and before the advantage (step 7) and the update (step 9).
   - `_compute_ref_log_prob` (1696-1719) sets `no_lora_adapter: True` and calls the actor's `compute_log_prob`. `infer_batch` pops the flag and runs the forward inside `engine.disable_adapter()` (`engine_workers.py:435, 457`), which is PEFT's `disable_adapter()` (`transformer_impl.py:1104-1105`).
   - The base weights are merged_run3: the merge used for the vLLM sync restores them from a CPU backup afterwards (`fsdp_utils.py:1061-1089`, used at `transformer_impl.py:1080`). The reference is therefore merged_run3 with the RL adapter off, which is the SFT start.
   - The pass runs at the rollout temperature, 1.0, as the old_log_prob pass does.
2. **ref_log_prob is in the field list that reaches the actor update. This is where the "advantages" failure came from.**
   - The workers read only the fields named in the meta's `fields` (`transferqueue_utils.py:309-313`).
   - `_compute_ref_log_prob` stores `ref_log_prob` with `kv_batch_put` but returns the incoming meta unchanged, whose `fields` were fixed at the old_log_prob put.
   - Our `_compute_advantage` (trainer.py 326a2421, lines 444-457) builds the update meta's `fields` from its own `kv_batch_put`. TransferQueue documents that put's `fields` as "all persisted fields for the written samples" (`transfer_queue/interface.py` `kv_batch_put`).
   - run2's 17 updates show this in practice: old_log_probs, stored by an earlier put, reached `update_actor` through exactly this meta.
   - The ref put comes before the advantages put, so `ref_log_prob` is in the list.
   - Where a missing field would fail: `workers/utils/losses.py:101-102` selects `ref_log_prob` only if it is present, and :173 reads it when `use_kl_loss` is on.
   - No code change is needed. trainer.py, adv.py, losses.py and b1_stage_9b.sh are byte-identical to run2's.
3. **Flags left over from the reference pass have no effect on the update.**
   - The reference pass's `extra_info` (`no_lora_adapter: True`, `compute_loss: False`) is copied into the update meta by our `_compute_advantage`.
   - Neither key is read on the training path: `train_mini_batch` and `train_batch` (`engine_workers.py:275-412`) and the engine's micro-batch reads (`transformer_impl.py` `get_non_tensor_data`) never use them. Only `infer_batch` reads them (:433-435).
   - `calculate_entropy`, `temperature` and the distillation flags are overwritten by `_update_actor` (`trainer_base.py:1851-1865`).
   - Each update starts from a fresh meta: the replay buffer, or the cached-rollout path.
4. **How the KL enters the loss** (`workers/utils/losses.py:171-182`):
   - `kld = k3 = exp(ref - logp) - (ref - logp) - 1`, with the log-ratio clamped to ±20 and k3 to [-10, 10] (`core_algos.py` `kl_penalty_forward`).
   - `kl_loss = agg_loss(kld, response_mask, seq-mean-token-mean, global_batch_info)`, then `policy_loss += 0.001 × kl_loss`.
   - `seq-mean-token-mean` (`core_algos.py` `agg_loss`) works in two stages:
     - **Within a row:** a token mean of k3 over that row's `response_mask` tokens, which are the ~2,500-2,800 generated thinking and action tokens of the decision.
     - **Across rows:** the sum of those means, divided by `global_batch_size` = 1,536.
   - Every decision's KL therefore weighs 1/1,536 whatever its length, exactly like its gpg term. A row with 2,700 tokens gives each token 1/(2,700 × 1,536).
   - Padding rows have `response_mask` 0 (`padding_utils.py:102`), so they add nothing to the numerator.
   - The gradient of k3 with respect to log π is `1 - π_ref/π ≈ δ` for small δ = log π − log π_ref.
5. **Relative size.**
   - Per token, the ratio of the KL gradient to the gpg gradient is `0.001 × (1 - e^-δ) / |A|`.
   - run2's mean |A| over trained rows is .044-.067 (mean about .056). The ratio is about 1.8% × δ, for example 1.1% at δ = 1.
   - Compared with the cited GRPO runs:
     - Those runs use z-scored advantages, mean |A| about 0.8-1.
     - There, 0.001 is about 15× weaker relative to the policy gradient than it is here.
     - The same relative strength would correspond to about 7e-5 here.
   - The KL pull points toward the reference on every row, while the gpg terms of siblings partly cancel. Its share of the batch gradient is therefore not given by the per-token ratio, and is not measured. `actor/kl_loss` and `actor/kl_coef` appear in the log from the first KL update.

## Extra time per update

- **The reference pass costs one more forward** over every row (trained + padding) with the adapter off. It has the same token budget as the old_log_prob pass (32,768 per GPU, SP 4, dynamic batch) and no entropy.
- **run2's old_log_prob pass took 254-307 s** at steps 11-17, so the reference pass adds about **4-5 min per update**, roughly +13% on run2's 32-39 min updates (`timing_s/step` 1,921-2,365 s). It appears as `timing_s/ref`.
- **The KL inside the update** adds only elementwise work. Memory stays at the old_log_prob pass's level, because it is an eval-mode forward with the same budget and no extra weights.

## Resuming: a copy, not the same run dir

- **run2 stays the record of its no-KL updates.**
- **The new run dir is `dopt_b1_9b/run2kl`.** `stages/52_b1_9b_r2kl.sh` seeds it on its first start:
  1. It requires `run2/DONE`, which means stage 51 has been stopped, so two trainers never write the same state.
  2. It copies, into `run2kl.seed.<pid>` and then renames with `mv`:
     - `ckpt_gpg/global_step_N`, checked byte for byte with `diff -rq` (N = run2's `latest_checkpointed_iteration.txt`)
     - `latest_checkpointed_iteration.txt`
     - `adv_scale.json`, `trigger.json` (mode gpg) and `fallback/`
     - `rollout_cache/gpg_step<N+1>.pt`, if run2 had already cached update N+1's rollout. That rollout was made by step N's weights, so the KL run's first update reuses it without generating. The cached sampler snapshot is restored, as on any crash-resume.
     - the `progress.jsonl` lines with step ≤ N
  3. It writes `ckpt_backed.list` = N, because step N is already on Drive in run2's folder, and `SEEDED_FROM.json`.
- **New checkpoints back up** to `gdrive:dopt_backup/orchard/project/dopt_b1_9b/run2kl`.
- **The adv_scale state may run one update ahead.** If run2 was stopped after computing update N+1's advantages, `adv_scale.json` already holds update N+1's ranges (EMA β 0.2). The replayed update N+1 then divides by that S. `AdvScale.update` does not fold the same step in twice (adv.py:249). This is the same as any resume in run2.
- **A same-dir resume** would instead need `run2/DONE` and `run2/STOP_REQUEST` removed, and would mix KL and no-KL updates in one record.
- **Precedent:** the 27B resumed in place three times with the same checkpoint layout (`save_lora_only`, veRL 4f8f090a): run1 LOG 12-04 21:38 from step 10, 12-05 03:17 from step 12, 12-06 14:55 from step 24.

## Files and md5s (Orchard `/project/community/wxu2`)

- **`dopt_b1_9b/impl_r2kl/`:** impl_r2 copied without `__pycache__` or `.bak` files. Its `MD5SUMS` differs from impl_r2's in one line only:
  - `configs/b1_9b.yaml`: `73476d2717ef652f2971c71c2d579ddd` (local `overlay/configs/b1_9b_r2kl.yaml`)
  - unchanged: `dopt_rl/trainer.py` 326a2421, `dopt_rl/adv.py` 8e341b68, `dopt_rl/losses.py` 7eb47ad1, `scripts/b1_stage_9b.sh` 78b6d004
- **`dopt_sft/pending/52_b1_9b_r2kl.sh`:** `53f01d7af7a334aabfae462ff7f22b1d` (local `chain/52_b1_9b_r2kl.sh`). `bash -n` passes. Not installed.
- **Hydra composition** (`kl_prep/compose_r2kl.py`, run on the login node exactly as the trainer composes):
  - impl_r2kl: use_kl_loss True, coef 0.001, low_var_kl. The ActorConfig dataclass accepts them, with seq-mean-token-mean.
  - need_reference_policy True, ref_in_actor True, use_kl_in_reward False, bypass False.
  - mini-batch 384, lr 1e-5, dopt_gpg, adv c, resume_mode auto.
  - impl_r2 composes as before, with use_kl_loss False.
- **Untouched:** impl_r2, run2 and stages/.

## Stop and install (stage 51 now: chain job 181351, trainer pid/pgid/sid 1153573)

1. **Request the stop:** `touch /project/community/wxu2/dopt_b1_9b/run2/STOP_REQUEST`.
   - The stage acts within about 10.5 min. It writes `run2/DONE`, and the chain marks 51 as done.
   - Any moment works. The resumed run repeats update N+1, without generation if run2 had cached its rollout.
2. **Clean up** after "B1 finished by the progress rule" appears in `run2/LOG.txt`. This kills the Ray actors and vLLM engine/worker processes that the group kill leaves behind:
   `srun --overlap --jobid 181351 -N1 -n1 bash -c 'pkill -TERM -s 1153573; sleep 30; pkill -KILL -s 1153573; sleep 5; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader; rm -rf /tmp/rb1_181351_gpg'`
   An empty list means the GPUs are free.
3. **Install 52:** copy `pending/52_b1_9b_r2kl.sh` to `stages/52_b1_9b_r2kl.sh` by temp name + mv. The chain starts it within 60 s.

## Not verifiable without a GPU

- That the adapter-off pass under FSDP2 with param offload returns merged_run3's log-probs. It is veRL's stock LoRA-reference path, but this stack has not run it for the 9B.
- The value of `kl_loss` at the resumed step and its share of the gradient.
- The reference pass's actual time and peak memory. They are estimated above from the old_log_prob pass.
- That `kv_batch_put`'s `fields` includes `ref_log_prob` at run time. This rests on the documented contract plus run2's evidence for old_log_probs.
- The resume from the copied directory. The copy is byte-identical, and the 27B resumed in place on the same code.
