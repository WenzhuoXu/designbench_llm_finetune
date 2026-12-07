# 9B RL run2 — files, clip-balance numbers, stop path for stage 50 (2026-12-06 20:45)

Scope: method and data only.

## What run2 is

Restart from update 0 with a smaller step (coordinator 12-06 20:35).

- **Unchanged from run1:** start weights `merged_run3`, pool `pool_v1_9b`, a fresh LoRA, fresh optimizer and sampler state, estimator c, the `dopt_gpg` loss, trainer-side old log-probs.
- **Run dir:** `dopt_b1_9b/run2`. run1 is kept as the record.
- **Drive backup folder:** `gdrive:dopt_backup/orchard/project/dopt_b1_9b/run2`.

| | run1 | run2 |
|---|---|---|
| `ppo_mini_batch_size` (x n 4) | 96 (384 rows; 3 optimizer steps per update for 777-803 trained rows) | 384 (1,536 rows = the most an update can hold: 128 prefixes x 4 siblings x (k+1 = 3) decisions, so always one step) |
| lr | 2e-5 | 1e-5 |
| alpha / r, betas, warm-up, grad clip | 128 / 64, [.9, .95], none, 1.0 | same |
| adv_scale seed | the 27B's S, gain 2.1 | run1 update 1's own ranges, gain 1.0 |

The coordinator suggested a mini-batch size of 256 (1,024 rows). 384 is used instead because an update with more than 1,024 trained rows would otherwise split into a 1,024-row step plus a second step that is mostly padding. Adam would still take a full-size move on that second step.

The batch is padded to a multiple of 1,536 rows (`padding_utils.upsample_batch_to_divisible_size`). This adds about 750 rows of 128 tokens each, all with zero advantage.

Memory per micro-batch is unchanged:
- `use_dynamic_bsz` is on, with 32,768 tokens per GPU.
- `forward_backward_batch` drops each micro-batch's model output (`transformer_impl.py:772-776`).
- run1's peak was 30.4 of 80 GB.

### Monitors with one step per update

- **`actor/ppo_kl_mb0` and `clipfrac_mb0`:** these are the only mini-batch metrics left. They are taken before the step, so they are the trainer/trainer floor (run1: clipfrac about .010-.017%, kl about 1e-5).
- **mb1 and mb2:** no longer exist.
- **The lr rule's D (`clipfrac_mb2 - clipfrac_mb0`):** has no input. The pipeline has no other readout of one step's policy movement, because the next update recomputes its old log-probs after the step, on new rollouts.
- **What still shows the effect of each step:** the per-update behaviour metrics: `dopt/think_end/*`, `dopt/invalid_frac`, entropy, and `dopt/progress_fixed`.
- **`update_mark.json`:** still written once per update. `losses.py` resets the index to 0 at every mark and reports only mb0.

## Re-centring after the clip: not added

The numbers below come from run1's stored rows:
- **Update 6:** all 988 rows, from `rollout_cache/gpg_step6.pt`, hard-linked to `r2_prep/` before rotation.
- **Update 1:** the 512 kept branch rows in `fallback/update1_branch_rows.pt`. Only j = 0 is stored there, with rtg = the session's discounted return R.

Script: `clip_balance.py`. It mirrors `adv.py`, and its advantages match `dopt_b1c_advantages` row by row.

| | update 6, run1 settings (S after 5 updates, gain 2.1) | update 6, run2 settings (9B u1 S, gain 1.0) | update 1 branch rows, run2 settings |
|---|---|---|---|
| trained rows | 801 | 801 | 432 |
| rows clipped (upper / lower) | 4 (2 / 2) | 3 (2 / 1) | 5 (2 / 3) |
| sibling groups off zero sum | 4 of 128 | 3 of 128 | 3 of 128 |
| positive mass removed / total | .341 / 16.13 (2.1%) | .400 / 17.31 (2.3%) | 2.35 / 18.02 (13%) |
| negative mass removed / total | .236 / 16.13 (1.5%) | .059 / 17.31 (0.3%) | 2.91 / 18.02 (16%) |
| net return term after clip | -0.220 | -0.341 | +0.565 |
| signed mean A (trained) | -.00034 | -.00049 | +.0013 |
| mean \|A\| (trained) | .094 | .054 | .077 |
| signed / mean \|A\| | -0.4% | -0.9% | +1.7% |
| with re-centring: mean A / mean \|A\| | -.00006 / .093 | -.00006 / .053 | 0 / .076 |

The clip moves the batch's signed mean by 2% of mean |A| or less, and the sign is opposite in the two updates. The net is not negative, so the estimator stays as it is. The leftover -.00006 is the validity term of singleton rows.

Under run2's seed, mean |A| over trained rows is about .054 (gain 1.0), against run1's .077-.096 (gain 2.1). The validity term's relative weight therefore roughly doubles.

## Files and md5s (Orchard `/project/community/wxu2`)

- **`dopt_b1_9b/impl_r2/`:** a copy of `impl` without `__pycache__` or `.bak` files. Its `MD5SUMS` lists every file.
  - `configs/b1_9b.yaml`: `bc51e26eca5cafe5bef6ddd6058b42fe` (local `overlay/configs/b1_9b_r2.yaml`)
  - `configs/adv_scale_seed_9b_u1.json`: `ad9fa4d36cb08cb80a3b63d63a39ace2`
  - unchanged from impl: `trainer.py` 326a2421, `adv.py` 8e341b68, `losses.py` 7eb47ad1, `scripts/b1_stage_9b.sh` 78b6d004
- **`dopt_sft/pending/51_b1_9b_r2.sh`:** `786c9a6bbfbdd8011274864d3470c6e8` (local `chain/51_b1_9b_r2.sh`). Not installed.
  - It sets `DOPT_B1_9B_IMPL=impl_r2` and `DOPT_B1_9B_RUN=run2`.
  - On the first start it seeds `run2/adv_scale.json` from the 9B seed; `b1_stage_9b.sh` then skips its own 27B seed.
  - It refuses any path inside `dopt_b1/` (rc 9).
- Composed with Hydra exactly as the trainer composes it: `ppo_mini_batch_size` 384, n 4, lr 1e-5, betas [.9, .95], warm-up -1, clip 1.0, alpha 128, r 64, `dopt_gpg`, `bypass_mode` false, `adv_version` c.
- `impl/` and `run1/` are untouched.

## Stopping stage 50 and what its stop leaves

1. `touch /project/community/wxu2/dopt_b1_9b/run1/STOP_REQUEST`.
   - `b1_stage_9b.sh` checks for this file every 10 minutes, so the stop can take up to about 10.5 minutes.
   - On the stop, the stage sends `kill -TERM` and then, after 30 s, `-KILL` to the trainer's process group (pgid = the trainer pid, 873346).
   - It then touches `run1/DONE`, logs "B1 finished by the progress rule" in `run1/LOG.txt`, and exits 0. The chain marks `50_b1_9b` as done.
2. **What the group kill does not reach.** Every Ray actor runs in its own process group (pgid = its own pid) inside the trainer's session, sid 873346. Measured at 20:33:
   - DoptTaskRunner 877909 and TransferQueueController 878262
   - 4 x WorkerDict 879010-879013: the FSDP trainer, 37-41 GB per GPU during the update
   - 4 x vLLMHttpServer 879948-879951, each with a VLLM::EngineCore (880569/76/83/90) and a VLLM::Worker (880712-17)
   - 48 x ray::IDLE

   The group kill reaches only the driver, gcs_server, raylet, the dashboard and its agents. Ray actors usually exit when the raylet dies, but the vLLM EngineCore and Worker children can stay behind; those are the orphans the 27B's stop left.

   The Ray tmp dir `/tmp/rb1_181351_gpg` also stays, because the stop path exits before its `rm -rf`. A run2 started in the same chain job would reuse that path.
3. **Clean-up, after "B1 finished" appears.** The chain then idles, polling once a minute for up to 60 minutes. Run on the node:
   `srun --overlap --jobid 181351 -N1 -n1 bash -c 'pkill -TERM -s 873346; sleep 30; pkill -KILL -s 873346; sleep 5; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader; rm -rf /tmp/rb1_181351_gpg'`
   - Session 873346 holds exactly run1's trainer and all its Ray and vLLM processes. `b1_stage_9b.sh` and the chain run in session 789910.
   - An empty compute-apps list means the four GPUs are free.
4. **Install 51:** copy `pending/51_b1_9b_r2.sh` to `stages/51_b1_9b_r2.sh` by temp name + mv. The chain starts it within 60 s.
   - Install it only after step 3. If 51 is in `stages/` when 50 exits, the chain starts it at once, while the orphans may still hold GPU memory.
