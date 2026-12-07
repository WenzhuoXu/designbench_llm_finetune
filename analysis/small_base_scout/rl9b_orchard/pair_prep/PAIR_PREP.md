# 9B same-state pair mode: prepared, not installed (2026-12-07)

The coordinator's 15:35 order, second method:

> "the same-state pair mode for the 9B with (i) a per-cell floor on the return difference that forms a pair … (ii) lr 1e-5, no warm-up, (iii) a read-through of its never-executed path (trainer.py ~628-706, trigger.json handling) with the 9B overlay, reference = adapter off = merged_run3."

Scope: method and data only.

## Where things are on Orchard

| Item | Path | md5 |
|---|---|---|
| code (impl_r3 + 4 files changed + 1 added) | `/project/community/wxu2/dopt_b1_9b/impl_pair` (`MD5SUMS` in the dir) | MD5SUMS d9a86441 |
| `dopt_rl/pairs.py` | per-cell floor in `choose_pairs` | e215172e |
| `dopt_rl/trainer.py` | loads the floor; adds the cell to each branch row; logs floor metrics; writes the update mark once per round | d265775f |
| `configs/b1_9b.yaml` | r3's yaml (f3f8d4b6) + `dopt.pair_dr_floor: null` + header/comments | b25d5615 |
| `configs/pair_floor_9b.json` | the frozen floors | de5e204e |
| `scripts/b1_stage_9b.sh` | pair-phase overrides: lr 1e-5, `lr_warmup_steps=-1`, `dopt.pair_dr_floor` | adfb99bd |
| chain stage | `/project/community/wxu2/dopt_sft/pending/54_b1_9b_pair.sh` (not in stages) | aead8460 |
| floor measurement | `dopt_b1_9b/pair_prep/pair_floor_9b.py` → `measure/pair_floor.json`, `measure/pair_floor_proposed.json` | 7757389b → eb8c13f7, fb425d4f |
| compose check | `dopt_b1_9b/pair_prep/compose_pair.py` | b558f1aa |

Run settings:
- run dir: `dopt_b1_9b/run3pair`
- pool: `pool_r3_9b`, the same as r3
- Drive: `gdrive:dopt_backup/orchard/project/dopt_b1_9b/run3pair`, taken from the run dir's name by `ckpt_backup_loop.sh`

## The method as built

| Part | What it is |
|---|---|
| Start | merged_run3 plus a fresh LoRA (r 64 / alpha 128, B = 0), with a fresh optimizer and a fresh sampler. |
| Reference | veRL's stock adapter-off pass (`no_lora_adapter`), which gives merged_run3. |
| Pairs | At most one pair per prefix draw. It is the largest R difference between siblings with different branch decisions, and the chosen sibling must be valid. New here: that difference must reach the cell's floor (cell = family\|phase0). |
| Loss | `softplus(-70 (rho_c - rho_r)) + 1.0 × chosen NLL`, written as gpg rows (`pairs.py`). |
| Steps | One optimizer step per chunk of up to 64 pairs (a remainder under 32 joins the previous chunk). |
| Optimizer | lr 1e-5 constant, no warm-up, betas [.9, .95], grad clip 1.0. |
| Round 1 | run2's update-1 branch rows: `run2/fallback/update1_branch_rows.pt`, md5 477a00c7, 512 j = 0 rows. They were sampled from merged_run3 + B = 0 LoRA, which is exactly this run's start. Stage 54 copies them and writes `trigger.json` (mode pair), so the GPG phase is skipped. |
| Later rounds | Four siblings per prefix, with run2's agent loop, reward, repair continuation and sampler, on pool_r3_9b. |

## (i) Floor on the R difference that forms a pair

Two "median positive gain" readings were computed per cell (`pair_floor_9b.py`):
- **pos_diff**: the median R difference over every eligible ordered sibling pair.
- **pos_R**: the median R of the cell's j = 0 rows with R > 0.

Rows:
- **u1** = run2's update-1 branch rows, which is round 1 row for row.
- **u29** = run2's last cached rollout (`gpg_step29.pt`).

**Improve cells.** Floor = pos_diff at u1, rounded down to 4 significant digits.

**Repair cells.** Floor = 0.05, from the reward definition (`reward.py`):
- Reaching feasibility pays `C_P·V + C_F` (C_F = 0.5).
- Partial repair pays `0.5·ΔV`.
- So the repair differences fall in discrete clusters:
  - the one-call discount step `0.025 (1 + V) γ^c`;
  - feasibility vs not, about 0.5 or about 1.1 in T4.
- The cell medians fall inside those clusters:
  - T2/T3 repair .026/.025 is the discount step itself;
  - T4 repair .74 lies between the partial-repair mode and the feasibility mode, so it would drop feasible-vs-partial pairs (one at u29, dR .50).
- 0.05 sits in a gap in both cached rollouts: every removed repair pair is ≤ .044, and every kept one is ≥ .055.

| cell | floor | u1 pairs (= round 1) | kept | u29 pairs | kept |
|---|---|---|---|---|---|
| T1 improve | .01871 | 14 | 8 | 15 | 8 |
| T2 improve | .02253 | 19 | 15 | 20 | 14 |
| T3 improve | .007927 | 17 | 11 | 17 | 7 |
| T4 improve | .002925 | 18 | 12 | 25 | 20 |
| T1 repair | .05 | 10 | 6 | 8 | 6 |
| T2 repair | .05 | 9 | 6 | 10 | 6 |
| T3 repair | .05 | 9 | 5 | 8 | 5 |
| T4 repair | .05 | 9 | 7 | 5 | 4 |
| all | | 105 of 128 draws | 70 | 108 of 128 | 70 |

Pair dR ranges per cell at u1:
- T1 improve: .0007 to 1.18
- T4 improve: .00007 to .098

At u1, the pos_R reading would keep 52 of the 105 pairs.

## (ii) lr 1e-5, no warm-up

The pair phase passes these overrides (`b1_stage_9b.sh` run_phase):
- `dopt.mode=pair`
- `optim.lr=1e-5`
- `optim.lr_warmup_steps=-1`
- `dopt.pair_dr_floor=$IMPL/configs/pair_floor_9b.json`

The 27B text had lr 3e-5 with 7 warm-up steps. `lora_alpha` is no longer overridden; the yaml already has 128.

How veRL turns this into a schedule:
- `transformer_impl.py:513-526` uses `lr_warmup_steps`; when that is -1 it takes the ratio instead, and the yaml's ratio is 0.0. So warm-up is 0 steps.
- The scheduler is `get_constant_schedule_with_warmup`. With 0 warm-up steps, `lr_lambda(0) = 1`.
- The scheduler steps once per `update_actor` call (`engine_workers.py` `update_lr_scheduler` on the last mini-batch). In pair mode that is once per chunk of pairs, and the lr stays 1e-5 throughout.

Compose output: see "Compose check" below.

## (iii) Read-through of the pair path with the 9B overlay

**Entry and trigger.json**
- On the first start (no `trigger.json`, no `ckpt_pair`), stage 54:
  - copies the u1 rows (md5-checked);
  - writes `adv_scale.json` with S empty, so nothing is read from the 27B run;
  - writes `trigger.json` with mode pair, last.
- `b1_stage_9b.sh` reads mode = pair and goes straight to `run_phase pair`.
- In the trainer:
  - `on_init_end` requires mode pair, then runs the stock weight sync.
  - `_trigger_pending()` is false in pair mode. So `_save_checkpoint` saves every round (save_freq 1) to `ckpt_pair`, and `on_step_end` runs the stock weight sync.
- The GPG-side trigger branch (`_decide_trigger` choosing pair) is not on this route.

**Round 1** (trainer.py `prepare_step`, `_pair_step_once`)
- `prepare_step` returns `{}`, so nothing is generated.
- `on_sample_end` puts to sleep the replicas that the init sync woke.
- `_put_first_batch` does the same `list_of_dict_to_tensordict` + `kv_batch_put` round trip as `_put_cached_rollout`. That path ran on the 9B at run2's 14:57 restart: `run2/progress.jsonl` holds two step-29 records with identical values, the second from the replay.
- `_group_stats(session_level=True)` gives statistics from session G/R only: no advantage, no progress record, and the sampler does not observe the draws.
- 70 pairs → `chunks(70, 64)` → one chunk of 70, since the remainder of 6 joins the first. That is one optimizer step on 140 rows.

**Reference pass**
- Call chain: `_pair_logprob(ref=True)` → meta `no_lora_adapter` → `engine_workers.py:435, 457` `infer_batch` → `transformer_impl.py:1104` `disable_adapter` → `PeftModel.disable_adapter()` → merged_run3.
- `external_lib` is `dopt_rl.losses` only; `ref_adapter.py` is not imported.
- Each pass gets a fresh meta, so the flag never reaches another pass.
- Chunk 0 of round 1 copies ref into old: with B = 0 and eval mode (no dropout), the actor equals merged_run3.

**Coefficients**
- rho = masked mean over response tokens of (old − ref). The forced-close ids have mask 0.
- A_c = 70σ(−m) + 1 and A_r = −70σ(−m). In round 1, m = 0, so A_c = 36 and A_r = −35.
- Writing them uses `_write_scalar_adv`, the GPG path's writer.

**Update**
- `_pair_update` sends a fresh meta with global_batch_size = pairs and mini_batch_size = rows.
- `engine_workers.train_mini_batch` then runs one mini-batch and one optimizer step.
- `ppo_loss` (`workers/utils/losses.py:57-185`):
  - selects response_mask, old_log_probs and advantages; ref_log_prob is selected but unused, since use_kl_loss is false;
  - gets no rollout_is_weights;
  - `calculate_entropy` False means no entropy term.
- `dopt_gpg` is −A·log π with seq-mean-token-mean over global_batch_size. Its gradient equals the gradient of the mean pair loss; the derivation in `pairs.py` was re-done and holds.
- `bypass_mode` does not change the pair loss:
  - it acts only in the stock `_compute_old_log_prob` and `_compute_advantage` (`trainer_base.py:1642, 1767`), which pair mode does not call;
  - V1 never calls `apply_bypass_mode` (only `ray_trainer.py:1579` and `experimental/separation` do), so the loss stays `dopt_gpg`.

**After the step**
- `fit()` → `_compute_metrics` reads prompts, responses, response_mask, advantages, returns, rm_scores, num_turns, and tags min/max_global_steps.
- All of these are in the round-1 rows (kept with every field and tag) and in later rollout rows. It is the same field set as GPG in bypass mode.

**losses.py overlay**
- The mini-batch counter restarts on `update_mark.json`, which only GPG's `_update_actor` wrote.
- impl_pair writes the mark once per round, so `ppo_kl_mb<i>` is chunk i of the round.
- Each chunk's old log-probs are the actor at that step's own parameters, so `ppo_kl_mb*` reads the trainer/trainer floor, not policy movement.

**Rounds ≥ 2**
- Stock `_add_batch_to_generate`, then sample, then sleep.
- Pairs come from j = 0 rows; the other rows are cleared.
- The c4 statistics and the AdvScale record are still computed, as metrics only.
- Progress records are tagged `pair`. The stop rule decides on these records only, so a stop needs at least 72 rounds.

**Resume**
- `ckpt_pair` is written every round: LoRA, Adam, and the sampler in data.pt.
- Round 1 is reused only at global step 1. A stop during round 1 redoes it from the file.
- Pair mode has no rollout cache. A stop during a later round loses that round's generation; GPG reuses it.

**Sampler**
- No `sampler_after_update1.pt` exists, because run2's trigger chose GPG. The sampler therefore starts from pool_r3_9b as built (logged).
- Round 1's draws come from pool_v1_9b prefixes, all byte-identical in pool_r3_9b, and are not observed by the sampler.

**Temperature**
- The rollout samples at T 1.0 with top-p .95, top-k 20 and presence 1.5.
- Actor and reference are both scored at T 1 on the full softmax, the same on both sides of rho.

**Gradient scale** (an estimate, not measured)
- Round 1 has Σ|A|/global batch = 71, against r3's .072, about 1000×.
- Scaling run2's grad_norm (.0017–.0087) by that factor gives about 2–9, so clip 1.0 would bind on most steps.
- Adam normalises per parameter, so the step size is set by lr either way.

## Compose check

`compose_pair.py`, job 182866, composed `impl_pair/configs` with the pair phase's overrides.

| Group | Result |
|---|---|
| dopt | mode pair; pair_dr_floor = impl_pair/configs/pair_floor_9b.json; scale 70; nll 1.0; 64 pairs per step; T 1.0 |
| optimizer | lr 1e-05; warm-up steps -1 with ratio 0.0; constant scheduler; betas [0.9, 0.95]; clip_grad 1.0; weight decay 0.0 |
| LoRA | rank 64, alpha 128, adapter_path None, external_lib dopt_rl.losses, merge True |
| loss | dopt_gpg, seq-mean-token-mean, entropy_coeff 0, use_kl_loss False, rollout T 1.0 |
| ActorConfig | FSDPActorConfig / FSDPOptimizerConfig builds |
| schedule | 0 warm-up steps; lr at optimizer steps 1-4 = 1e-05, 1e-05, 1e-05, 1e-05 |

## Not verifiable without a GPU

- The adapter-off reference pass on the FSDP2 Qwen3.5 PeftModel. No reference pass has run on the 9B or the 27B.
- Fused-kernel log-probs with `calculate_entropy` False.
- Memory and time of the reference, actor and update passes for one chunk (up to 95 pairs = 190 rows).
- The actual grad norm.
