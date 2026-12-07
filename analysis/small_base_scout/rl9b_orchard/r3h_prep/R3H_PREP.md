# 9B RL r3h (coordinator 12-07 16:50): files, read-through, pool, time estimates (2026-12-07 ~17:40)

Scope: method and data only. **Nothing is installed.**

What exists:
- Orchard `dopt_b1_9b/impl_r3h/` (code + configs, `MD5SUMS`, `md5sum -c` passes);
- Orchard `dopt_sft/pending/55_b1_9b_r3h.sh` (md5 67c6349f; not in stages);
- `pool_r3h_9b` on trace, with a Drive copy at `gdrive:dopt_backup/trace/scratch/dopt/b1/pool_r3h_9b` (the path 55 fetches).

What does not exist yet: `run3/` (created by the stage on its first start).

Not touched: run2 (stage 51 still running), impl_r2 / impl_r3, pool_r3_9b, pool_v1_9b, dopt_sft/stages, chain_v3.sh, dopt_b1, the drc RL dirs.

`pending/53_b1_9b_r3.sh` (the two-call r3) stays in pending as it was. 55 replaces it. Both use run dir `run3`, so only one of them can ever be installed.

## Pool (15:25 item 1): pool_r3h_9b

`pool_r3h_9b` = `pool_r3_9b` (sha1 f886c1c6, kept as built) without the 11 add-on T2 problems within one thickness point of a held-out NACA code.

- **Build.** trace job 780354 (`r3h_pool_trace.sh` 29718e84, `drop_pool_r3h.py` 4a9353f9).
- **Selection.** The dropped set is computed, not listed by hand:
  - an add-on problem (in pool_r3_9b, not in pool_v1_9b) of T2;
  - with the camber digits of a held-out code (from `vet_r3add.json` `heldout_groups_record`: 0417, 1214, 1510, 2415, 2515, 2518, 4313, 4518, 5509, 5517);
  - with a thickness one point away.
  - The script asserts that the result is exactly your list.
- **Dropped:**
  - T2_naca_0005 (0418)
  - T2_naca_0015 (2414)
  - T2_naca_0042, T2_naca_0050, T2_naca_0183 (2416)
  - T2_naca_0045 (4517)
  - T2_naca_0054, T2_naca_0214 (1511)
  - T2_naca_0092, T2_naca_0175 (4312)
  - T2_naca_0123 (2517)
  - That is one initial-state entry each, 11 entries.
- **pool_v1_9b's own T2 train problems in those groups stay.** Examples: T2_naca_0058 (4312) and T2_naca_0143 (2416). Held-out T2 therefore keeps the distance from train it has today.
- **Frozen.**
  - Every kept `pool.jsonl` line is the same bytes, in the same order, as in pool_r3_9b. No s_P is recomputed.
  - `family_units.json` is byte-identical to pool_v1_9b's (sha1 a083ed63).
  - `episodes/` holds hard links of pool_r3_9b's, minus the 11 dropped initial logs. All 882 referenced logs are present; no dropped log is present.

**pool_r3h_9b:** 8,436 entries, sha1 **f3c8d4d25a76eed74066c6a8e349ad714b34f95f**.

| | T1 | T2 | T3 | T4 | all |
|---|---|---|---|---|---|
| source base | 1,917 | 1,904 | 1,908 | 2,025 | 7,754 |
| source initial | 151 | 178 | 258 | 95 | 682 |
| of which add-on initial | 101 | 128 | 208 | 45 | 482 |
| problems | 151 | 178 | 258 | 95 | 682 |

By stratum (entries):

| stratum | T1 | T2 | T3 | T4 |
|---|---|---|---|---|
| improve c0 | 295 | 498 | 386 | 323 |
| improve c1 | 341 | 498 | 493 | 491 |
| improve c2 | 390 | 501 | 502 | 570 |
| improve c3 | 375 | 451 | 453 | 480 |
| repair c0 | 308 | 131 | 323 | 226 |
| repair c1 | 161 | 3 | 9 | 30 |
| repair c2 | 114 | – | – | – |
| repair c3 | 84 | – | – | – |

## Files and md5 (impl_r3h = impl_r3 with these files replaced or added)

| file | md5 | against impl_r3 |
|---|---|---|
| `dopt_rl/harness_worker.py` | 88b241f0 | the stop at the first feasible design is removed (`_Session.feasible_end`, `_next` "feasible", `op_step` :166-167) |
| `dopt_rl/reward.py` | 4f9aff72 | `call_reward`: the `phase0 == "repair"` → r = 0 branch is removed, so a feasible held state earns the improve formula for both phases; docstring gives the repair-origin level |
| `dopt_rl/agent_loop.py` | 2c630133 | `k_dec_max` from the agent-loop yaml (absent → k + 1 as before) |
| `dopt_rl/pool.py` | c00a909b | `FIX_SLOTS` / `LRN_SLOTS` / `FIX_PER_STRATUM` read from `data.dopt_fix_slots` / `dopt_lrn_slots` / `dopt_fix_per_stratum` (defaults = mix1's 16 / 16 / 2) |
| `dopt_rl/adv.py` | 96f0bcd0 | estimator h block, documentation only: h is `dopt_b1c_advantages` with existing arguments |
| `dopt_rl/trainer.py` | afbc6898 | `adv_version h`: branch only, up_cap None, min rows 12, self-seed; refuses h unless gamma = 1; clip-fraction metrics; progress tag `gpg_mix1_advh` |
| `configs/b1_9b.yaml` | f3386343 | see below |
| `configs/agent_loops_9b.yaml` | 1d0606b3 | `k_calls` 2 → 10, `k_dec_max` 20 |
| `configs/adv_scale_seed_9b_r3h.json` | 1c1f537d | S empty, steps [], beta 0.2, gain 1.0 |
| `scripts/*`, `losses.py`, `pairs.py`, `ref_adapter.py` | unchanged | `b1_stage_9b.sh` 78b6d004, `losses.py` 7eb47ad1 |

**`b1_9b.yaml` changes against r3:**
- `dopt.adv_version` h
- `algorithm.gamma` 1.0
- `data.train_batch_size` 64
- `data.dopt_k_calls` 10
- `data.dopt_fix_slots / dopt_lrn_slots / dopt_fix_per_stratum` 8 / 8 / 1
- `actor.ppo_mini_batch_size` 64
- `actor.loss_agg_mode` token-mean
- `actor.use_kl_loss` true, `kl_loss_coef` 0.05, `kl_loss_type` low_var_kl

**Unchanged (F):**
- LoRA r 64 / alpha 128, fresh, on merged_run3;
- lr 1e-5 constant, no warm-up;
- betas [.9, .95], clip_grad 1.0;
- bypass_mode true, calculate_entropy true, dopt_gpg;
- n 4, max_num_seqs 64.

**Checks run on Orchard** (preempt job 182870, `compose_r3h.py`):
- Every impl_r3h `.py` parses.
- `dopt_rl.adv` and `dopt_rl.reward` import.
- Hydra composes impl_r3h's config as the trainer does, and veRL's `FSDPActorConfig` accepts it:
  - token-mean;
  - use_kl_loss True, kl_loss_coef 0.05, low_var_kl;
  - mini-batch 64, train batch 64, gamma 1.0, adv_version h;
  - dopt_k_calls 10, slots 8 / 8 / 1.
- The agent loop reads k_calls 10 and k_dec_max 20.
- `need_reference_policy` is True, and ref_in_actor applies (lora_rank 64).
- impl_r3 composes as before.

**What 55 does:**
1. IMPL = impl_r3h, RUN = run3, POOL = `$R9/pool_r3h_9b` (else fetched from Drive `trace/scratch/dopt/b1/pool_r3h_9b`).
2. It checks `adv_version: h` and `k_calls: 10`.
3. On the first start it writes `run3/adv_scale.json` from the S-empty seed.
4. It `exec`s impl_r3h's `b1_stage_9b.sh`. Checkpoints go to Drive `orchard/project/dopt_b1_9b/run3`.

## A. Long continuation from each start state

**Code path.**
- The agent loop opens the harness session with `k_calls = 10` and `k_dec_max = 20`.
- `_next` (harness_worker.py) ends a continuation at:
  - `ep.done` (the 40-call budget is used up: "to the end of the budget if fewer remain");
  - 10 counted calls;
  - 20 decisions;
  - a prompt that cannot fit.
- There is no feasible stop any more.

**Why `k_dec_max` is 20.**
- The old cap k + 1 = 11 would end a continuation that makes two free revisits before its 10th counted call.
- Measured episodes run about 42 decisions per 40 calls.
- 2 H bounds the rows per session as the old cap did.

**Training targets.**
- Only j = 0 is trained: estimator h gives rows at j ≥ 1 A = 0, and the filter removes them before any model pass.
- They are sampled by the same policy, in the same session, at T 1.0 with presence 1.5.
- The j = 0 row's return is its reward-to-go at gamma 1, i.e. the sibling's G = Σ_j r_j over the whole continuation.

**Repair-origin return: the check you asked for** (reward.py docstring).
- **Infeasible side.**
  - V_held is the minimum over held designs, so it is non-increasing, and `max(0, ·)` never binds.
  - The rewards sum to C_P·(V(start) − V(last infeasible)).
  - It telescopes with L = −C_P·V.
- **Entering feasibility.** r = C_P·V(before) + C_F. With the infeasible side this totals C_P·V(start) + C_F.
- **Feasible side.**
  - The held state is the incumbent, which never gets worse, so gain ≥ 0 and `max(0, ·)` never binds.
  - The rewards sum to C_O·(q(end) − q(first feasible))/s_P, with the sign set by direction.
  - It telescopes with L = C_F + C_O·(q − q(first feasible))/s_P.
- **Total:** C_P·V(start) + C_F + C_O·(objective gained after feasibility)/s_P. This is your expression.
- **No transition pays less than staying infeasible.**
  - Staying infeasible pays C_P·(V(before) − V(after)), which is at most C_P·V(before) because V ≥ 0.
  - Entering feasibility pays C_P·V(before) + C_F, which is strictly more.
  - After feasibility every reward is ≥ 0, and the feasible state is never lost (the incumbent is held).
- **Across the boundary the total depends on the path.**
  - The feasible-side level is measured from the first feasible incumbent q(ff).
  - Take two continuations that end at the same incumbent. One whose first feasible design is worse, and which then improves it, earns C_O·(q(ff, direct) − q(ff, worse))/s_P more than the one that reaches the final design at its first feasible call.
  - Within one side nothing of the kind exists, as in r3.
- **Improve-origin:** unchanged. The return telescopes to L(end) − L(start).

**"To the end of the episode" variant.** It is the same code with these overrides:
- `agent_loops_9b.yaml` `k_calls 40`, `k_dec_max 80`;
- `data.dopt_k_calls 40`.

It is not built as a separate config.

## B. Update size, the pool after H calls, time

**Update size.**
- 64 start states × 4 siblings = 256 sessions per update, all in flight at once: 64 per vLLM replica = `max_num_seqs`.
- At most 256 trained rows (the j = 0 rows with |A| > 1e-12), padded to 256, in one optimizer step (`ppo_mini_batch_size` 64 × n 4).

**Sampler at 64 starts.**
- mix1's constants were set for 32 draws per family (16 fixed + 16 learner, 2 reserved per target stratum).
- r3h draws 16 per family. With 16 / 16 / 2:
  - every draw would fall in fixed slots 0–15;
  - all of those are reserved slots (8 strata × 2);
  - so no learner start would ever be drawn.
- r3h sets 8 / 8 / 1. That keeps mix1's halves and gives one reserved fixed start to every target stratum:
  - T1 has 8 target strata;
  - T2, T3 and T4 have 6 each, plus 2 surplus fixed slots by UCB.
- Everything else is unchanged: UCB, retirement, the learner caps 64 per stratum / 4 per cell, and age 24.

**Learner end states after H calls.**
- **Admission rule.** An end state is admitted as a learner prefix only if the episode is not done and a further k calls fit:
  - `op_end`: `ep.B − ep.calls ≥ k`, plus the prompt fit;
  - `_admit`: `B − end_calls ≥ data.dopt_k_calls`;
  - one end state per draw, uniform over the eligible siblings.
- **The ≤ 20 rule.**
  - The feasibility note's "≤ 20" was this rule at k = 20.
  - At k = H = 10 it becomes end_calls ≤ 30.
- **Which call bins they enter.**
  - Starts in c0 (0–9) end at 10–19 and enter c1.
  - Starts in c1 (10–19) end at 20–29 and enter c2.
  - c3 receives only end states at exactly 30: a start at call 20 that used all 10 calls, or a session cut short by the decision cap or an overflow.
  - Starts at calls 21–39 end past 30 or at the budget, and are never admitted.
- **So the learner half feeds c1 and c2.** The learner c3 arm stays nearly empty, and c3 is drawn from fixed entries. Those have 2–10 calls left and run to the end of the budget.
- **Phase.** With the feasible stop gone, a repair start that becomes feasible enters an improve stratum (`phase_end`).
- **To the end of the episode.** No end state ever has 40 calls left, so the learner half stays empty. Each family's 8 learner slots hand over to fixed draws (UCB over the fixed arms).

**Measured rates** (run2, `gen_profile.py`, Orchard job 182872, steps 25–29, 512 sessions per step, 2,332 decisions at j ≥ 1):
- **Latency.** The duration of a decision (wall_s difference within a session) fits 10.5 s + 0.448 s × sessions in flight.
- **Calibration.** That model, fed run2's own per-session decision counts, gives 618–673 s against run2's measured 658–744 s, so it is 2–11% low.
- **The r3h start mix** (fed to the same model):
  - the 50-draw sample uses pool_v1_9b's per-stratum `remaining`;
  - learner starts have ≥ 10 calls left;
  - decisions = counted calls × 1.05 (42 per 40 calls), capped at 2 H.

| | H = 10 | to the end of the budget |
|---|---|---|
| decisions generated per update | ≈ 2,470 | ≈ 6,090 |
| rows trained per update | ≤ 256 | ≤ 256 |
| gen (model 20.3 / 53.2 min, × 1.02–1.11 calibration, × 1.05 free decisions) | **≈ 22–24 min** | **≈ 57–62 min** (p90 of the start draw 56 min model → 65 min) |
| reference pass, 256 rows (run2 old_log_prob 0.34–0.40 s per row, steps 25–29) | ≈ 1.5–1.7 min | ≈ 1.5–1.7 min |
| update_actor, 256 rows (run2 1.33–1.73 s per trained row, steps 25–30) | ≈ 6–7.5 min | ≈ 6–7.5 min |
| save + weight sync (run2 29–32 s) | ≈ 0.5 min | ≈ 0.5 min |
| **per update** | **≈ 30–34 min** | **≈ 65–75 min** |

Against these, run2's measured step is 35–41 min (128 starts, two calls, about 1,000 rows), and bypass true removes the old-log-prob pass.

**The rollout cache** (`rollout_cache/gpg_step<N>.pt`, every row of the update) grows with the generated rows:
- run2: 1.10 GB for 1,000 rows;
- r3h: ≈ 2.7 GB at H = 10, ≈ 6.7 GB at to-end;
- one file kept;
- its write time is not measured.

**A gen phase of this length has run on this stack before.** The 27B run had gen phases of up to 3,315 s (`dopt_b1/run1` train_gpg.log) on the same sync trainer and agent loop.

## C. Estimator h

h is `dopt_b1c_advantages(branch_only=True, up_cap=None, min_rows=12)` at gamma 1:
- **Return.** j = 0 reward-to-go = G. It has the present-sibling baseline and w_0 = 1 + ω = 2, as in c/c4. The validity term u − b^u stays on the j = 0 row.
- **Scale-down only.** d_cell = max(1, S_cell/S_ref), S_ref = the median of S over cells, then the clip at ±S_ref. Cells below S_ref are left as they are. There is no up-multiplier and no floor (the up_cap None path never reads S_FLOOR).
- **Ranges.** p95 − p5 of the unscaled return term over j = 0 contrast rows, for cells with ≥ 12 of them in the update. The EMA uses β 0.2.
- **Self-seed.** With S empty (55 writes the seed), update 1 calls the estimator once with S = {} to get its own j = 0 ranges, then divides by them. `AdvScale.update` stores them as S. This is r3's mechanism, unchanged.
- **Cells with few starts.** At 64 starts, a repair cell of T2, T3 or T4 has 1–2 fixed starts per update (4–8 j = 0 rows), plus learner repair starts and surplus draws.
  - Such a cell enters S only in an update where it has ≥ 12 contrast rows.
  - Until then its divisor is 1 (untouched), and the clip at ±S_ref still bounds its rows.

## D. token-mean

veRL `agg_loss` token-mean (core_algos.py:1170-1175) is loss = Σ(mask · ℓ) / batch_num_tokens × dp_size.
- **The denominator.** batch_num_tokens = Σ `loss_mask` over the mini-batch, all-reduced over dp (transformer_impl.py:733-738). `loss_mask` = `response_mask` (workers/utils/padding.py:71; agent_loop_tq.py:204).
  - The update is one mini-batch, so the denominator is the total number of response tokens of the trained rows: think and answer tokens.
  - The forced-close ids have mask 0 (agent_loop.py), and prompts are not counted.
- **Padding rows** (padding_utils.py upsample_batch_to_divisible_size; template at :96-103) have a one-token response with `response_mask` 0. They add nothing to the numerator or the denominator.
- **Rows dropped by the |A| filter.** These are j ≥ 1 rows and zero-advantage j = 0 rows. They are removed in `_balance_batch` before any pass, so they are not in the denominator.
  - Under seq-mean-token-mean the drop was exact: the divisor was the constant global_batch_size.
  - Under token-mean the divisor is the tokens of the rows actually trained in that update, which is the token mean over trained rows.
- **Weight of a row.**
  - A row's gradient weight is A_i · L_i / N_tok, where L_i is its response length. It was A_i / 256 under seq-mean-token-mean.
  - Long replies weigh more, in proportion to their length.
- **The validity term.**
  - u − b^u is part of the scalar A written on every response token (`_write_scalar_adv`), so it is weighted by L_i / N_tok too.
  - An "unfinished" reply (−0.1, think budget hit, about 8,000+ tokens) weighs about 2.7× a mean row (≈ 2,900 tokens). A short malformed reply weighs less.
- **The KL term** goes through the same `agg_loss` with the same mode and global batch info, so it uses the same denominator.

## E. KL to merged_run3: the hazard check passes

**1. Flags left by the reference pass.**
- `_compute_ref_log_prob` (v1/trainer_base.py:1696-1719) updates `batch.extra_info` in place: calculate_entropy False, compute_loss False, temperature 1.0, `no_lora_adapter` True. It returns the same meta.
- In bypass mode `_compute_old_log_prob` (:1642-1649) only copies `rollout_log_probs` and returns the incoming meta.
- Our `_compute_advantage` (trainer.py) builds the update meta with `extra_info=dict(batch.extra_info)`, so all four keys reach `_update_actor`.
- `_update_actor` (:1851-1863) overwrites calculate_entropy (True) and temperature. `no_lora_adapter` and `compute_loss` stay in the meta.

**2. Neither flag is read on the training path.**
- On the worker, `compute_loss` (`tu.get`) and `no_lora_adapter` (`tu.pop`) are read only in `infer_batch` (engine_workers.py:433-435), which wraps the forward in `disable_adapter()` (:457).
- `train_mini_batch` (:275-) pops `disable_auto_offload`, `mini_batch_size`, `num_mini_batch`, `epochs`, `seed` and `dataloader_kwargs`, and never reads either flag.
- So the update runs with the adapter on (grep over engine_workers / fsdp transformer_impl / engine base / workers/utils: no other reader).

**3. ref_log_prob reaches the update.**
- The ref pass stores it with `kv_batch_put`.
- Our `_compute_advantage` takes `fields` from its own advantages put. That is all persisted fields: run2's updates received old_log_probs through exactly this meta. In bypass mode the incoming `fields` is None, which means all.
- `ppo_loss` (workers/utils/losses.py:101-102) selects `ref_log_prob` when present, and at :171-182 adds `kl_loss_coef × agg_loss(kld, response_mask, token-mean, global_batch_info)` to the policy loss.
- dopt_gpg is only the registered policy-loss function, so the KL block applies unchanged. No code change is needed in losses.py.

**4. The reference itself.**
- The reference is merged_run3 with the RL LoRA off. LoRA rank 64 sets ref_in_actor, so no reference model is loaded.
- It is computed at T 1.0, as is the update's log π.
- At update 1 the adapter has B = 0, so the KL is exactly 0.

**Time.**
- The reference pass is one forward over the 256 (padded) trained rows: ≈ 87–102 s (run2's old_log_prob rate, 0.34–0.40 s per row, which also computed entropy).
- With bypass true the old-log-prob pass is gone, so the update is ref + update_actor:
  - ≈ 7.5–9 min of training-side time;
  - ≈ 30–34 min per update in all at H = 10;
  - ≈ 65–75 min at to-end.
- Without KL, subtract ≈ 1.5–1.7 min.

**Size relative to the policy term.**
- Per token the ratio is 0.05·(1 − e^−δ)/|A|, with δ = log π − log π_ref.
- |A| under h at H = 10 is not measured: run2's rollouts are two-call continuations.
- `actor/kl_loss` is logged from update 1 on.

**The alternative with measured retention** (Wolczyk et al., ICML 2024): a behaviour-cloning loss on supervised rows inside each update.
- **Data.**
  - The round-3 SFT rows: 13,578 decisions, built by `rows_r2/rows_noreplay.py` from the Flash 9B set, on drc / trace. They are not on Orchard.
  - They are needed as token ids (the measurement render, as the RL rows have) with `response_mask` on the assistant tokens.
  - They would be copied over through Drive.
- **Code: trainer.py only, about 60 lines.**
  - In `_balance_batch`, after the |A| filter, put K supervised rows into TransferQueue under their own keys, with the fields the update and `_compute_metrics` read: ids, masks, positions, `rollout_log_probs` (zeros, for the bypass copy), and empty dopt extra fields.
  - `_write_scalar_adv` gives them a constant advantage c.
  - dopt_gpg is −A·log π per token and never reads old log-probs, so a constant A = c on a supervised row is exactly c × that row's token NLL gradient.
  - Under token-mean the supervised tokens share the denominator with the RL tokens. For a coefficient λ on the supervised token-mean NLL, set c = λ·N_tok/N_sft per update and scale the RL advantages by N_tok/N_rl. That is two lines once the token counts are read.
  - `ppo_mini_batch_size` must cover 256 + K rows for one step, e.g. 128 for K = 256.
  - With the KL on, the reference pass also covers the supervised rows. The stock loss has no per-row KL mask.
- **Time per update.** Each supervised row costs as much as an RL row of the same length: ≈ 1.33–1.73 s in update_actor and ≈ 0.34–0.40 s in the reference pass.
  - K = 256 (as many as the RL rows): + ≈ 7–9 min, i.e. ≈ 37–43 min per update at H = 10.
  - K = 64: + ≈ 2 min.
  - Peak memory is unchanged (dynamic batch, 32,768 tokens per GPU).

## Not verifiable without a GPU

- **Generation.**
  - 256 sessions of 10–20 decisions each, against the latency model; the calibration error was 2–11% on run2.
  - Prompt growth over 10 calls (about +300 tokens per call).
  - The prefix-cache hit rate. Siblings share only the j = 0 prompt.
- **The reference pass.** That the adapter-off pass on the FSDP2 Qwen3.5 PeftModel returns merged_run3's log-probs; its time and peak memory.
- **The KL term.** `kl_loss`, and its share of the gradient.
- **Token-mean.** The grad norm at lr 1e-5 with one step of ≤ 256 rows.
- **Update time.** update_actor time for 256 rows: the per-row rate includes run2's fixed offload/onload time.
- **Rollout cache.** Its write time at ≈ 2.7 GB.
- **Harness load.** Long sessions per harness worker: solver time per call over 10-call chains, and T1 ngspice under load.

## Scripts in this folder

- `drop_pool_r3h.py`, `r3h_pool_trace.sh`: the pool build.
- `compose_r3h.py`: Hydra / ActorConfig composition.
- `gen_profile.py`: run2 generation profile and the r3h model.
- `impl_r3h/`: the changed files.
