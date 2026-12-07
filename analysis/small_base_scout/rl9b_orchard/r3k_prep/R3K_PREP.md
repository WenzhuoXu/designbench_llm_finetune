# 9B RL r3k (coordinator 12-07 18:30): r3 + C, D, E on pool_r3h_9b, the long continuation held

Scope: method and data only. **Nothing is installed in stages.**

**r3k** is r3 as delivered (two-call window, stop at the first feasible design, gamma 0.95, 128 start states × 4 siblings, branch rows only), with three changes:
- **C. estimator h:** scale-down only, no ×3 up-weight;
- **D. token-mean;**
- **E. KL to merged_run3:** the coefficient is a config value.

It runs on pool_r3h_9b.

**Item A is not in r3k:** no H-call continuation, no reward change after feasibility, no admission change.

| where (Orchard) | what | md5 |
|---|---|---|
| `dopt_b1_9b/impl_r3k/` | impl_r3 + the files below; `MD5SUMS` (26 files) checks | MD5SUMS 847bd35d |
| `dopt_sft/pending/56_b1_9b_r3k.sh` | stage file, installed by temp name + mv, `bash -n` OK | 6951816a |

**Other pending stages.** 53 (r3) and 55 (r3h) remain in pending as they were. All three use run dir `run3`, so only one of them can ever be installed.

## Files against impl_r3

| file | md5 | change |
|---|---|---|
| `dopt_rl/trainer.py` | eccab670 | r3h's trainer (adv_version h: branch rows only, up_cap None, min rows 12, self-seed when S is empty, clip-fraction metrics) without r3h's gamma-1 refusal; h takes the configured gamma |
| `dopt_rl/adv.py` | 912ddab3 | documentation only (estimator h block covers r3k's gamma 0.95 and r3h's 1.0); no code change against impl_r3 |
| `configs/b1_9b.yaml` | abc13849 | `dopt.adv_version` c4 → h; `actor.loss_agg_mode` seq-mean-token-mean → token-mean; `actor.use_kl_loss` true, `kl_loss_coef` 0.05, `kl_loss_type` low_var_kl |
| `configs/adv_scale_seed_9b_r3k.json` | 2793d127 | S empty, steps [], beta 0.2, gain 1.0 |
| everything else | as impl_r3 | `harness_worker.py`, `reward.py`, `agent_loop.py`, `pool.py`, `losses.py`, `agent_loops_9b.yaml` (k_calls 2), `scripts/b1_stage_9b.sh` (78b6d004) |

**The KL coefficient** is `actor_rollout_ref.actor.kl_loss_coef` in `impl_r3k/configs/b1_9b.yaml`, line "r3k item E: SET HERE". It is 0.05 as delivered. A value of 0.2 is a one-line edit.
- Edit it before the first start, by temp name + mv.
- Then regenerate `MD5SUMS`.

**Unchanged against r3:**
- algorithm.gamma 0.95;
- data.train_batch_size 128, ppo_mini_batch_size 128 (× n 4 = 512 rows, the most j = 0 rows of an update), so one optimizer step;
- fresh LoRA r64 / alpha 128 on merged_run3;
- lr 1e-5 constant, no warm-up, betas [.9, .95], clip_grad 1.0;
- bypass_mode true, calculate_entropy true;
- the sampler: mix1, 16 fixed + 16 learner per family, 2 reserved per target stratum. That fits 128 starts as it did in r2 and r3, so pool.py is not touched.

**What 56 does:**
1. IMPL = impl_r3k, RUN = run3, POOL = `$R9/pool_r3h_9b`, else fetched from Drive `trace/scratch/dopt/b1/pool_r3h_9b` (8,436 entries, sha1 f3c8d4d2, counts in `r3h_prep/R3H_PREP.md`).
2. It checks `adv_version: h` and `k_calls: 2`.
3. On the first start it writes `run3/adv_scale.json` from the S-empty seed.
4. It `exec`s impl_r3k's `b1_stage_9b.sh`.

## Read-through

**C. Estimator h at r3's window.** `dopt_b1c_advantages(branch_only=True, up_cap=None, min_rows=12)` at gamma 0.95.
- **Return.** The j = 0 return is r3's two-call return, r_0 + 0.95·r_1. It has the present-sibling baseline, w_0 = 2, and the validity term u − b^u on the j = 0 row.
- **Scale-down only.** d_cell = max(1, S_cell/S_ref), then the clip at ±S_ref.
- **No up-weight.** c4's ×3 up-weight and S floor are gone; the up_cap None path never reads S_FLOOR.
- **Ranges.** p95 − p5 of j = 0 contrast rows in cells with ≥ 12 of them, EMA β 0.2.
- **Self-seed.** Update 1 divides by its own ranges (S empty), as r3.
- **Code.** This is the code path delivered with r3h and checked there. Only the gamma refusal is removed.

**D. token-mean** (as described for r3h, now with up to 512 rows):
- **The denominator** is the response tokens (think and answer) of the j = 0 rows with |A| > 1e-12. It is all-reduced over dp.
- **Excluded from it:**
  - j ≥ 1 rows and zero-advantage j = 0 rows, which are dropped in `_balance_batch` before any pass;
  - padding rows, whose response_mask is 0;
  - forced-close ids, whose mask is 0.
- **Row weight** is A_i·L_i/N_tok.
- **The validity term** rides on the scalar A, so it is length-weighted. An "unfinished" reply weighs about 2.7× a mean row.
- **The KL term** shares the denominator.

**E. KL hazard check: passes.**
- **The flags.** The reference pass leaves `no_lora_adapter` and `compute_loss` in extra_info, and our `_compute_advantage` copies them into the update meta. engine_workers reads them only in `infer_batch` (:433-457), and `train_mini_batch` reads neither.
- **The reference log-probs.** `ref_log_prob` reaches `ppo_loss` through our advantages put (all fields). losses.py :101-102 / :171-182 add `kl_loss_coef × agg_loss(low_var_kl)` after dopt_gpg, with no losses.py change.
- **The reference model.** The reference is merged_run3 with the RL LoRA off (lora_rank 64, so ref_in_actor applies).
- **Update 1.** The KL is 0, because the adapter starts with B = 0.

**Scale self-seeding** is unchanged from r3: `_group_stats` calls the estimator once with S = {} when S is empty, then divides by those ranges, and `AdvScale.update` stores them.

**Orchard check** (preempt job 182876): parse, import and Hydra composition of impl_r3 and impl_r3k with veRL's `FSDPActorConfig`. The result is in `r3k_prep/r3k_check_182876.out`.

## Time per update (measured rates from run2, steps 25-30)

| phase | r3k (128 × 4, two calls) | source |
|---|---|---|
| gen | ≈ 11–11.5 min | run2's measured 661–689 s, same window and start count |
| reference pass, ≤ 512 j = 0 rows | ≈ 2.9–3.4 min | run2 old_log_prob 0.34–0.40 s per row |
| update_actor, ≤ 512 rows | ≈ 11–15 min | run2 1.33–1.73 s per trained row |
| save + weight sync | ≈ 0.5 min | run2 29–32 s |
| **per update** | **≈ 26–30 min** | run2: 35–41 min (about 800 rows trained, plus the old-log-prob pass) |

- **Without the KL** (r3 as delivered) it is ≈ 23–27 min.
- **Rows that train.** The rows that actually train are the j = 0 rows with a nonzero advantage. A group whose 4 siblings earn the same is dropped whole, so the reference and update rows are usually fewer than 512.
- **The per-row update rate** at about 800 rows includes fixed offload and onload time, so at fewer rows the time per row is higher.

## Not verifiable without a GPU

- the adapter-off reference pass for the 9B under FSDP2: that it returns merged_run3's log-probs, and its time and memory;
- the kl_loss magnitude and its share of the gradient at 0.05 or 0.2;
- the grad norm under token-mean at lr 1e-5 with one step of ≤ 512 rows;
- the number of nonzero-advantage j = 0 rows per update under h.
