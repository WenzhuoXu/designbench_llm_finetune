# 9B RL r3: files, read-through, shares, pool (2026-12-07)

Scope: method and data only. Built as ordered (coordinator 12-07 12:55, amended 13:25). **Nothing is installed.**

What exists:
- Orchard `dopt_b1_9b/impl_r3/` (code + configs);
- `dopt_sft/pending/53_b1_9b_r3.sh` (not in stages);
- `pool_r3_9b`, on trace, with a Drive copy.

What does not exist yet:
- `run3/` is created by the stage on its first start.

What was not touched:
- run2's files, impl_r2, pool_v1_9b, dopt_sft/stages, chain_v3.sh;
- anything under dopt_b1 or the drc RL dirs.

## Files and md5

| file | md5 | change against impl_r2 |
|---|---|---|
| `impl_r3/dopt_rl/adv.py` | e0b30906 | estimator c3: `branch_only` (T = min(T, 1) per prefix), `two_sided` (`scale_divisors`) |
| `impl_r3/dopt_rl/reward.py` | c8d7565e | `objective_ref`, `feasible_level`, `REPAIR_FLOOR = 0`, `call_reward(..., ref)` |
| `impl_r3/dopt_rl/harness_worker.py` | d9ca2eaf | `_Session.ref`; the stop at the first feasible design removed; `call_reward(..., ref=S.ref)` |
| `impl_r3/dopt_rl/trainer.py` | 4939e0e4 | `adv_version: c3` → `branch_only = two_sided = True`; the `adv_div` metric uses the two-sided divisors |
| `impl_r3/dopt_rl/agent_loop.py` | 1a229207 | docstring and loop comment only |
| `impl_r3/configs/b1_9b.yaml` | f5cf1a1a | `adv_version c3`, `ppo_mini_batch_size 128`, `bypass_mode true`, `calculate_entropy true` |
| `impl_r3/configs/adv_scale_seed_9b_r3.json` | 391d25e9 | the r3 seed S (below) |
| `impl_r3/dopt_rl/{losses,pool,pairs,ref_adapter}.py`, `scripts/*` | unchanged | losses 7eb47ad1, pool da6a4803, b1_stage_9b.sh 78b6d004 |
| `dopt_sft/pending/53_b1_9b_r3.sh` | 34df4cea | modelled on 51 |

`53_b1_9b_r3.sh` sets:
- IMPL = impl_r3, RUN = run3;
- `DOPT_B1_9B_POOL=$R9/pool_r3_9b`, `POOL_DREL=trace/scratch/dopt/b1/pool_r3_9b`;
- seeds `run3/adv_scale.json` from the r3 seed on the first start;
- refuses dopt_b1 paths;
- then runs `exec`s impl_r3's `b1_stage_9b.sh`.

The env names it exports are the ones `b1_stage_9b.sh` reads: lines 42 and 62 for the pool. The Drive folder for checkpoints is `orchard/project/dopt_b1_9b/run3`.

Local copies (branch claude/upbeat-bassi-bb4a89):
- `rl9b_orchard/r3_prep/` (impl_r3 files, `select_r3add.py`, `merge_pool_r3.py`, `r3add_pool_trace.sh`, `r3_measure.py`);
- `rl9b_orchard/chain/53_b1_9b_r3.sh`.

## Item 1: train the branch decision only

**Code path, read through to the loss:**
1. `DoptTrainerSync._group_stats` → `dopt_b1c_advantages(..., branch_only=True, two_sided=True)`.
2. With `T = min(T, 1)`, only index j = 0 is visited per prefix. Every row at j ≥ 1 keeps `adv = 0`. Its validity term `(u − b^u)` is never added, because the loop that adds it is the same loop. Those rows contribute no range.
3. The j = 0 row keeps:
   - `rtg = Σ_{t ≥ 0} γ^(c_t − c_0) r_t` over every decision of the session (both calls);
   - `w_0 = 1 + ω`;
   - its validity term.
4. `_balance_batch` applies the overlay filter `|A| > ADV_TOL` to drop every j ≥ 1 row, and every j = 0 row of a group with no contrast. Stock padding then pads to a multiple of `ppo_mini_batch_size × n = 512`.
5. Then `_compute_old_log_prob` runs the bypass branch (`trainer_base.py:1642-1649`): `old_log_probs = rollout_log_probs`. No model pass.
6. There is no KL stage, so there is no ref pass.
7. `_compute_advantage` (overlay), then `_update_actor`.
8. `update_actor` → `train_mini_batch` → `ppo_loss` (`workers/utils/losses.py`) → `dopt_gpg`, which computes `−log π · A` aggregated with `seq-mean-token-mean`, global_batch_size 512.

**Batch size:** the largest number of j = 0 rows is 128 prefixes × 4 siblings = 512. So `ppo_mini_batch_size 128` gives one optimizer step per update, with lr 1e-5 and betas [.9, .95] unchanged. The per-row weight in the sum is 1/512, against run2's 1/1,536 (run2 divided by 384 × 4).

**What the monitors show under bypass with presence 1.5:**
- `old_log_probs` are vLLM's `processed_logprobs` (`rollout.py:233` default, `vllm_async_server.py:358`). These are the sampler's log-probs after temperature and the presence penalty 1.5. The overlay comment in `losses.py` says they are also after top-k/top-p renormalisation; this build was not checked for that.
- The trainer's `log_prob` is the unpenalised softmax at the same weights.
- So `actor/ppo_kl_mb0`, `actor/logratio_abs_mb0` and `actor/clipfrac_mb0` measure the sampler/trainer gap, mostly the presence penalty on repeated tokens. They do not measure policy movement: with one step per update there is no mb1.
- `rollout_corr/*`: bypass mode feeds the same two arrays to the same gap.
- **Nothing in the loss reads them.** `dopt_gpg` uses `log_prob` and `advantages` only. `old_log_prob` enters only the metrics block (`losses.py:42-62`). `rollout_is_weights` is absent unless rollout correction is configured; it is not.

**Entropy (13:25 question): trainer-side in both runs.**
- **run2:** `actor/entropy` came from the non-bypass old-log-prob pass (`trainer_base.py:1676-1688`, `calculate_entropy=True`). It is a no-grad forward at the update's starting weights, over every trained row (j = 0, 1, 2 after the |A| filter). It is averaged per row (token mean per row, then the mean over non-padding rows).
- **r3:** bypass skips that pass, so `actor/entropy` is not logged. `calculate_entropy: true` makes the update forward return entropy (the fused kernel computes it in every forward and keeps it when asked). `ppo_loss` logs `actor/entropy_loss = Σ_rows token-mean entropy / 512`: padding rows have mask 0 and count in the denominator only. The metric aggregation is SUM over micro-batches, then the DP mean.
- **Per-row mean comparable to run2's `actor/entropy`:** `actor/entropy_loss × 512 / dopt/rows_trained`.
- Same weights (one step, so the update forward is at the starting weights), same temperature, same per-row token mean.
- **The row set differs:** r3 has j = 0 rows only, run2 had all trained decisions.
- `entropy_coeff` stays 0, so the entropy does not enter the loss.

**Not verifiable without a GPU:**
- that the fused kernel's entropy output under grad equals the no-grad pass's value;
- that the update forward runs in a mode without dropout differences (LoRA dropout setting not re-read here);
- memory and time of a 512-row mini-batch (run2's 1,536-row steps fit, so a smaller one is expected to).

## Item 2: two-sided per-cell scaling

`scale_divisors(S, two_sided=True)` returns `S_cell / S_ref` for every cell with S > 0:
- run2 used `max(1, S_cell / S_ref)`;
- the clip at ±S_ref is unchanged;
- a cell without a range yet gets divisor 1;
- the `dopt/adv_div/*` metric reports the two-sided divisors.

**Shares on run2's cached rollouts (`r3_measure.py`, Orchard job 182844):**

Rows used:
- **update 1:** the 512 stored j = 0 rows of run2 update 1. Their policy is merged_run3, r3's start.
- **update 29:** all 1,000 rows of run2's last cached update.

Rewards are run2's, with no item-3 credit. "run2" means estimator c as trained: update 1 with S = `adv_scale_seed_9b_u1`, update 29 with the S that update divided by (the EMA with step 29 taken out), gain 1.0.

| rows | estimator, S | trained rows | mean \|A\| | \|A\| share repair / improve | A² share repair / improve | repair share of rows |
|---|---|---|---|---|---|---|
| update 1 | run2 (c) | 440 | .072 | .682 / .318 | .793 / .207 | .345 |
| update 1 | **r3 (c3), r3 seed S** | 440 | .108 | **.415 / .585** | **.435 / .565** | .345 |
| update 29 | run2 (c) | 825 (j = 0: 452, j ≥ 1: 373) | .040 | .526 / .474 | .680 / .320 | .252 |
| update 29 | r3 (c3), update 29's own j = 0 ranges | 452 | .082 | .333 / .667 | .316 / .684 | .283 |
| update 29 | r3 (c3), r3 seed S | 452 | .133 | .285 / .715 | .247 / .753 | .283 |

- On update 29, run2 put .730 of Σ|A| and .856 of ΣA² on j = 0 rows. r3 drops the remaining .270 / .144 (373 rows).
- The last row applies the update-1 seed to a policy 28 updates later. T4|improve then takes .360 of |A| and .428 of A² from 24% of the rows, because the seed's T4|improve range (.040) is a third of update 29's own (.123). The EMA (β .2, at least 20 contrast rows per cell per update) moves S to r3's own ranges as it trains.

Per cell, update 1 rows, |A| share / A² share:

| cell (rows) | run2 (c) | r3 (c3, seed) |
|---|---|---|
| T1 improve (60) | .139 / .164 | .086 / .100 |
| T1 repair (44) | .094 / .069 | .070 / .057 |
| T2 improve (76) | .076 / .020 | .199 / .182 |
| T2 repair (36) | .152 / .142 | .065 / .039 |
| T3 improve (68) | .048 / .012 | .145 / .131 |
| T3 repair (36) | .119 / .104 | .140 / .195 |
| T4 improve (84) | .055 / .011 | .155 / .153 |
| T4 repair (36) | .317 / .479 | .140 / .145 |

**r3 seed** (`configs/adv_scale_seed_9b_r3.json`, md5 391d25e9):
- Source: c3 j = 0 ranges (p95 − p5 of `(1+ω)(rtg − sibling mean)` over contrast rows, 36–76 rows per cell) of run2 update 1's branch rows. Each repair session's R is moved by the item-3 first-feasible credit, `γ^c · (max(0, C_F + C_O·Δ) − C_F)`, which applies to 78 rows. The second call after feasibility that r3 adds is not in run2's data.
- S: T1 repair .747, T2 repair 1.517, T3 repair .442, T4 repair 2.440, T1 improve .564, T2 improve .122, T3 improve .089, T4 improve .040.
- S_ref .503. Divisors run from .080 (T4 improve, ×12.5) to 4.85 (T4 repair). gain 1.0, steps [].

**Loss scale:** on update-1 rows, Σ|A| / global batch is .093 in r3 (/512) against .021 in run2 (/1,536), 4.5×.
- run2's `actor/grad_norm` was .0017–.0087 over updates 4–28, against `clip_grad 1.0`. So the clip stays inactive.
- With a fresh AdamW state a constant factor on the loss largely cancels. What changes is the relative weight of rows.

## Item 3: the repair return credits the first feasible design's objective

Once feasible, the level of a repair-origin continuation is

`L = max(0, C_F + C_O · sgn · (f − f_ref) / s_P)`

- `f` = the incumbent's objective;
- `sgn` = −1 for min, +1 for max;
- `f_ref` = `objective_ref(problem)`: the same source `objective_scale` takes s_P from (design #0's objective, else the first prior evaluation's), and 0 when s_P is the family unit.

The continuation no longer ends at its first feasible design (`harness_worker._next`): it runs to k = 2 calls.

**Read-through:**
- **Telescoping holds.** `r_j = L(after) − L(before)` for every call:
  - the call that first reaches feasibility earns `C_P·V_before + L_feasible(after)`, and `−C_P·V_before` is the level before it;
  - later calls earn `L(after) − L(before)`, which above the floor is `C_O·gain/s_P`. That is exactly the improve-phase rule, so the two phases use the same objective credit after feasibility.
  - The return of any path is `L(end) − L(start)`.
- **Per-problem constant under sibling centring:**
  - `C_F` and `C_O·sgn·f_ref/s_P` are the same for every sibling of a prefix. They cancel between two siblings that both end feasible.
  - `L(start)` cancels always.
  - Between a feasible-ending and an infeasible-ending sibling, `f_ref` is what keeps the feasibility bonus near C_F. Without it, `sgn·f/s_P ≈ −1` for a min objective with `s_P = |f(design #0)|`, which would erase C_F; this is measured below as `noref`.
  - The floor at 0 keeps every feasible level ≥ every infeasible level (`−C_P·V < 0`), the score's order (q = 0 infeasible, q ≥ 0.5 feasible).
- **Learner end states in the pool:**
  - In run2 a repair-origin session that became feasible at call 1 stopped there. Its end state was the first feasible design with one call used.
  - In r3 the same session makes call 2, so its end state is the design after one improve-phase attempt, one call later in the problem's history.
  - `pool._admit` adds one end state per draw (uniform over its eligible siblings) with stratum `family|phase_end|c(end_calls)`, only when `B − end_calls ≥ k = 2`. For these sessions (about 50 per update, below) the admitted entry moves one call bin up, and one that ends with fewer than 2 calls of budget left is no longer admitted.
  - Sessions that reach feasibility only at call 2 are unchanged.
  - `dopt/progress_fixed` values are on a new reward scale for repair prefixes. r3 has its own progress record, so run2's numbers are not a baseline for it.
- **Not verifiable without a GPU:** two-request sessions running past feasibility. This is the agent-loop path a repair session now takes after feasibility, the same path improve-origin sessions already take, but repair sessions have not exercised it.

**Item-3 numbers on run2's session logs:**

Source: run2 updates 1–29, 14,848 sessions, 5,656 of them repair-origin.

Δ = `sgn·(f − f_ref)/s_P` of the first feasible design. "Inverted" counts feasible-ending vs infeasible-ending sibling pairs (same prefix and update) whose levels come out in the wrong order. Under run2's flat C_F the count is 0 in every family.

| family | repair sessions | reached feasible | of these, with a call left | Δ p10 / p50 / p90 | floor binds (C_F + Δ < 0) | Δ > 0 | inverted: no f_ref / f_ref, no floor / **r3** (f_ref + floor) |
|---|---|---|---|---|---|---|---|
| T1 | 1,820 | 235 | 136 | −.52 / +.34 / +.68 | 11.5% | 76% | 139 / 32 / **0** of 235 |
| T2 | 1,004 | 752 | 447 | +.08 / +.18 / +.61 | 0% | 98% | 0 / 0 / **0** of 420 |
| T3 | 1,232 | 705 | 396 | −.38 / −.28 / −.10 | 3.5% | 0% | 443 / 13 / **0** of 443 |
| T4 | 1,600 | 776 | 460 | −.53 / −.13 / −.05 | 14.6% | 0% | 72 / 72 / **0** of 794 |

- **Without f_ref**, every T3 and 57% of T1 first-feasible levels fall below 0, i.e. below an infeasible sibling. That is the reason for the reference.
- **T3:** every first feasible design has a worse objective than design #0 (Δ < 0 throughout). So the T3 feasibility bonus becomes `C_F + Δ` (median .22) instead of .5.
- **T4:** f_ref = 0 for all 1,600 sessions. These problems take s_P from the family unit, because design #0 has no finite nonzero objective. Their level is `C_F + sgn·f/9.255`. Without the floor, 72 pairs would be inverted.
- **Where the floor binds** (11.5% T1, 3.5% T3, 14.6% T4 of first feasible designs):
  - feasibility earns `C_P·V_before` only;
  - floored feasible siblings tie with each other whatever their objective.
- **Calls after feasibility:** 1,439 sessions reached feasibility with a call left, **49.6 per update** of 512 sessions. In r3 these continue to call 2 (about 50 more generations and solver calls per update). Their second call earns `C_O·gain/s_P` above the floor.

## Item 4: fresh train problems (no new generation)

Pool = already generated, unused, eligible v4 problems:
- eligible: witnesses ok, start ∈ {repair, headroom};
- not v4 train or held-out;
- not held-out-of-record ids or groups (drc v4.1 held-out + T4 rev2 + v4 T2).

The script is `select_r3add.py`, run on trace.

| family | selected | repair / headroom | groups | from groups unused by the 200 SFT/pool train problems | admitted after the solver check |
|---|---|---|---|---|---|
| T1 | 101 | 72 / 29 | 15 | 0 | 101 |
| T2 | 139 | 18 / 121 | 104 | 106 (84 groups) | 139 |
| T3 | 210 | 109 / 101 | 11 | 0 | 208 |
| T4 | 45 | 8 / 37 | 9 | **0**: all 9 groups are among the SFT/pool train set's 12 | 45 |

**Solver check:** trace04 (AMD EPYC 7713), `solver_check` with the test_v1 bundle and again with the harness env.
- 493 of 495 exact.
- T1, T2 and T4 are bitwise.
- T3: no record is bitwise, but 208 have equal text and max relative difference ≤ 2.3e-12.
- Not admitted:
  - `T3_cantilever_0232`: max relative difference 2.85e-9, text equal;
  - `T3_bridge_0224`: text differs; one field differs by 0.97 relative while the leading fields differ in the last bit.

**pool_r3_9b** = pool_v1_9b's 7,954 entries unchanged + 493 initial-state entries.
- 8,447 entries, sha1 f886c1c6f67c6b1daaf3908018d4a8794ea7df94.
- Built with the same settings as pool_v1_9b: k_calls 2, answer cap 1024, think budget 8000, k_recent 3, the Qwen3.5-9B tokenizer.
- s_P was recomputed with pool_v1_9b's family units. That changed s_P on 8 T4 problems (14.04 → 9.255), the ones whose scale is the family unit.
- Added entries by stratum, all c0: T1 improve 29 / repair 72; T2 121 / 18; T3 100 / 108; T4 37 / 8.

Paths:
- trace `/trace/scratch/biosimmlab/wxu2/dopt/b1/pool_r3_9b`;
- Drive `gdrive:dopt_backup/trace/scratch/dopt/b1/pool_r3_9b` (gbk.sh ledger 15:12:39: 899 files, 210,225,354 bytes, `rclone check` ok).
- The stage fetches it from Drive into `$R9/pool_r3_9b` on its first start.

**Sampler effect:**
- `pool.py` gives each stratum `FIX_PER_STRATUM = 2` fixed slots and orders a stratum's problems by `problem_last`, so problems never drawn come first.
- All 493 new entries are c0 initial states, so the c0 strata draw new problems before old problems' c0 prefixes until each new problem has been drawn once.
- In T3 repair c0, 108 of 323 entries are new.

**Extend-train mode in build_v4 (cost, not built):**
- frozen held-out groups passed as exclusions;
- quotas instead of the hard-coded `TRAIN_MIX = 50` (`build_v4.py:36`);
- an optional per-group cap;
- a `start=` argument for T2/T3/T4.

About half a day of code. New T4 generation is about 28–46 core-h on trace. See FEASIBILITY_NOTES.

**Timing:**
- The pool was built at 14:57 (trace job 780350) and on Drive, checked, at 15:12.
- So r3 can start with all four families, including T4, as soon as the stage is installed. No staged start is needed.

**Config check:** Hydra compose of impl_r3/configs/b1_9b.yaml plus veRL's `FSDPActorConfig` conversion (`compose_r3.py`, Orchard login, verl env) gives:
- ppo_mini_batch_size 128, n 4, train_batch_size 128;
- lr 1e-5, betas [.9, .95], clip_grad 1.0;
- dopt_gpg, seq-mean-token-mean;
- bypass True, calculate_entropy True, entropy_coeff 0, use_kl_loss False;
- adv_version c3, ppo_epochs 1.

impl_r2 composes to the same values with 384 / False / False / c.

## KL-stage hazard check (KL stage stays uninstalled)

Question: does the reference pass leave `no_lora_adapter=True` in `extra_info`, so that the overlay's `_compute_advantage` copies it into the actor meta?

- **It is carried:** the flag set for the ref pass stays in the batch's `extra_info`, and the overlay copies `extra_info` into the meta that `update_actor` receives.
- **It is not read on the update path:**
  - `no_lora_adapter` is popped and used only in `infer_batch` (`engine_workers.py:435`, `:457`); `compute_loss` likewise only at `:433`.
  - `update_actor` → `train_mini_batch` → `train_batch` reads neither key. The update runs with the adapter whatever the flag says.
- **r3 runs no ref pass** (`use_kl_loss` false), so the flag is never set in r3.

## What a first r3 start does

1. 53 checks SWITCH.env, MERGE.json, impl_r3 (config with `adv_version: c3`, the seed), and the pool on Drive.
2. It seeds `run3/adv_scale.json`.
3. It `exec`s `b1_stage_9b.sh`. That script fetches pool_r3_9b, starts from merged_run3 with a fresh LoRA, optimizer and sampler, and backs up checkpoints to Drive `run3`.

A resumed start keeps run3's own adv_scale state.
