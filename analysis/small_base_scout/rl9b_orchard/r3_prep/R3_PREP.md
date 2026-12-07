# 9B RL r3 as reviewed (coordinator 12-07 15:35): files, read-through, item-2 numbers, pool (2026-12-07 16:20)

Scope: method and data only. **Nothing is installed.**

What exists on Orchard:
- `dopt_b1_9b/impl_r3/` (code + configs);
- `dopt_sft/pending/53_b1_9b_r3.sh` (not in stages);
- `pool_r3_9b`, on trace, with a Drive copy (checked).

What does not exist yet:
- `run3/` is created by the stage on its first start.

What was not touched:
- run2 (running again under chain 182445 since 14:57; see the boundary note at the end);
- impl_r2, pool_v1_9b, dopt_sft/stages, chain_v3.sh;
- anything under dopt_b1 or the drc RL dirs.

The first r3 build (commit d4b350c: estimator "c3" with two-sided scaling, the item-3 repair credit, a seed from run2 update 1) is superseded. Its item-3 measurements are in `r3_measure.py`.

## Files and md5

| file | md5 | against impl_r2 |
|---|---|---|
| `impl_r3/dopt_rl/adv.py` | 3bd5179f | estimator c4: `branch_only`, `cell_weights` (shrink, capped up-weight, S floor), `min_rows`, clip statistics; c unchanged row for row |
| `impl_r3/dopt_rl/trainer.py` | 4a68ec7a | `adv_version c4`; self-seeded S on the first update; metrics `adv_mult`, `adv_clipfrac`, `adv_self_seeded`; progress tag `_advc4` |
| `impl_r3/configs/b1_9b.yaml` | f3f8d4b6 | `adv_version c4`, `ppo_mini_batch_size 128`, `bypass_mode true`, `calculate_entropy true` |
| `impl_r3/configs/adv_scale_seed_9b_r3.json` | 8af42edf | S empty, steps [], beta 0.2, gain 1.0 |
| `impl_r3/dopt_rl/{reward,harness_worker,agent_loop}.py` | 4a42cede / b716c2fb / 38e405ab | **impl_r2's bytes** (item 3 dropped) |
| `impl_r3/dopt_rl/{losses,pool,pairs,ref_adapter}.py`, `scripts/*` | unchanged | losses 7eb47ad1, pool da6a4803, b1_stage_9b.sh 78b6d004 |
| `dopt_sft/pending/53_b1_9b_r3.sh` | c3305538 | modelled on 51 |

- `impl_r3/MD5SUMS` lists every file of the dir, and `md5sum -c` passes.
- Hydra compose plus veRL's `FSDPActorConfig` conversion (`compose_r3.py`) gives: ppo_mini_batch_size 128, n 4, lr 1e-5, betas [.9, .95], clip_grad 1.0, dopt_gpg, seq-mean-token-mean, bypass True, calculate_entropy True, entropy_coeff 0, use_kl_loss False, adv_version c4, ppo_epochs 1.

What 53 does:
- IMPL = impl_r3, RUN = run3;
- `DOPT_B1_9B_POOL=$R9/pool_r3_9b`, `POOL_DREL=trace/scratch/dopt/b1/pool_r3_9b`;
- checks `adv_version: c4`;
- writes `run3/adv_scale.json` from the S-empty seed on the first start. `b1_stage_9b.sh` seeds only when the file is absent, so its 27B seed is never used.
- Then it `exec`s impl_r3's `b1_stage_9b.sh`. Checkpoints back up to Drive `orchard/project/dopt_b1_9b/run3`.

## Item 1: train the branch decision only (kept)

**Code path, read through to the loss:**
1. `DoptTrainerSync._balance_batch` → `_group_stats` → `dopt_b1c_advantages(..., branch_only=True, up_cap=3, floor=0.05, min_rows=12)`.
2. **Branch only:** `T = min(T, 1)` per prefix, so only index j = 0 is visited. Every row at j ≥ 1 keeps `adv = 0`. Its validity term is never added, because it is added in the same loop.
3. **(a) Ranges from j = 0 rows only:** only visited rows can be marked `contrast`, so the per-cell ranges (`adv.py` by_cell / ranges) come from j = 0 rows only.
4. **The j = 0 row keeps:**
   - `rtg = Σ_t γ^(c_t − c_0) r_t` over the whole continuation (both calls);
   - `w_0 = 1 + ω`;
   - its validity term.
5. **(b) Self-seed:**
   - `run3/adv_scale.json` starts with S = {}.
   - In `_group_stats`, when S is empty, the trainer first calls the estimator with S = {} to get this update's j = 0 ranges. The ranges do not depend on S.
   - It then computes the advantages with S = those ranges.
   - `AdvScale.update(step, ranges)` stores them: a cell with no previous S takes the range itself. From update 2 on, the EMA (β .2) runs as in c.
   - A cached replay of update 1 after a crash computes the same S, whether or not `update` had already recorded step 1.
   - gain 1.0.
6. **Filter and padding:**
   - The filter `|A| > ADV_TOL` drops every j ≥ 1 row, and the j = 0 rows of groups without contrast.
   - Stock padding pads to a multiple of `128 × 4 = 512`. The most j = 0 rows an update can hold is 512, so there is always one optimizer step per update (lr 1e-5, betas [.9, .95]).
7. **Old log-probs:** `_compute_old_log_prob` takes the bypass branch (`trainer_base.py:1642-1649`): `old_log_probs = rollout_log_probs`, with no model pass.
8. **No reference pass:** `use_kl_loss` is false.
9. **Loss:** `_update_actor` → `ppo_loss` (`workers/utils/losses.py`) → `dopt_gpg`, i.e. `−log π · A`, aggregated with `seq-mean-token-mean` and global_batch_size 512.
10. **Pair trigger:** `trigger_line_per_day: 0`, so update 1's trigger always writes mode gpg. run2's update 1 logged 4,104 contrast groups per day.

**Monitors under bypass with presence 1.5:**
- `old_log_probs` are vLLM's `processed_logprobs`: the sampler's log-probs after temperature and the presence penalty.
- So `actor/ppo_kl_mb0`, `logratio_abs_mb0` and `clipfrac_mb0` measure the sampler/trainer gap, not policy movement. There is one mini-batch, so there is no mb1.
- `dopt_gpg` reads only `log_prob` and `advantages`.

**Entropy: trainer-side in both runs.**
- **run2:** `actor/entropy` came from the old-log-prob pass at the update's starting weights, over every trained row (j = 0, 1, 2), as the mean over rows of each row's token mean.
- **r3:** bypass skips that pass. The update forward returns entropy (`calculate_entropy`), and `ppo_loss` logs `actor/entropy_loss = Σ_rows token-mean entropy / 512`. Padding counts in the denominator only.
- **Comparable per-row mean:** `actor/entropy_loss × 512 / dopt/rows_trained`. It uses the same weights (one step) and the same temperature, over j = 0 rows only.
- `entropy_coeff` is 0.

**Not verifiable without a GPU:**
- whether the fused kernel's entropy under grad equals the no-grad value;
- whether the update forward has any LoRA-dropout difference (the key is not set in the config);
- memory and time of the 512-row step. run2's 1,536-row steps fit.

## Item 2: capped up-weight of small cells (changed)

**Per cell:**
- `S' = max(S, S_FLOOR)`;
- `S_ref = median(S')`;
- shrink `d = max(1, S'/S_ref)`, as in c;
- multiplier `m = min(UP_CAP, max(1, S_ref/S'))`.

**Per row:** `A = gain · m · clip(A^ret / d, ±S_ref) + (u − b^u)`.
- **The clip comes before the multiplier.** No row of an up-weighted cell is clipped because of the up-weighting, so a cell's rows keep their order by return.
- For cells at or above S_ref, c4 equals c (m = 1).
- UP_CAP = 3.

**S_FLOOR = 0.05.**
- Source: run2's logged per-update ranges (`dopt/adv_range/*`, estimator c, 28 updates).
  - Improve cells: T1 .052–.322 (p50 .173), T2 .081–.181 (.111), T3 .025–.136 (.062), T4 .030–.346 (.124).
  - Repair cells: .26–2.88.
  - j = 0-only ranges: .040 (T4 improve, update 1) to .188 (T1 improve, update 29) for improve cells.
- 0.05 sits at the low end of these, below the p10 of three of the four improve cells.
- **Effect while S_ref ≥ .15 (run2's S_ref was .36–.53):** the cap decides m before the floor. The floor only keeps a collapsed range (a cell of mostly zero-gain sessions) from being read as a near-zero scale.
- **It also makes a zero range consistent:** without it, a cell with S = 0 would get m = 1 while S = 0.001 got m = 3.
- **On the measured updates:** it changes no multiplier and no S_ref. At update 1 it floors T4 improve (.040 → .05), whose m is 3 either way.

**SCALE_MIN_ROWS_BRANCH = 12.** In c the rule was 20 rows of every j. run2 update 29 held 452 j = 0 rows of 825 trained, and 20 × 452/825 = 11. 12 is three sibling groups of 4.

**Numbers on run2's cached rollouts (`r3_shares_c4.py`, Orchard job 182859).** Rewards are run2's, which are r3's.
- **Update 1** = the 512 stored j = 0 rows of run2's first rollout. Its policy is merged_run3, r3's start. The c4 row with S = its own ranges is exactly what r3's first update computes on this rollout.
- **Update 29** = all 1,000 rows of run2's last cached update.

| rows | estimator, S | trained | mean \|A\| | S_ref | \|A\| share repair / improve | A² share repair / improve | repair share of rows |
|---|---|---|---|---|---|---|---|
| update 1 | run2 (c, u1 seed) | 440 | .072 | .518 | .682 / .318 | .793 / .207 | .345 |
| update 1 | **r3 (c4, own S)** | 440 | .084 | .530 | **.499 / .501** | **.528 / .472** | .345 |
| update 29 | run2 (c, as trained) | 825 | .040 | .363 | .526 / .474 | .680 / .320 | .252 |
| update 29 | r3 (c4, own S) | 452 | .085 | .404 | .321 / .679 | .249 / .751 | .283 |
| update 29 | r3 (c4, update 1's S) | 452 | .093 | .530 | .394 / .606 | .375 / .625 | .283 |

Per family, |A| share (A² share), with the row share alongside:

| rows | estimator | T1 | T2 | T3 | T4 |
|---|---|---|---|---|---|
| update 1 | run2 (c) | .233 (.232) | .228 (.162) | .167 (.116) | .373 (.490) |
| update 1 | **r3 (c4)** | .245 (.320) | .312 (.297) | .204 (.171) | .239 (.213) |
| update 1 | row share | .236 | .255 | .236 | .273 |
| update 29 | run2 (c) | .201 (.213) | .288 (.231) | .231 (.274) | .279 (.282) |
| update 29 | r3 (c4, own S) | .202 (.236) | .298 (.244) | .218 (.278) | .282 (.241) |
| update 29 | row share (j = 0) | .212 | .274 | .230 | .283 |

Per cell, update 1, r3 (c4, own S):

| cell | S | d | m | trained rows | \|A\| share | A² share | at the clip |
|---|---|---|---|---|---|---|---|
| T1 improve | .564 | 1.06 | 1 | 60 | .117 | .168 | 4 / 56 (7.1%) |
| T1 repair | .496 | 1 | 1.07 | 44 | .128 | .152 | 2 / 40 (5.0%) |
| T2 improve | .122 | 1 | **3** | 76 | .196 | .183 | 0 / 76 |
| T2 repair | 1.153 | 2.18 | 1 | 36 | .116 | .113 | 0 / 36 |
| T3 improve | .089 | 1 | **3** | 68 | .108 | .075 | 0 / 68 |
| T3 repair | 1.060 | 2.00 | 1 | 36 | .097 | .095 | 0 / 36 |
| T4 improve | .040 → .05 | 1 | **3** | 84 | .080 | .045 | 0 / 72 |
| T4 repair | 3.021 | 5.70 | 1 | 36 | .158 | .168 | 0 / 36 |

- Under run2's c the same rows had T4 repair at .317 / .479 with 16.7% at the clip, and T1 improve with 7.1% at the clip.
- **Update 29, c4 with own S:**
  - m = 2.15 (T1 improve), 2.56 (T2), 2.74 (T3), 3 (T4), and 1 for repair cells;
  - at the clip: T1 improve 1.7%, T1 repair 6.2%, every other cell 0.
- **Loss scale:** on update 1, Σ|A| / global batch is .072 for r3 (/512) against .021 for run2 (/1,536), 3.5×.
  - run2's `actor/grad_norm` was .0017–.0087 over updates 4–28, against `clip_grad 1.0`.
  - With a fresh AdamW state a constant factor on the loss largely cancels. The relative row weights above are what change.

## Item 3: dropped

`reward.py`, `harness_worker.py` and `agent_loop.py` in impl_r3 are impl_r2's files, md5-identical. A repair continuation ends at its first feasible design, with the flat C_F level, as in run2. No item-3 code is left in impl_r3; `grep` for `objective_ref`, `feasible_level` and `REPAIR_FLOOR` finds nothing.

## Item 4: fresh train problems as initial-state entries (kept)

pool_r3_9b = pool_v1_9b + 493 initial-state entries (T1 101, T2 139, T3 208, T4 45). 8,447 entries, sha1 f886c1c6f67c6b1daaf3908018d4a8794ea7df94, on Drive (gbk.sh ledger 15:12:39, `rclone check` ok).

**Frozen s_P and units:**
- All 7,954 pool_v1_9b entries are byte-identical in pool_r3_9b.
- `family_units.json` is identical (md5 c58a2e2d…). T1 163.59, T2 91.28, T3 1638.14, T4 9.255.
- `pool.build()` recomputes units from its problem list. The add-on build computed T4 as 14.04. `merge_pool_r3.py` recomputed every new entry's s_P with pool_v1_9b's units; this changed only the 8 new T4 problems whose scale is the family unit (14.04 → 9.255). The other 485 take |objective(design #0)|, which does not depend on the unit.
- **At run time nothing recomputes a unit:**
  - `harness_worker` reads `info["s_P"]` from the entry (`:80`);
  - learner end states copy the session's s_P (`pool._admit`, `agent_loop.py:532`).

**Groups, held-out, defects** (`vet_r3add.py`, sent to the coordinator 15:5x; JSON on trace `dopt/b1/r3add/vet_r3add.json`):
- **New groups** (unused by the 200 = pool_v1_9b's initial entries = v4 train.jsonl): T2 has 106 problems in 84 new groups. T1, T3 and T4 have none; all 9 T4 groups are among the 12 train groups.
- **Held-out:** the 40 held-out problems' groups are disjoint from the selected problems' groups and from the 200's groups in every family. T4 held-out groups zone0/n5, zone0/n7, zone1/n7, zone3/n7 share no group with the 12 train groups.
- **T2 note:** groups are single NACA codes. 5 of the 10 held-out codes are one thickness point from a train code, and 11 selected problems are within one point of a held-out code.
- **No defect makes a start unanswerable or zero-reward:**
  - start labels match the solver reading of design #0;
  - no non-finite readings;
  - every problem has feasible witnesses;
  - no repeated design #0 within the set or shared with the 200 or the 40;
  - no headroom start at or past the better witness.
- **T3 headroom is small for some starts:** gap to the better witness min .002 s_P, p10 .03. 32 of the 101 T3 headroom starts are already at or past the ordinary witness.

**Sampler:** all new entries are c0 initial states. `pool._pick` draws never-drawn problems first, so the c0 strata draw new problems before old ones' c0 prefixes.

**Extend-train mode in build_v4 (cost, not built):**
- frozen held-out groups as exclusions;
- quotas instead of `TRAIN_MIX = 50` (`build_v4.py:36`);
- an optional per-group cap;
- `start=` for T2/T3/T4.

About half a day of code. New T4 generation is about 28–46 core-hours on trace.

## KL-stage hazard (KL stage stays uninstalled)

The reference pass's `no_lora_adapter=True` is carried in `extra_info` into the actor meta. Only `infer_batch` reads it (`engine_workers.py:435`, `:457`); the update path `update_actor` → `train_mini_batch` → `train_batch` reads neither it nor `compute_loss`. r3 runs no reference pass.

## The 14:55 chain boundary (run2)

1. At 14:45:01 chain 181351's USR1 trap fired while the chain waited on stage 51. `wait` returned 138 (128 + SIGUSR1), and the chain logged "51_b1_9b_r2 FAILED rc=138" and marked 51 failed.
2. The stage itself stopped normally at step 28 (log 14:45:09).
3. 181351 idled until its time limit at 14:55:32.
4. Chain 182445 started at 14:55:33. Once 51.failed had been removed (before 14:57:33, not by this session), it restarted 51, which resumed run2 from step 28 on pool_v1_9b.

So a USR1 that arrives during the chain's `wait` is recorded as a stage failure.

## What a first r3 start does

1. 53 checks SWITCH.env, MERGE.json, impl_r3 (`adv_version: c4`, the seed file) and the pool on Drive.
2. It writes `run3/adv_scale.json` with S empty.
3. It `exec`s `b1_stage_9b.sh`. That script fetches pool_r3_9b, starts from merged_run3 with a fresh LoRA, optimizer and sampler, and backs checkpoints up to Drive `run3`.
4. Update 1 divides by its own j = 0 ranges; the EMA starts there.

A resumed start keeps run3's adv_scale state.
