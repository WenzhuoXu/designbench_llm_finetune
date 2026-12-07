# Feasibility notes, no building (coordinator 12-07 12:25, task 3)

## Sources

- **Code.** The Orchard 9B impl, which is `analysis/dopt_b1/impl/dopt_rl` plus the overlay
  `analysis/small_base_scout/rl9b_orchard/overlay`, and veRL 4f8f090a at Orchard `/project/community/wxu2/repo_verl`.
- **Run2 rates.** Run2's rates come from `dopt_b1_9b/run2/logs/train_gpg.log`, steps 22–25 (read 12-07 12:25).

## Run2 rates per update (steps 22–25)

**Batch shape**
- 128 prefixes × n 4 = 512 sessions, k_calls 2.
- Rows (decisions) per update: 972–992.
- Response length: 2,679–3,001 tokens (mean); prompt length: 17,939–19,155 tokens (mean).
- `perf/total_num_tokens`: 15.5–18.4 M.

**Time per phase**

| phase | time per update | per row |
|---|---|---|
| gen | 623–691 s | — |
| old_log_prob | 272–334 s | 0.28–0.34 s |
| update_actor | 1,136–1,373 s | 1.17–1.38 s |
| save + weight sync | about 30 s | — |
| whole step | 2,134–2,451 s | — |

## (a) New train problems per family

See section (a) at the end.

## (b) Longer continuations (10–20 calls from a start state, not ending at first feasibility)

The continuation length is already a config value. The change is the stop-at-feasible rule and the credit after it.

**agent_loop.py (overlay)**
- Length is set by `k_calls` in `configs/agent_loops_9b.yaml:8`, and by `data.dopt_k_calls` in b1_9b_r2.yaml:103.
- The worker gets `k_dec_max = k + 1`.
- No code change is needed for the length.

**harness_worker.py**
- `op_step` sets `S.feasible_end = True` when `phase0 == "repair"` and the held state turns feasible
  (harness_worker.py:166-167). `_next` then ends the session (`why: feasible`, :118-119).
- To continue past feasibility, drop or flag those two lines. The other stops stay:
  - done;
  - k calls;
  - k + 1 decisions;
  - overflow.
- `op_end` admits the end state as a learner prefix only if a further k calls fit (`ep.B - ep.calls >= S.k`, :176).
  With k = 20 and B = 40, only end states at call ≤ 20 qualify, so few learner prefixes would come back.

**reward.py**
- `call_reward` gives r = 0 once the held state is feasible in a repair-origin continuation (reward.py:115-116, the
  "not reached" branch).
- To credit the improve phase after feasibility, that branch becomes the improve formula `C_O·gain/s_P`.
  `s_P` already exists for repair starts: the design #0 objective, else the prior evals, else the family unit
  (`objective_scale`, reward.py:91-103).
- **Scale mismatch.** The return then mixes two scales:
  - the repair jump `C_P·V + C_F` (≥ 0.5);
  - improve gains, typically 0.01–0.2 per call by s_P.
  - In estimator c, reward-to-go from an early row carries both.

**adv.py (estimator c)**
- Works unchanged for 21 decisions per sibling:
  - reward-to-go with γ = 0.95 per counted call (adv.py:183-191);
  - baseline = mean over siblings present at the same decision index (:193-199).
- **Cell assignment.** Each row's cell (`fam|phase|c<bin>`) comes from the prefix, so a repair-origin session's
  improve-phase rows stay in the repair cell. The per-cell scale-down divisors come from `adv_scale.json`, fitted on
  k = 2 data.
  - To score improve rows on their own scale, the cell has to come from the row's own held state.
  - The divisors would need a refit.

**pool.py**
- "From a start state" = the `source: initial`, `upto = 0` entries. There is one per train problem, and they all have
  remaining 40 ≥ 20.
- The dataset reads `dopt_k_calls` (pool.py:289) and filters learner prefixes by it (:476).
- A start-state-only draw is not a mode of `DoptPrefixDataset` today. Its sampler is UCB over (phase, call bin) arms
  with a family round robin. It needs a fixed list or a filter on `source`.
- 32 problems per update = 8 per family in the round robin.

**trainer / config**
- 32 × 4 = 128 sessions × ≤ 21 decisions ≈ 2,560–2,700 rows per update. Measured episodes run about 42 decisions per
  40 calls, because revisits are free.
- At `ppo_mini_batch_size` 384 (× 4 = 1,536 rows), that is padded to 3,072 rows = 2 optimizer steps.
- One step per update needs `ppo_mini_batch_size` ≥ 675, e.g. 768 → 3,072 rows.

**Cost on the four H100s, from run2's per-row rates.** These are estimates.
- **Rows.** ≈ 2,600 rows per update, 2.7× run2.
- **old_log_prob:** 2,600 × 0.28–0.34 s ≈ 12–15 min. It is 0 with bypass_mode true (see d).
- **update_actor:** 2,600 × 1.17–1.38 s ≈ 51–60 min.
- **gen.** Run2 generated about 980 × 2,900 ≈ 2.8 M response tokens in 623–691 s, ≈ 4,300 tok/s with 512 sessions
  in flight.
  - At that rate, 2,600 × 2,900 ≈ 7.5 M tokens take ≈ 29 min.
  - With 128 sessions in flight the aggregate rate is lower. Each session is also a chain of 20 sequential decisions.
  - Gen estimate ≈ 30–45 min. Per-sequence decode speed at 128 in flight is not measured.
- **Per update ≈ 1.6–2.0 h**, against run2's 36–41 min. With bypass_mode true ≈ 1.4–1.8 h.
- **The KL term** (r2kl) adds a reference pass about the size of old_log_prob: + 12–15 min.
- **Not verified:**
  - solver time per call over 20-call chains (T3 frames, T1);
  - whether any agent-loop / harness / gloo timeout fires on sessions that long. run2's sessions are ≤ 3 decisions.

## (c) veRL 4f8f090a: length-free aggregation, clipped PPO, validity term on answer tokens

**Aggregation without the 1/length factor: yes, config only.**

The modes in `agg_loss` (core_algos.py:1140-1205):
- `token-mean`: global token mean, 1/total tokens (:1170-1175).
- `token-sum` (:1176-1180).
- `seq-mean-token-sum` (:1181-1188).
- `seq-mean-token-sum-norm` (:1181-1193): per-row token sum, ÷ global batch size, ÷ `loss_scale_factor`. This is the
  Dr. GRPO form.
- `seq-mean-token-mean`: what run2 uses, 1/length per row (:1194-1202).

How `loss_scale_factor` is set:
- It is `actor.loss_scale_factor` (workers/config/actor.py:164). It reaches `agg_loss` through
  `config.global_batch_info` (workers/utils/losses.py:80).
- `dopt_gpg` already passes `**config.global_batch_info` (overlay losses.py), so it works with `dopt_gpg` without a
  code change.
- If left null it falls back to `loss_mask.shape[-1]` (:1190-1192), the micro-batch's padded width. That varies under
  `use_dynamic_bsz`, so it has to be set to a constant, e.g. 9,216 = think 8,000 + answer cap 1,024 + close ids.

**Effect on the gradient.** Per-token weight changes:
- from `1/(GBS·L_i)`;
- to `1/(GBS·C)`.

At L ≈ 2,900 and C = 9,216, the mean per-row gradient is ~0.31× today's, and long replies weigh more.

**Clipped PPO usable with our advantages: yes, config only, with conditions.**

`policy_loss.loss_mode: vanilla` (core_algos.py:1285-1378):
- ratio = exp(logp − old_logp), clipped to [1 − clip_ratio_low, 1 + clip_ratio_high];
- dual clip at c = 3 for A < 0;
- takes the per-token `advantages` as written by `DoptTrainerSync._compute_advantage`.

Conditions:
1. **old_log_prob must be the trainer's.** That means bypass_mode false, as now. In bypass mode the reference would be
   the sampler's presence-penalised log-probs: `rollout_logprobs_diff_mean` .184 nats per token, Pearson .974 (step 24).
2. **Clipping only acts with more than one optimizer step per update.** Run2 has one step, and `ppo_kl_mb0` is
   7.8e-6. So vanilla's gradient equals gpg's at ratio ≈ 1.
3. **Metrics.** The dopt per-mini-batch metrics (`ppo_kl_mbN`, `clipfrac_mbN`) are in `dopt_gpg` only. Vanilla reports
   its own `pg_clipfrac` and `ppo_kl`.

veRL also has a `bypass_mode` loss (core_algos.py:2420-) for REINFORCE or PPO-clip against the rollout policy with IS
weights.

**Validity term on answer tokens only: code in four places, no veRL change.**

Today, `u − b^u` is added to the scalar row advantage (adv.py:211). `_write_scalar_adv` writes scalar × response_mask
over think and answer alike (overlay trainer.py:129-139).

| file | change |
|---|---|
| `agent_loop.py` | Record, per row, where the answer starts: think ids + the sampled `</think>`, or the forced-close ids (mask 0). Put it in the row's extra fields next to r / u. |
| `adv.py` | Return the two parts separately: return part `gain·x` and validity part `u − b^u`. |
| `trainer.py` | `_row_table` reads the answer start. `_write_scalar_adv` becomes a token-level writer: return part on all response tokens, validity part only on answer tokens. The drop rule `|A| > ADV_TOL` in `_balance_batch` (trainer.py:427) must keep a row if either part is nonzero. |
| loss | Unchanged. gpg / vanilla take token-level advantages. |

How the term's weight changes per aggregation mode:
- Under `seq-mean-token-mean`, the term's weight per row falls to (answer tokens / row tokens) of today's: answer
  ≤ 1,024 of about 2,900 tokens.
- Under `seq-mean-token-sum-norm` it is (answer tokens)/C.

## (d) bypass_mode true in run2

- **Saved per update:** the old_log_prob pass, 272–334 s at steps 22–25. That is 12–14% of the step (2,134–2,451 s);
  steps 11–17 had 254–307 s.
- **In bypass mode** `_compute_old_log_prob` only copies `rollout_log_probs` into `old_log_probs`
  (v1/trainer_base.py:1642-1649). The compute_log_prob pass, with its entropy, does not run.
- **The gradient is identical.** `dopt_gpg` is −A·log π and never reads old_log_prob (overlay losses.py), and
  `rollout_is` is null (b1_9b_r2.yaml:84). The KL reference pass of r2kl is separate and unaffected.
- **What changes is metrics only:**
  - `actor/ppo_kl`, `logratio_abs`, `clipfrac_mb0` would compare the trainer with the presence-penalised sampler (mean
    |Δlog p| ≈ .18) instead of with itself;
  - `actor/entropy` and the rollout-vs-trainer diagnostics at trainer_base.py:1765-1772 are no longer computed.

## (a) New train problems per family

The section rests on these sources:
- the family code at HEAD, which matches v4's;
- `dopt/scripts/build_v4.py`;
- `dopt/families/REPORT.md`;
- the v4 pool and W1 records on trace.

I re-checked the build_v4 selection lines and the group_id lines myself.

**Count: reachable in every family.**
- Generators take an unbounded index with a per-index seed (`common.py:173-175`).
- The solvers (ngspice + PDK, XFOIL, scikit-fem) are installed on trace.
- The binding limit is distinct groups, not problems.

| | train / held-out now | already generated, unused, eligible (repair / headroom, groups) | train groups possible | s per call | s per problem (v4 pool) |
|---|---|---|---|---|---|
| T1 AnalogGym | 50 / 10 | 101 (72 / 29, 15) | 16 (19 usable topologies − 3 held out) | 1.75 | 795 median, 2,220 max |
| T2 NACA/CST | 50 / 10 | 139 (18 / 121, 104) | about 375 | 0.19 | 164–294 mean |
| T3 frame3d2 | 50 / 10 | 210 (109 / 101, 11) | 11 (16 − 5 held out) | 0.0003 | 1.6 |
| T4 thermal | 50 / 10 | 45 (8 / 37, 9) | 12 (16 − 4 held out) | 0.051 | 241 mean, 551 max |

**Diversity.** 350 per family means about 22 problems per topology in T1, about 32 per (family, bays) in T3, and
about 29 per (zone, n) in T4. Only T2 adds new groups.

**More T1 groups exist only in the unused W1 records on trace** (`data/records/`):

| source | train records with a witness pair | groups | starts (repair / headroom) | s per call | licence |
|---|---|---|---|---|---|
| LOADBench | 1,222 | 54 | 924 / 298 | 7.7 median | CC-BY-4.0 |
| sky130 analogtobi | 218 | 218 | 131 / 87 | 1.73 | Apache-2.0 |
| SLIC sweep | 4,210 | 32 | all repair | 0.08 | PTM cards research-only |

What holds for these records:
- None shares a device-graph group with the AnalogGym held-out topologies.
- They use their own benches and conventions, and carry 3 `prior_evals` each; v4 records carry none.
- **Open:** the 12-03 bundle backend check failed for LOADBench and SLIC (one constraint missing); whether it was fixed
  later is not verified.
- **Unusable:** OCB rows (label defect); the AnalogGym W1 file is empty; the SLIC main file is truncated.

**Held-out disjointness.**
- build_v4 picks held-out first, then train from groups not held out, with an assert (build_v4.py:165-170, :202).
- Rerunning `select` on a bigger pool would pick a different held-out set, because `pick` depends on the pool.
- T3's group is fixed by the index, so held-out groups can be skipped up front. T2 and T4 draw the group at random:
  about 2.5% (T2) and 25% (T4) of new problems would land in held-out groups and be discarded.

**Wall time on trace (estimate).**
- **Assumptions:**
  - one problem per core;
  - per-problem times from the v4 pool;
  - unused eligible problems reused first;
  - target 350 per family;
  - ngspice not slower at 96 parallel processes, which is not measured.
- **Per family:**
  - T1 ≈ 60 core-h, ≈ 1.2 h on one 96-core node;
  - T2 ≈ 16 core-h (57 for a 3:1 repair mix);
  - T3: minutes;
  - T4 ≈ 28 core-h (46 for 3:1).
- **Total:** ≈ 3–4 h on one cpuonly node, ≈ 1 h on the cores idle at 12:40: 256 cpuonly + 340 biosimmlab.
- **Witnesses:** v4.1-strength T1 witnesses (4,320 calls each) would add about 760 core-h. The RL reward never reads
  witnesses (reward.py:5-6).

**What is missing:**
1. **Extend-train mode in build_v4.** It needs:
   - the frozen v4/v4.1 held-out groups as fixed exclusions;
   - quotas, since TRAIN_MIX is hard-coded at 50 (build_v4.py:36);
   - optionally a per-group cap.
2. **A `start=` argument for T2, T3 and T4.** Only T1 has it. It is needed only to keep the 3:1 repair mix: T2's
   generated pool is about 30% repair.
3. **For T1 beyond 16 groups:** the W1 bundle backend check passing, plus a decision on conventions and `prior_evals`.
4. **`witness_v41.py`** exists only in trace's solver_families checkout, which is not a git repo. It is needed only if
   train witnesses must be v4.1 strength.
