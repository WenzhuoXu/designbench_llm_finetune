## Stage 9 (fcr1), settled 12-20 (build of coordinator order 12-20 09:20; spec STAGE9_GEMINI.md sections 3 and 5)

**Installed.** `impl_fcr1` + stage files at 09:31:34 (GO); the run started 09:32:28 in chain job 191424. Two build
fixes followed, each as a new impl and a new stage that resumes the same run `$R9/fcr1`:
- `impl_fcr1b` (reward fix, fact 2 below): `impl_fcr1` stopped by `fcr1/STOP_REQUEST` at 09:52 before any update;
  `98p_fcr1b_9b` restarted from step 0 at 10:03:00 with nothing of the stopped rollout carried over (rollout cache,
  `adv_scale.json`, `progress.jsonl`, `exr1_replay`, `fallback`, `trigger.json` moved aside as `*.98p_fcr1`).
- `impl_fcr1c` (replay fix, fact 10 below): update 1 under `impl_fcr1b` trained (checkpoint 1 at 11:20) but its E_c
  step raised and was skipped; stopped by `STOP_REQUEST` at 11:20:31, `98p_fcr1c_9b` resumes from checkpoint 1.
  E_c holds nothing from update 1. Update 2 (impl_fcr1c, resumed 11:23:40) ran its E_c step without error and
  admitted 15 tau* (12:21); injection starts with the replay draws of update 3.
Held-out stage `98q_evalfcr1_9b` is installed after them.

**Method as built** (`impl_fcr1c` = `impl_exr1b` + the changes below; branch `claude/rs1k-build-f1f32f`,
`analysis/small_base_scout/rl9b_orchard/rl_newsets/rs1k/up_p8/orchard/impl_fcr1c`):
- Start `merged_pkb1g18`, fresh LoRA r64 / a128, AdamW lr 1e-5 betas (.9, .95), KL .05 low_var_kl to the start,
  token-mean, bypass mode, one optimizer step an update (`ppo_mini_batch_size` 256 prompts = 2,048 rows >= 1,513, the most
  rows an update can keep).
- Draw 64 starts x 8: T3|improve 24 (#feas 17 / #post 7; fixed 12, replay 6, archive or store 6), T1pub|repair 20
  (10 / 5 / 5), T3|repair 7, T4|improve 8 (#post 4 / #sheets 2 / #bare 2), T4|repair 5; no T1pub|improve, no T2pub.
  K_c: 4, 4, 1, 3, 1.
- All windows flat (no trees): T3|improve 3 calls, j = 0 trained; T1pub|repair H = 6 ending at the first feasible
  design, every turn trained, row weight 1 / L_i on PG and KL (loss `dopt_gpg_fcr1`, weights through
  `rollout_is_weights`, rescaled so the stock token-mean equals the spec's weighted mean); T3|repair 2, T4 3 / 2.
- T3|improve return `pkval.fcr1_t3_value`: gate C(root) != C_0; G+ over raw-feasible lineage designs of new classes,
  B(C) = -m_op(C) / s_P with m_op the best converged fin_t3f mass seen for C in the window, B* from
  B_0 = -min(raw(d_0), m_op(C_0)) / s_P, step > 2e-4, no raw-gain gate; D on an end incumbent of a class below
  B_0 - 2e-4; a start whose C_0 finish does not converge is refused at open (the sampler retires it).
- T1pub|repair and T3|repair: reward `fcr1x` pays only the crossing, w(c_feas) q_join(F(d_feas)), D = 0.
- Archive: T1pub|repair violated-spec-set cells `vs|pid|names` (held design's constraints with negative margin,
  >= 6 calls left, lowest V kept per cell); T3|improve feas / post structural cells (>= 3 calls left).
- E_c replay (ExGRPO admission, LUFFY on injected rows, KL 0 there) on T3|improve (tau* = its j = 0 row) and
  T1pub|repair (tau* = all its rows).
- Advantage `adv.dopt_fcr1_advantages`: max@K_eff LOO on G+ plus RLOO on D over valid members; DAPO drop of groups
  without return contrast (A = 0 on every row; v_hat still logged); symmetric scale clip(A / S_cell x S_ref, +-S_ref)
  re-centred; length / validity term only inside active groups, centred per depth.
- Mode `gpg_mix1_fcr1`, progress rule W = 6, think line .15 (two updates).
- Held-out `98q_evalfcr1_9b` (98o form, 40 calls, 3 seeds, four families): own target T3 (b) raw S_40 vs pkb1g18; every
  other family beside it vs pkb1g18 and cs3.

**Spec facts checked against code and records, and how the method uses them.**
1. `replay.py` / `ExGRPOBuffer` do not exist. E_c is `pool.py` (`replay`, `_draw_replay`, `replay_update`),
   injection `trainer._exr1_step`, LUFFY `losses.dopt_gpg_luffy`; all were tree-only and are extended to flat cells.
2. `q_join` (t1tree.py) is `dopt.score.q_of`: already Q_FEAS + (1 - Q_FEAS) f = 0.5 + 0.5 f. The spec's
   w (0.5 + 0.5 q_join) with that q_join spans .75-1.0; the S_40 term with the spec's 0.5-1.0 span is w q_join
   (impl_fcr1b; impl_fcr1 paid the .75-1.0 form and trained no update).
3. `q_table_exr1.json` holds T3 levels for 50 of the pool's 158 T3 problems (108 have no raw-feasible pool episode), so
   most T3|repair crossings would pay Q_FEAS whatever the design. `q_table_fcr1.json` = q_table_exr1 unchanged + levels
   for 104 of the 108 by tables_exr1.py's rule from the stored pkb1 / txr1 / exr1 training rollouts (train split);
   4 T3 problems and T1pub_Qu2017_AZC stay without levels (q_join = Q_FEAS).
4. The T3 finish cache is per design key (t3val), not per class. m_op(C) is therefore the best converged finish over
   the window's own designs of C (not across sessions, which would make a sibling's return depend on rollout order).
5. fin_t3f stop "converged" occurs in 3 of 791 exr1 records (the usual stop is the trust region below the design format
   or a restore stall); "converged" is read as: the finisher wrote a feasible format design (objective present, no
   error).
6. adv.py scale `max(1.0, v / ref)` confirmed at line 471 (one-sided); replaced by the symmetric form. A cell with no
   S yet self-seeds from its own update (exr1's rule); until then it enters unscaled, clipped at S_ref.
7. D's w(c_drop) is taken at the call of the end incumbent; an end incumbent in C_0 has B = B_0, so D = 0.
8. `ppo_mini_batch_size` counts prompts in veRL (rows = prompts x n 8): 256 prompts = the spec's 2,048 rows.
9. `fcr1/START.env`'s last line (START_REASON with parentheses) prints a bash syntax error when sourced, as exr1's did;
   START_MODEL and the other lines are set. Left as is: the run's resume check compares its sha1.

10. `_exr1_save` indexed a one-row TransferQueue fetch (`td[0]`); with one row the 3-D `position_ids` come back with
   offsets over the 4 rope rows and `maybe_fix_3d_position_ids` reads them along the sequence (split_with_sizes error).
   Flat cells make one-row tau* common (a T3|improve tau* is its j = 0 row). `impl_fcr1c` fetches a second batch row
   with a one-row tau* (the multi-row form exr1 used), and puts every injected row of an update in one call
   (`list_of_dict_to_tensordict` stacks a one-row list into dense fields); a lone injected row is not put.

**First update** (update 1, `impl_fcr1b`, 4 x H100, `fcr1/phase_times_fcr1b.txt` and the step-1 metrics):

| phase | time | rate | yardstick (cap1 update 1) |
|---|---|---|---|
| rollout (gen) | 1,704 s | 3,530 response tok/s (882 per GPU) | 6,315 tok/s: 0.56 |
| reference pass, all 1,681 rows | 1,746 s, of which first FSDP forward 967 s (one-off) | ~779 s for ~34 M tokens = ~43.6 k tok/s forward | forward at ~3 x the training rate = ~31 k tok/s: at the floor |
| actor update (one optimizer step) | 744 s | 7.73 M tokens, 10,384 tok/s (2,596 per GPU) | 11,587 tok/s: 0.90 |
| weights sync + checkpoint + adv | 31 s | | |
| step | 4,318 s (72 min) | | steady state without the one-off: ~3,350 s (~56 min) |

Deferred operator wait 1.3 s (512 files, 0 errors). Gemini's estimate of 28-38 min/update is short of the measured
~56 min steady state; the gap is the rollout (long prompts: mean 16.6 k tokens vs cap1 12.2 k; generation at 0.56 of
cap1's rate) and the reference pass over every row (1,681 rows against 372 trained).

Update 1 values: think budget .084 (line .15); progress .080 (T1pub .054, T4 .247, T3 -.099); 1,681 rows, 372 trained
(DAPO kept 34 of 63 groups: T3|improve 12/24, T1pub|repair 7/19, T3|repair 5/7, T4|improve 7/8, T4|repair 3/5);
G+ mean / positive share: T3|improve .008 / .12 (D mean -.146), T1pub|repair .137 / .34, T3|repair .118 / .21;
pg loss -.0071, KL .0001, grad norm .0104.

**Phase-speed fixes (coordinator 12-20 12:28, infra rule 8): `impl_fcr1d`, stage `98p_fcr1d_9b`.** Method unchanged
(`impl_fcr1d` = `impl_fcr1c` except `dopt_rl/trainer.py`, `configs/b1_9b_fcr1.yaml`, MD5SUMS). Installed 12:34; run
stopped by `STOP_REQUEST` at 12:41:37 after checkpoint 2, resumed from it. MD5SUMS: `fcr1_prep/MD5SUMS_fcr1d`.

1. Reference pass on dropped rows. Cause: the txr1e early pass (`_balance_batch`) ran the KL reference forward on every
   row before the advantage / DAPO drop, to overlap the deferred operator waits; those waits were 1.3 s. Update 1:
   1,681 rows for 372 trained; update 2: 1,707 for 546. Fix: early pass off (`REF_EARLY_ALL = False`); the stock
   reference pass runs after the drop on the kept rows plus the minimal pad rows (the cached-step path). KL and PG terms
   of kept rows are the same forward on the same rows and weights.
2. First forward. Cause: `timing_s/fsdp_first_forward` is not a compile or one-off: it is the adapter-on forward that
   must be the process's first forward (FSDP2 fixes dtypes there), and it ran over the whole batch, at every trainer
   start: 967 s in update 1, 788 s in update 2 (after the 11:23 resume). Fix: it runs on 4 rows (`FSDP_WARM_ROWS`).
   Each resume now costs the vLLM / Ray start and the rollout lost after the checkpoint, instead of that plus ~800-970 s.
3. Generation (update 2 session logs, `fcr1_prep/gen_profile.py`): 2,496 learner requests over 2,478 s, 9.37 M
   generated tokens (mean 3,755 per request), prompts mean 19,926 tokens (49.7 M in all, 5.3 x the generated tokens),
   prefix-cache hits 29.6% (`dopt/cached_tokens_mean` 6,018 of prompt 20,321). Requests in flight: median 238, mean 261
   for 4 x 64 slots; 53% of the span has more requests than the engines can run. Decode-bandwidth floor for Qwen3.5-9B
   bf16 on one H100 (3.35 TB/s; 18.9 GB weights per step; 32 KiB KV per token from the 8 full-attention layers; the
   linear-attention state per sequence): the KV pool (0.75 x 80 GB - weights - ~3 GB ~ 38 GB) holds ~51 sequences at the
   measured in-flight context of 23.5 k, so max_num_seqs 64 never binds. Saturated half: 5,738 tok/s against a floor of
   10,449 (0.55). Unsaturated half (the tail of sequential multi-turn sessions, mean 44 in flight across 4 replicas):
   1,535 against 4,238 (0.36). Whole span 0.50. The saturated gap is the prefill of ~35 M uncached prompt tokens per
   update, interleaved with decode (max_num_batched_tokens 16,384); the low hit rate follows from the prompt form (the
   k_recent window re-renders the state each turn and earlier thinking is dropped), which is the method's state
   presentation, not infra. The tail ratio assumes even load across replicas (session-sticky routing); per-replica
   load, KV usage and preemptions were not recorded (vLLM ran with `disable_log_stats: true`), so that part of the gap is
   not attributed. Fix: `disable_log_stats: false`, so each replica logs running / waiting, KV usage, prefix hits and
   preemptions from update 3 on (vLLM prints no stat lines here; the replicas' `/metrics` hold them). No generation
   setting is changed.
4. Update 3 engine metrics (`impl_fcr1d`, replicas' `/metrics` at 13:11, 22 min into the rollout): KV pool 1,243,384
   tokens per replica (2,419 blocks; vLLM's own max concurrency at 131 k: 9.5). In the saturated phase every replica ran
   60-64 sequences with 64-68 waiting and KV usage 87-96%; preemptions 253-372 per replica (1,255 in all). Prefix hits
   25.6-31.8% of prompt tokens. Replica 0: 802 requests, 17.94 M prompt tokens (22.4 k each), 4.61 M of them cached,
   1.48 M generated; 39,930 engine iterations processed 14.89 M tokens = uncached prompt (13.33 M) + generated, so the
   preempted sequences were recomputed from the prefix cache and cost almost no extra prefill. An iteration carries
   on average ~37 decode tokens and ~336 prefill tokens and takes ~33 ms; the floor of such an iteration (weights +
   KV reads ~13 ms at 3.35 TB/s, prefill ~6-10 ms of bf16 compute) is ~20-23 ms, so the engine runs at ~0.65-0.7 of
   its combined floor. Uncached prefill is ~9 x the generated tokens; that, the KV pool (not max_num_seqs) bounding
   the running sequences, and the low-concurrency tail of sequential multi-turn sessions set the rollout time. Mean
   queue time per request 63 s (512 sessions for ~240 running slots). None of these is a mis-set engine parameter; the
   prefill volume follows from the prompt form, which is method.
5. Update times after the resume (12:44:13; update 3 is the first under `impl_fcr1d`; `fcr1/phase_times_fcr1d.txt`):

| | update 1 (fcr1b) | update 2 (fcr1c) | update 3 (fcr1d) |
|---|---|---|---|
| rollout | 1,704 s | 1,529 s | 1,479 s |
| adapter-on first forward | 967 s | 788 s | 10 s |
| reference pass | ~779 s on 1,681 rows | ~732 s on 1,707 rows | 215 s on 645 kept rows (+ pads) |
| actor update | 744 s (372 rows) | 916 s (546 rows) | 958 s (645 rows) |
| step | 4,318 s (72 min) | 4,103 s (68 min) | 2,754 s (46 min) |

   The resume cost the ~3 min between checkpoint 2 and the stop plus the restart (12:41:37 stop, 12:44:13 start). Update 3
   also ran the first E_c injection: 9 replay draws, 5 starts injected (14 rows), 14 admissions, 4 replacements.

**Result (12-21).**
- **Training.** The run stopped by the flat-progress rule after 18 batches (window means .1652 / .1725 / .1702). The checkpoint is fcr1g17.
- **Held-out target (T3 (b) raw S_40 vs pkb1g18):** +.001 (se .017 over problems; .022 over seeds); d −.001; W/L 3/7. There is no effect on the target.
- **Other families vs pkb1g18:**
  - T1pub d −.080 (.037; .082);
  - T4 +.011 (.020; .011);
  - T2pub +.031 (.015; .014).
- **vs cs3:**
  - T4 +.081 (.023; .031);
  - T2pub +.058 (.027; .007);
  - T3 +.024 (.032; .014);
  - T1pub +.006 (.067; .074).

**Cause readout (`FCR1_CAUSE.md`; records in `$R9/fcr1_cause`, MD5SUMS):**
1. **T3|improve crossing was trained as a loss.**
   - The start class is valued at min(raw, m_op). A new class is valued at m_op only.
   - m_op is fin_t3f's format-written mass, which averages 1.89× its own continuous end point.
   - 284 of the 287 sessions with D < 0 had lowered the raw mass.
   - Gate-open minus stay was −.083 (se .016) within groups. Gate share stayed flat at .39–.41.
   - Stage 10: value both classes on one footing.
2. **The same D tail set T3|improve's scale.**
   - S was 2.17 at update 1 against T1pub|repair's .146; adv_mult averaged .61 against 4.62.
   - T3|improve had 45% zero-contrast groups and trains only the first row: 2,003 kept rows against 8,156 for T1pub|repair.
3. **Held-out T3: fcr1 made no more post-feasibility class moves** (6.6 vs 8.2 per episode, −1.5 se 1.4).
   - Both arms end at 1.56–1.58× the best-known level.
   - That level is a different region: 0–28% fewer members, 10–73% Ti, 12–20 moved joints.
4. **T1pub|repair: training changed nothing.**
   - Crossing share (.26–.53) and verb mix were flat over 17 updates.
   - The held-out d is seed-level: three episodes stuck on the no-settling Ts plus vos_abs pattern, with seed se .082. Those patterns were frequent in training windows on the 9 training circuits.
