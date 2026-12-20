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
