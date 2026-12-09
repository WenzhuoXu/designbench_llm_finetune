# Value model V_F (coordinator 12-09; PLAN_value_model_20261209.md part (A) + decisions 1-5)

Scope: method and data only. Part (B) (session form, start selection, credit in the trainer, stage file) is not built.

## Where
- Code: `dopt_b1_9b/vm_prep/dopt_vm` (this directory): `spec.py` (token layout), `state.py` (extractor, bundle python),
  `extract.py` (CPU slurm job), `model.py` (torch model + training step), `fit.py` (GPU fit + report), `refresh.py`
  (per-update refresh).
- Data: `dopt_b1_9b/vm_data/ext_v2/T{1..4}.npz` (+ `extract_report.json`), from CPU job 184220; `ext_v3` (CPU job
  184231, same extractor plus row fields `r_j` = decisions since the shared start, `r_group` = RL sibling group /
  stored set x problem, `r_fkey` = fold key; cap1-cap3 to their latest checkpoint at 16:35).
- Fit: Orchard general job 184217 (1 H100, 12-09 16:00:42 - 16:54:08, released when the queue was empty; the queue
  runner is `gpu_queue.sbatch`, scripts in `qsrc/`). Variants `dopt_b1_9b/vm_data/fit_v1/`, `fit_v2/`, `fit_v3/`.
- Deployed now: `dopt_b1_9b/vm_data/V_F_v4/` (8 instances, section V_F_v4 below) and, kept as it is,
  `dopt_b1_9b/vm_data/V_F_v2/` (= fit_v3; SHA1SUMS, fit_report.md, reports, OOF arrays, group_post.py).
  Earlier: `V_F_v1/` (kept as it is). Report copies in `results/`. Drive: gdrive:dopt_backup/orchard/project/dopt_b1_9b/
  {vm_prep, vm_data/V_F_v1, V_F_v2, fit_v1, fit_v2, fit_v3, ext_v2, ext_v3, logs}.
- Per-update refresh (`refresh.py`): submitted again when a stage needs it, or run on the trainer's GPUs.

## V_F_v4 (coordinator 12-09 17:0x; roundtable 20261209-162936-8b24, adopted P7, "(3) EXACT CHANGES")
**Where.**
- Deployed: `dopt_b1_9b/vm_data/V_F_v4/`, one checkpoint per family and phase, `V_T{1..4}_{repair,improve}.pt`, plus
  reports, fit_report.md and SHA1SUMS. Copies are in `results/V_F_v4/`.
- Fit: Orchard preempt CPU job 184275, 64 cores, 8 processes x 8 threads, 12-09 17:27-18:35. No general or preempt GPU
  could start (earliest general 12-10 20:12, preempt 12-30), so the coordinator moved the fit to the CPU at 17:2x. Same
  code, data, steps and seeds as on a GPU.
- Data: `vm_data/ext_v4`, preempt CPU job 184261, 46 s, 0 errors over 59,340 logs. It holds `T*.npz` and the
  per-problem archives `arch_T*.pkl`.
- V_F_v2 is untouched. Its repair heads are kept as they are.
- Drive: gdrive:dopt_backup/orchard/project/dopt_b1_9b/{vm_data/V_F_v4, fit_v4, ext_v4, vm_prep, vm_data/logs}.
- Code: `archive.py` (new), `extract.py`, `spec.py`, `state.py`, `model.py`, `fit4.py` (new) and `refresh.py`;
  `qsrc/05_fit_v4.sh`, `fit_v4_cpu.sbatch`.
- Not built: the prover continuation item; part (B).

**Data added.**
- run2 (updates 1-41) and run2k (to checkpoint 42) as source rl, beside cap1-cap3 (cap3 to checkpoint 50).
- hzn1 / hzn2 B logs as source cs3, with rows from the post-call-1 sibling state s_1.
  - The shared start s_0 is the A meta `start_decisions`. hzn2 sibling i0 replays the source episode's own call 1, so
    its A header `at_decision` is start + 1.
  - Group `hzn<k>|s<sss>`. Fold key = source episode | s_0, so each group leaves with its source trajectory.
- Per row: `r_cend` (calls used at the end of the window), `r_r1` (the sibling's call-1 reward), `r_kind`
  (stored / hzn / rl) and `r_sib`.

| family | stored rows | hzn rows | rl rows | archive designs |
|---|---|---|---|---|
| T1 | 8,071 | 5,147 | 22,001 | 34,682 |
| T2 | 9,534 | 5,268 | 63,808 | 77,760 |
| T3 | 7,595 | 5,191 | 22,793 | 33,703 |
| T4 | 8,560 | 5,554 | 36,276 | 39,872 |

**Archive (`archive.py`).**
- **Contents.** Every evaluated design of each problem, with its encoded vector, level U (feasible with an objective,
  else none), kind, trajectory, hzn group and log write time.
  - The scaling is the token scaling: bound-scaled cont/int, log coordinates in log space; raw cat/bool values.
- **Distance.** Gower: the RMS of cont/int differences, averaged with the mismatch share on cat/bool. In T3, `r<m>` and
  `mat<m>` count only where `installed<m>` = 1 in both designs.
- **Visible to a row.** Stored and hzn designs, minus the row's own trajectory and, for hzn rows, its own sibling group.
  The supplied designs are visible to all. rl rows also see the rl designs of logs written before the first log of
  their own update.
- **Features (31 globals, `spec.ARCH_GLOBALS`).**
  - Whether any visible design is feasible; slog(Lmax_obs); h = max(0, Lmax_obs - L); [U(current) - L] with a flag
    when the current design has no objective.
  - Around the incumbent (repair: the leader) and around the current design:
    - the best feasible level minus L within rho .05 / .1 / .2;
    - log(1 + count) within rho;
    - the best feasible level minus L among the 3 / 10 / 30 nearest;
    - the mean distance to those 3 / 10 / 30;
    - the distance to the Lmax_obs design.
  - h, [U(cur) - L] and every level-excess feature are gain columns (divided by S_fit x k).
- Improve rows with h > 0: 86-99% in every kind.

**Model and fit (`model.py`, `fit4.py`).**
- **Architecture.** arch mean, d 64, 324,418 parameters. Head input [mean of all tokens, mean of changed
  design-variable tokens (|cur - inc| > 1e-6 scaled), global token]. Improve V = k softplus(a h_scaled + Delta)
  calls left / B, with a learned scalar a. Repair V = softplus(Delta) calls left / B.
- **Level scale.** k = max(1, |U(inc)|) in T1-T3 improve; k = 1 in T4 and in repair.
- **Rows.** Repair and improve are fitted independently, on their own phase's rows.
- **Stage 1.** All rows of the phase, with TD share p_td = min(.5, n_td / (n_mc + n_td)).
- **Stage 2.** Batches half new rows, half complete stored rows. The new rows are the cap2/cap3 rl rows of the phase,
  or run2/run2k rows where cap2/cap3 have none (T1 improve).
- **Folds.** 5 folds by start. Fold k is seeded k + 1 and the deployed fit is seeded 0, so a requeued instance resumes
  at a fold and trains as an uninterrupted one.

**alpha.**
- b = cov(dg, dy) / var(dg) within groups on out-of-fold predictions, with se clustered by start (CR1).
- R: complete RL sibling groups at each sibling's post-call-1 state, g = V(s) at source rl.
- H: hzn groups, y_i = mean over continuations of G_n / S_fit, g_i = rho_F(c_1, c_n) V(s_1,i) at source cs3.
  - rho_F comes from the complete cs3 pool rows of the phase at calls used = c_1.
  - rho = 1 when the continuation's window reached its end. No rho fallback was needed.
- Deployed alpha = clip(b - se, 0, 1) of whichever of R and H has the smaller se.

| family | head | R sib (groups) | R EV | R slope (se) | H sib (groups) | H EV | H slope (se) | alpha deployed |
|---|---|---|---|---|---|---|---|---|
| T1 | repair | 148 (49) | .443 | 2.10 (.80) | 76 (20) | .188 | 1.75 (.38) | 1 (H) |
| T1 | improve | 155 (39) | -.098 | -9.78 (.33) | 122 (31) | .447 | 1.74 (.26) | 1 (H) |
| T2 | repair | 356 (133) | .492 | .98 (.17) | 41 (13) | .042 | 3.12 (2.16) | .812 (R) |
| T2 | improve | 692 (173) | -.014 | -.42 (.36) | 154 (40) | -.007 | .47 (.40) | 0 (R) |
| T3 | repair | 284 (103) | -.120 | .46 (.10) | 40 (12) | -.192 | .25 (.08) | .169 (H) |
| T3 | improve | 72 (18) | .008 | 1.82 (1.40) | 156 (40) | .522 | 1.63 (.30) | 1 (H) |
| T4 | repair | 403 (160) | .711 | 1.03 (.06) | 33 (10) | .298 | 1.17 (.49) | .968 (R) |
| T4 | improve | 324 (81) | -.034 | -.71 (.85) | 159 (42) | .143 | 1.15 (.70) | .459 (H) |

Equal-level subset (call-1 reward 0) and the within-(problem, source, calls) figures: `results/V_F_v4/fit_report.md`.
- On the equal-level subset, the only improve head with a positive alpha candidate is T1 improve R: slope 31.6,
  se 2.7, EV .05.
- Out-of-fold EV on complete rows, repair / improve: T1 .589 / .663, T2 .893 / .739, T3 .896 / .678,
  T4 .948 / .847.
- SHA1: T1 6cc95d5f / aa75d8df; T2 f6ef86d2 / 70d3811a; T3 2d515ecf / 5c717554; T4 a813a03f / 11fdd4ef
  (repair / improve).

**Refresh (`refresh.py`).**
1. `extract --rl-dir <stepN> --archive <dir>` featurizes the update's rows against the archive as it stood before the
   update. It writes the archive with the update's designs added, which is the next update's `--archive`.
2. `refresh` then runs once per instance, on that phase's rows.

## V_F_v2 (coordinator 12-09 16:4x: T1 improve cause; alpha on same-policy groups)
**T1 improve cause.** T1_Peng_IAC_Pin_3_0105's reward unit s_P is the objective of its infeasible design #0 (33.9 uW);
every feasible objective in its trajectories is 234-695 uW, so the incumbent's level |U| = objective / s_P is 6.9-20.5
there (median over T1 problems of the largest feasible |U|: 1.0). Its improve targets reach 16.1 S_fit (p99 over all T1
improve rows: 1.8). That one problem was 96% of the v1 out-of-fold squared error; v1 predicted 5.05 on it against
a realized 2.89 (EV of T1 improve without it: .703). The RL reward is in the same s_P units, so the value stays in them.
**Fix (T1 only, `--rel-scale`).** Improve states carry k = max(1, |U(incumbent)|); the head predicts the remaining gain
relative to the incumbent's level, V = k * head * calls left / B, gain inputs are divided by k, and the squared error is
taken in head units ((V - y) / k)^2, so the problem keeps its reward scale but cannot dominate the fit. k > 1 on 5.9% of
T1 improve rows. T2-T4 keep k = 1 (T2: |U| 1-3.4 on 98% of rows with no problem above 13% of its error; T4 is ln-cost).
Result (group folds, stricter than v1's): T1 improve EV .715 overall, .605 within problem, .530 within problem at
equal calls (v1: -.791 / -1.323 / -2.824); on 0105 the mean prediction is 3.01 against 2.89.

**Folds and alpha (`--group-folds`).** Folds hold out whole groups: stored rows by (source, problem), so all teacher
seeds of a problem leave together; RL rows by restored start (from_episode, at_decision), together with the stored
trajectory they were restored from when it is in the data. Calibration on rows after the shared start (j > 0),
complete rows (realized remaining gain), groups = same policy at equal calls used: teacher = one teacher set
(teacher_v4 / flash9b) on one problem; sibling = one RL rollout group (file name before `__s<k>`: same update, same
restored start). alpha deployed = clip(sibling slope, 0, 1); 0 where no complete sibling rows exist.
| family | head | teacher: rows (groups) | EV | slope (se) | sibling: rows (groups) | EV | slope (se) | alpha |
|---|---|---|---|---|---|---|---|---|
| T1 | repair | 1,138 (339) | .049 | .76 (.11) | 137 (54) | .418 | 2.81 (.20) | 1 |
| T1 | improve | 28 (14), G equal in every group | - | - | 0: no RL improve rows | - | - | 0 |
| T2 | repair | 134 (49) | .352 | 1.01 (.15) | 159 (66) | .344 | .93 (.13) | .933 |
| T2 | improve | 1,406 (469) | .225 | .97 (.06) | 2,353 (584) | .003 | .94 (.39) | .936 |
| T3 | repair | 225 (88) | .660 | 1.54 (.08) | 156 (64) | .620 | 1.05 (.09) | 1 |
| T3 | improve | 1,002 (362) | .123 | .70 (.07) | 0: RL improve rows all TD | - | - | 0 |
| T4 | repair | 128 (47) | .943 | 1.19 (.02) | 344 (159) | .933 | 1.21 (.02) | 1 |
| T4 | improve | 1,922 (534) | .255 | .80 (.04) | 691 (162) | .025 | 1.62 (.41) | 1 |
Overall out-of-fold table (stored rows): `results/V_F_v2/fit_report.md`. SHA1: V_T1 abe54dfa, V_T2 eebbadb0,
V_T3 7db4bc31, V_T4 1e3a4dbd.

## Result (V_F_v1; out-of-fold rows of left-out stored trajectories)
| family | head | S_fit | alpha | OOF rows (problems) | EV overall | EV within problem | EV within problem, equal calls |
|---|---|---|---|---|---|---|---|
| T1 | repair | 1.040 | 0 | 2,659 (25) | .607 | .403 | -.185 |
| T1 | improve | .501 | 0 | 4,893 (48) | -.791 | -1.323 | -2.824 |
| T2 | repair | .633 | .299 | 630 (38) | .761 | .620 | -.165 |
| T2 | improve | .449 | .452 | 8,580 (50) | .756 | .730 | -.036 |
| T3 | repair | .883 | .863 | 804 (38) | .803 | .793 | .388 |
| T3 | improve | .173 | .148 | 6,189 (50) | .625 | .643 | -.286 |
| T4 | repair | 1.959 | .897 | 656 (38) | .939 | .915 | .796 |
| T4 | improve | 2.729 | .608 | 7,577 (50) | .845 | .842 | .150 |
Rows by source per head: `results/V_F_v1/fit_report.md`.

## Variant selection (rule fixed before v2 was fitted)
v1 = the fit above with stage 1 at least 1,500 steps and stage 2 on rl rows only. After v1, the T1 improve predictions
were over-dispersed (out-of-fold sd of V .93 against sd of y .65); T1's data is the smallest (about 25 epochs at
1,500 steps) and its rl rows are all repair rows. v2: stage 1 = 6 epochs (floor 500 steps), stage 2 batches half rl
rows of cap2 / cap3 and half complete stored rows (the refresh form). Rule: per family, deploy the variant with the
higher out-of-fold EV within problem at equal calls used, row-weighted over its two heads.
| family | v1 | v2 | deployed |
|---|---|---|---|
| T1 | -1.909 | -2.288 | v1 |
| T2 | -.045 | -.110 | v1 |
| T3 | -.247 | -.217 | v2 |
| T4 | .192 | .185 | v1 |

## Method as built
- One extractor for every family: design-variable tokens from `DesignEnv.vector_space` / `to_vector` of the reference
  design (incumbent; `Episode.leader()` while nothing is feasible), with reference / current (latest evaluated) / start
  (design #0) values scaled to [0, 1] by the bounds (log coordinates in log space); constraint tokens (signed log1p
  margin of reference and current, satisfied flags); one global token (calls used / left over B, w(next call), feasible
  flag, level gain since the start of the phase, held level, calls since last gain, gains over the last 1 / 3 / 5 calls,
  outcomes of the last 3 decisions, constraint count and satisfied share, decisions so far) + problem embedding (the 50
  v4 training problems of the family; <UNK> = 0, problem-id dropout .2 in training) + policy-source embedding
  (teacher / base / cs3 / rl). Tokens per state: T1 27-57 variables + 3-7 constraints, T2 12 + 3, T3 447-620 + 3,
  T4 74-85 + 6-9. No witness is read.
- Encoder: Set Transformer, 4 ISAB blocks (16 inducing points) + PMA (1 seed), width 128, 4 heads; 1,836,930
  parameters per instance. Two softplus heads (repair, improve) selected by the state's phase, times calls left / B.
  Fallback arch "mean" (token MLP + masked mean pooling) is in the same code, not used.
- Target: y = sum over the remaining charged calls of w(c) r_c / S_fit,{F,phase}, w(c) = .3 + .7 (41 - c) / 40,
  r = dopt_rl/reward.call_reward with phase0 = the state's phase (improve: T4 ln-cost gain, else gain / s_P; repair:
  C_P dV, and C_P V + C_F at the first feasible design, where the repair target stops). S_fit,{F,phase} = 95th
  percentile of the positive realized G of the family's complete rows of that phase.
- Rows: one per pre-reply state with calls left. Complete (window ended inside the log: budget used, decision cap, actor
  stop, or repair reached feasibility) -> Monte Carlo; otherwise n-step TD to the log's last state,
  y = G / S_fit + V_target(s_last), V_target the EMA copy (tau .995). RL session logs: only the session's own decisions
  are rows; restored prefix decisions are history only.
- Fit: stage 1 all rows, all sources; stage 2 fine-tune on rl rows of cap2 and cap3. AdamW (lr 3e-4 -> 3e-5 cosine,
  stage 2 1e-4 -> 1e-5, wd .01), batch 256, bf16, grad clip 1. Steps: stage 1 max(1500, 6 epochs) capped at 6000,
  stage 2 max(300, 2 epochs) capped at 1500.
- Held-out: 5 folds by trajectory over the stored episodes; each fold's model is fitted without those trajectories and
  without rl sessions branched directly from them, and predicts the complete rows of the held-out trajectories.
  alpha_{F,phase} = clip(cov(dV, dG) / var(dV), 0, 1) on those rows, dV and dG differences from the mean of the rows of
  the same problem at equal calls used.
- Refresh (decision 3): `extract.py --rl-dir <rollouts_gpg/stepN>` then `refresh.py`: training steps of the same loss,
  each batch half the update's rows (TD), half replay of complete stored rows (MC); optimizer state and EMA target are
  carried in the checkpoint.

## Data (EXISTING only; decision 2)
| source | episodes / logs | notes |
|---|---|---|
| teacher | v4 Flash set 200 (199 complete) + Flash-9B 649 (257 complete; 381 cut by tier A after feasibility, 11 by the cost cap) | Drive copies of trace `harness/v4/teacher_T*` and `flash9b_episodes.tar.gz` |
| base | 83 (drc `runs/v4_train_base` copy: 50 T2; Orchard `dopt/runs/v4_train_base`: 33 T1 / T3 / T4) | all complete |
| cs3 | 200 (pool_r3h_9b episodes) | all complete |
| rl | cap1 steps 1-20, cap2 21-44, cap3 45-49 (latest checkpoint at 16:01) | 25,000+ session logs |

## Choices where the plan leaves a gap (nearest form that keeps the plan's rule)
1. "v*(H_t)": no witness-free quantity other than the held level itself, so the global token carries the held level L
   (signed log1p) of the state's phase.
2. Cut stored episodes (Flash tier A after feasibility, cost-cap failures): their repair rows that reach feasibility are
   Monte Carlo; the rest are n-step TD rows to the log's last state.
3. Out-of-fold EV and alpha use each row's own policy-source embedding: no complete episode of the rl policy exists,
   so the realized remaining gain is only observed for teacher / base / cs3 trajectories.
4. RL sessions are excluded from a fold's fit only when branched directly from a held-out trajectory; longer ancestry
   (session -> learner entry -> cs3 episode) is not traced.
5. Refresh replay = complete stored rows (the plan's "complete rl episodes" were struck with decision 2).
