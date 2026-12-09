# Value model V_F (coordinator 12-09; PLAN_value_model_20261209.md part (A) + decisions 1-5)

Scope: method and data only. Part (B) (session form, start selection, credit in the trainer, stage file) is not built.

## Where
- Code: `dopt_b1_9b/vm_prep/dopt_vm` (this directory): `spec.py` (token layout), `state.py` (extractor, bundle python),
  `extract.py` (CPU slurm job), `model.py` (torch model + training step), `fit.py` (GPU fit + report), `refresh.py`
  (per-update refresh).
- Data: `dopt_b1_9b/vm_data/ext_v2/T{1..4}.npz` (+ `extract_report.json`), from CPU job 184220.
- Fit: Orchard general job 184217 (1 H100, started 12-09 16:00:42; runs the scripts placed in `vm_prep/queue`; touching
  `vm_prep/STOP` ends it). Variants `dopt_b1_9b/vm_data/fit_v1/`, `fit_v2/`.
- Deployed: `dopt_b1_9b/vm_data/V_F_v1/` (V_T1, V_T2, V_T4 from fit_v1, V_T3 from fit_v2; SHA1SUMS, fit_report.md,
  both variant reports); copy of the reports in `results/` here. Drive: gdrive:dopt_backup/orchard/project/dopt_b1_9b/
  {vm_prep, vm_data/V_F_v1, vm_data/fit_v1, vm_data/fit_v2, vm_data/ext_v2, vm_data/logs}.

## Result (deployed V_F_v1; out-of-fold rows of left-out stored trajectories)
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
