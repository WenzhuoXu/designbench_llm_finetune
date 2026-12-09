# cap4 install record (stage 64, coordinator order 12-09)

Plan: `analysis/b27_eval_20261207/PLAN_cap4_20261209.md`, P5 plus amendments 1-3 (the order's scope). The plan file gained
an amendment 4 ("value tail", about 15:40) after the order; it is not part of the order and is not built here.
Code: Orchard `dopt_b1_9b/impl_cap4` (CAP4.md lists every file). Stage: `dopt_sft/stages/64_cap4_9b.sh`.

## Installed

- `dopt_sft/stages/64_cap4_9b.sh` sha1 9990942a28ae1ad37fc2184f1fdd9920f2921338, installed 12-09 15:42 by temp name + mv
  (= `dopt_b1_9b/cap4_prep/64_cap4_9b.sh`); runs after stage 63 in chain_v3.
- Code `dopt_b1_9b/impl_cap4` (new directory; nothing in dopt_b1/impl), MD5SUMS checked by the stage.
- Value model `dopt_b1_9b/cap4_prep/value_v1_cell/value_model.json` sha1 85d69b6eb6d3fa274a138e3961975d24222f0205 (pinned
  in the stage), fit report `value_v1_cell/fit_report.md`; S_fit T1 improve .2902, T2 .1373, T3 .0759, T4 .5818.
- Branch file `cap4_prep/T2_AFTER_FEAS.txt` = -0.024063 -> NR; start file `cap4_prep/START.env` = cap3, final (sha1 1bd9049c).
- Hand run 15:42 on the login node: MD5SUMS, config keys, pool sha1, value-model sha1 and branch pass; it stops at
  "cap3/DONE missing" (rc 4) with nothing written.
- Dry build (`scripts/dry_build.py`, cap3 update-48 sampler state, NR config): 96 starts, fixed 62 / learner 34; per key
  fixed / learner: T4 improve#sheets 8 / 8, #bare 8 / 8, T2 improve 12 / 12, T1 improve 16 / 0, T3 improve 12 / 0, T1 repair
  2 / 2, T3 repair 1 / 1, T4 repair 2 / 2, T2 repair 1 / 1; no cross-cell fallback; fixed call bins of every improve cell
  cover c0-c3. RECOVERED config: fixed 66 / learner 30 (T1 and T3 improve 18 / 0).
- Drive (gdrive:dopt_backup/orchard/project/dopt_b1_9b/): impl_cap4, cap4_prep/{value_v1_cell, value_v1_none,
  value_v1_first, dry_build, START.env, 64_cap4_9b.sh, T2_AFTER_FEAS.txt}, all check=ok.

## Deviations from the plan file, with reasons

1. **Branch: NOT RECOVERED.** cap2's three-seed paired T2 after-feasibility part (b) against cs3 = -0.0241 (se problems
   .023, se pairs .018; job 184111, meas_rl9b_cap44/seed3_vs_cs3.json `split.cap2.cells.T2.b`), below -.010. Recorded
   in `cap4_prep/T2_AFTER_FEAS.txt`; the stage refuses to start without it and refuses a later value that changes the
   branch of an already seeded run dir. Both branches exist as configs (`b1_9b_cap4nr.yaml`, `b1_9b_cap4rec.yaml`).
2. **Value model implementation.** No gradient-boosting library is installed in the Orchard envs (kshot: numpy + torch;
   no sklearn / scipy / lightgbm), so the squared-error GBDT (Friedman 2001, Algorithm 2 with shrinkage) is written in
   numpy (`scripts/fit_value.py`): depth-4 trees on 64 quantile bins per input, 400 trees, shrinkage .05, row subsample
   .8, min 200 rows per leaf, L2 1.0; the model is a JSON file scored by `dopt_rl/value.py` in the trainer (numpy, CPU).
   Settings fixed before the fit, not tuned.
3. **Row weights of the fit.** The plan does not set them. T2 improve holds 162,392 of 226,885 rows; with equal row
   weights (job 184205, `value_v1_none`) V predicted T1 improve and T3 improve worse than a constant on held-out
   problems (EV within problem on their own j = 1 windows -.136 and -.062). The deployed fit weighs each cell's rows
   equally in total (`--balance cell`, job 184206, `value_v1_cell`), chosen by the rule fixed before comparing: the
   higher mean over the four improve cells of held-out EV within problem on their own j = 1 windows (.051 against .019).
   Labels, censoring, inputs and settings are identical in both fits.
4. **Fit data.** (a) Rollouts: cap1 updates 1-20, cap2 21-44, cap3 45-48: cap3 was running at fit time (the order: fit
   once, before the stage); its updates 49 to its end are not in V. Only updates with a written checkpoint are read.
   (b) cs3: the stored cs3 train episodes on Orchard are the pool build's copies in `pool_r3h_9b/episodes` (200
   episodes, seed 0, each cut at its first replay mismatch); 27,876 kept (transition, window) rows. The plan's "~78,000
   decisions" figure (#1409) does not match what is on Orchard; other copies (drc) were not fetched (drc downloads
   through the slurm MCP hang the server). (c) T1 improve has no own-rollout rows (cap1-cap3 gave it no improve starts),
   so its rows are cs3's only. (d) T3 anchor sessions of cap3 are T3 improve transitions for the fit (a feasible
   incumbent from a reset start; the input contract has no cell input).
5. **Label windows.** The rows are (transition, window) pairs for (k, d) in {(1, 2), (2, 2), (2, 4), (3, 4)}, the
   windows a j = 1 row can have in either branch (T1 / T3 / T4 improve: 1-2 calls left, 2 decisions left; T2 NR: 2-3
   calls, 4 decisions). Duplicate (k, d) suffixes of one transition are one row each. An invalid reply at the target
   decision has label 0 and is observed (the credit's own rule, Remark 1 item 4). Labels are observed when k charged
   calls or d decisions are reached or the episode's terminal (budget used, stop, failure, decision cap) falls inside
   the window; otherwise censored and omitted. S_fit,cell = p95 of the positive observed labels of the cell on its own
   j = 1 windows (T1 / T3 / T4: (1, 2), (2, 2); T2: (2, 4), (3, 4)).
6. **Fit report.** Held-out = out-of-fold predictions of 5 folds by problem (each row predicted by a model fitted
   without its problem); the deployed model is the same settings on all rows. EV within problem = 1 - sum of squared
   residuals around each problem's residual mean / sum of squared targets around each problem's target mean.
7. **Progress unit before a re-seed.** The reading divides by the S frozen at the cell's re-seed; before a cell has
   re-seeded (fewer than 12 j = 0 contrast rows so far) the current S is used and the record lists the units used.
   Each record also keeps the earlier definition as `progress_old_def`.
8. **Stop rule tag.** `progress_rule.py --mode gpg_cap4`: the seed carries the start run's progress lines (cap2 /
   cap3 tag gpg_mix1_advh); without the tag filter the rule would read them as the current phase until cap4's first
   record lands and could stop the stage at once.
9. **Step ceiling.** Every phase start passes trainer.total_training_steps = last checkpoint + 100000 (lr is constant, so
   the ceiling changes nothing else); a normal trainer exit without a rule stop starts the phase again. This keeps the
   ceiling ahead across 24 h job boundaries without a stored override.
10. **Start variable.** `cap4_prep/START.env` (CAP4_START_RUN, CAP4_START_STEP = final | N). A switch while the stage
    runs: b1_stage_9b.sh sees the file's sha1 change within 30 s, stops the trainer (resumable state kept) and exits 76;
    64_cap4_9b.sh moves `cap4` aside as `cap4.aside_<time>` and seeds again from the new start. A switch while no job
    runs is handled the same way at the next start. N must be the last step of the start run's adv_scale.json (the
    per-cell scale is kept only for the latest step), so an intermediate checkpoint of a longer run is refused (exit 4).
    Drive: the new run's checkpoints go to the same Drive folder (orchard/project/dopt_b1_9b/cap4) as the set-aside run's.
11. **First updates' learner halves.** The dry build on cap3's update-48 sampler state (816 learner entries) finds no
    eligible learner entries in T1 improve and T3 improve (cap3 trained neither); their learner halves fall back to
    fixed starts of the same cell (the plan's same-cell fallback) until cap4's own T1 / T3 improve sessions are admitted.
12. **JUDGEMENT.md.** This session runs in a git worktree whose hook blocks writes to the base checkout, so the cap2
    section is in the shared notes folder (`JUDGEMENT_cap2_20261209.md`) and in `cap4_prep/JUDGEMENT_cap2_20261209.md`.
