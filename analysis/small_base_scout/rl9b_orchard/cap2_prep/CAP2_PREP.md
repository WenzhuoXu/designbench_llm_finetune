# 9B RL cap2 (coordinator 12-08 21:35): build, checks, install (2026-12-08 ~21:50 Orchard)

Recipe: analysis/b27_eval_20261207/PLAN_capstage_20261208.md, "Stage 2 (cap2) as fixed 12-08 21:35" (main checkout).
Scope: method and data only.

## Installed
- Orchard `dopt_b1_9b/impl_cap2/` (MD5SUMS sha ccf643fe, `md5sum -c` passes). File-by-file list: impl_cap2/CAP2.md.
- `dopt_sft/stages/61_cap2_9b.sh` (sha1 d3cd9df5), installed by temp name + mv at 21:46.
  - chain_v3 rescans stages after each stage ends, so 61 starts when 60 (cap1, hard cap 20) ends.
- `cap2/` does not exist yet. 61 seeds it at its first start (impl_cap2/scripts/build_cap2_seed.sh) from cap1's global_step_20.
- cap1 held-out measurement armed:
  - Orchard `dopt_b1_9b/cap1_eval/gcopy_cap1.sh` STEPS=20, login-001 pid 3008159, log cap1_eval/gcopy_cap1.log.
  - drc `rl9beval/wait_eval_cap1.sh` STEPS=20, pid 2613601, log logs/wait_cap.log.
  - drc `rl9beval/eval_rl9b_cap1.sh` 6191e04d; `code/measure_rl9b_cap.sh` 87ed35f7.

## Carried scale vs branch-only ranges (range_j0.py on cap1's update-2 rows; 200 group-bootstrap draws)

| cell | contrast rows j>=0 / j=0 | range j>=0 | range j=0 | j=0 / j>=0 | 90% interval |
|---|---|---|---|---|---|
| T1 repair | 166 / 80 | .662 | .949 | 1.43 | 1.20-1.94 |
| T2 repair | 57 / 32 | .917 | 1.277 | 1.39 | 1.00-1.63 |
| T3 repair | 114 / 60 | 1.083 | 1.248 | 1.15 | 1.03-1.40 |
| T4 improve | 258 / 124 | .279 | .355 | 1.27 | 1.09-1.77 |
| T4 repair | 163 / 76 | 3.153 | 3.837 | 1.22 | 1.08-1.57 |

Consequence: dopt.adv_reseed_cells lists all six drawn cells. Each cell's carried S is replaced once by its own j=0 range,
pooled over updates until 12 values.

## CPU checks (cap2_check.py; cap1 sampler state and rows of update 2)

**Pool.** T2|improve has 1,948 entries; 1,797 are eligible (remaining >= 5), from 163 problems.
- 113 problems hold only their initial state; 50 problems hold 1,684 entries (at most 37 each).
- Strata c0 / c1 / c2 / c3: 498 / 498 / 501 / 300 entries; 162 / 50 / 50 / 50 problems.
- T2_naca_0184: 1 entry.

**Draws.** Simulated over 24 updates, with no learner admission (upper bound on fixed draws):
- every update drew T2 improve 96 fixed; T1 repair 4+4, T2 repair 1+1, T3 repair 2+2, T4 repair 3+3, T4 improve 6+6;
- 0 ineligible draws, 0 cross-cell draws;
- 2,304 fixed T2 improve draws: per entry mean 1.28, median 1, max 6; 748 entries never drawn;
- lower bound (learner half filled from update 22): 1,200 draws, .67 per entry.

**Estimator.** h with gamma_cells and the re-seed, on cap1's update-2 rows:
- S_ref .481 -> .652;
- divisors: T1 repair 1.46, T2 repair 1.96, T3 repair 1.92, T4 repair 5.89, T4 improve 1.00 (T2 improve pending);
- j>=1 rows with A != 0: 0;
- a replayed re-seed changes nothing.

**Config.**
- Hydra compose gives: h, gamma .95 + {T2|improve: 1.0}, mini-batch 128 × n 4, 44 steps, KL off, bypass on, seq-mean-token-mean, lr 1e-5.
- Agent loop: cell_windows {T2|improve: [5, 10]}.
- call_weight values: 1.0 at c=1, .6675 at c=20, .3175 at c=40.
- harness_worker imports under the bundle python; trainer / agent_loop / pool / adv import under envs/verl.

## Expected time
About 26-37 min per update, 10.5-15 h for 24 updates. Basis: cap1 updates 1-2 had gen 479-523 s and update_actor 874-1,066 s.
cap2 has about 2.5x the decisions and j=0-only training.
