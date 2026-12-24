# Stage 14 (gpk1g, step 28): cause readout, 12-24

Coordinator order of 12-24. Stored files only: no model call, no new episode, no GPU, no solver call. Deterministic counts. Scope is method and data only.

**Sources** (`R9=/project/community/wxu2/dopt_b1_9b`)

| Short name | File |
|---|---|
| EP-g | `$R9/gpk1g_eval/meas/runs/sft/episodes_{T4,T2pub,T3}/gpk1_qwen35_9b_g28/*.jsonl` |
| EP-f | `$R9/fcr1_eval/meas/runs/sft/episodes_{T4,T2pub,T3}/fcr1_qwen35_9b_g17/*.jsonl` |
| SC | `$R9/gpk1g_eval/tables/score_gpk1g28.json`, `score_fcr1g17.json` |
| REC | `$R9/gpk1g/gpk_records.jsonl` |
| ROLL | `$R9/gpk1g/rollouts_gpk/step*/` |
| LOG | `$R9/gpk1g/logs/train_gpk.log`; retired set in `$R9/gpk1g/ckpt_gpk/global_step_28/data.pt` |
| POOL | `$R9/pool_gpk1i/pool.jsonl`, `fixed_27b.jsonl` |
| BUILD | `$R9/gpk1_build/chain1/gen/chain_[0-3].json` (each chain's final design class) |

Scripts and outputs: `$R9/gpk1g_cause/` (`s14_cause_eval.py`, `s14_cause_train.py`, `out/`, `MD5SUMS`); the scripts are also in this branch under `gpk1_prep/readouts/`. Per-move records: `out/t4_moves.json`; per-visit records: `out/bridge_visits.json`.

**Conventions**
- **Class** (items 1 and 2) is the ordered one: sheet material per region, rotation per part, and board-cell quarter per part and pad. Sheet thickness, region conductivity and shifts inside a quarter are parameters.
- **Exact class** is the finisher kit's `cls_of`: sheets, rotations and exact positions. The finish counts in SC use it.
- A move is compared with the design named as its parent. Calls count charged calls only.
- Differences are gpk1g28 minus fcr1g17 with se over the 10 problems (three seeds averaged first), unless stated.
- Updates 9 to 28 were collected with the weights of checkpoints 8 to 27. Update 29 is in REC but not in checkpoint 28, and is left out.

**Agreement with the stored tables**
- Exact feasible classes and first feasible call equal SC in 60 of 60 episodes.
- The recomputed class, sheet/rotation signature and quarters equal BUILD's stored values in 60 of 60 designs compared.
- Recomputed retirements equal LOG in all 20 updates.
- The guided-row weights sum to REC's guided coefficient in all 20 updates.

## 1. T4 held-out behaviour after feasibility

Source: EP-g, EP-f; q from SC. 30 episodes per arm.

| per episode | gpk1g28 | fcr1g17 | difference (se over 10 problems) |
|---|---|---|---|
| first feasible call | 4.4 (2.0) | 3.6 (1.4) | +0.8 (1.0) |
| distinct feasible quarter classes | 8.73 (1.37) | 8.20 (1.14) | +0.53 (0.99) |
| distinct feasible exact classes (= finishes) | 9.87 (1.36) | 9.77 (1.05) | +0.10 (0.91) |
| calls after first feasible: accepted | 30.4 (2.3) | 30.8 (1.2) | -0.4 (1.3) |
| ... refused | 4.97 (0.53) | 5.40 (0.90) | -0.43 (0.74) |
| ... malformed | 0.20 (0.11) | 0.20 (0.07) | +0.00 (0.14) |
| ... revisit | 1.30 (0.52) | 2.00 (1.42) | -0.70 (0.95) |
| ... budget | 2.17 (0.65) | 2.33 (0.61) | -0.17 (0.62) |
| class-changing moves | 15.60 (2.28) | 14.93 (2.16) | +0.67 (1.71) |
| ... with a sheet change | 11.87 (2.12) | 11.90 (1.99) | -0.03 (1.51) |
| ... with a rotation change | 0.23 (0.09) | 0.37 (0.17) | -0.13 (0.11) |
| ... with a quarter change | 4.63 (0.77) | 3.93 (0.53) | +0.70 (0.68) |
| ... into a class not seen before | 14.27 (2.27) | 13.57 (2.08) | +0.70 (1.61) |
| ... of these feasible | 6.70 (1.28) | 5.97 (1.00) | +0.73 (1.18) |
| ... class-changing moves that improve the incumbent | 5.53 (1.02) | 5.27 (0.95) | +0.27 (1.00) |
| same-class moves that improve the incumbent | 6.23 (1.15) | 8.03 (1.60) | -1.80 (0.87) |
| share of accepted calls that stay in the parent's class | 0.472 (0.066) | 0.504 (0.076) | -0.031 (0.042) |
| ... same, exact class also unchanged (sheet thickness / region k only) | 0.420 (0.060) | 0.433 (0.066) | -0.013 (0.029) |
| share of class-changing moves that are feasible | 0.487 (0.051) | 0.500 (0.056) | -0.013 (0.069) |

Of the 19 rows, one difference is larger than two se: same-class moves that improve the incumbent, -1.80 (0.87).

**Class-changing moves by call** (after the first feasible design, 30 episodes pooled)

| calls | gpk1g28 class-changing / accepted (share) | fcr1g17 class-changing / accepted (share) |
|---|---|---|
| 1-5 | 54 / 80 (0.68) | 55 / 75 (0.73) |
| 6-10 | 64 / 100 (0.64) | 64 / 100 (0.64) |
| 11-20 | 130 / 229 (0.57) | 132 / 246 (0.54) |
| 21-30 | 107 / 241 (0.44) | 112 / 251 (0.45) |
| 31-40 | 113 / 263 (0.43) | 85 / 253 (0.34) |

**q by call index** (mean over problems)

| q at call | gpk1g28 finished | fcr1g17 finished | difference | gpk1g28 raw | fcr1g17 raw | difference |
|---|---|---|---|---|---|---|
| 5 | 0.420 | 0.486 | -0.066 (0.043) | 0.391 | 0.455 | -0.064 (0.040) |
| 10 | 0.601 | 0.541 | +0.060 (0.036) | 0.561 | 0.513 | +0.048 (0.038) |
| 20 | 0.686 | 0.712 | -0.027 (0.019) | 0.663 | 0.689 | -0.026 (0.020) |
| 30 | 0.740 | 0.760 | -0.021 (0.022) | 0.721 | 0.742 | -0.021 (0.021) |
| 40 | 0.768 | 0.795 | -0.027 (0.020) | 0.753 | 0.782 | -0.029 (0.018) |

**Call index of every class-changing move** (first feasible call 0 = the supplied design is feasible)

| episode | gpk1g28: first feasible; feasible classes; class-changing calls | fcr1g17: first feasible; feasible classes; class-changing calls |
|---|---|---|
| 0018 s0 | 6; 7; 13, 15, 16, 18, 21, 22, 27, 30, 31, 33, 36 | 3; 3; 9, 27 |
| 0018 s1 | 8; 5; 11, 12, 14, 15, 17, 20, 23, 25, 26, 31, 32, 33, 34 | 13; 4; 22, 26, 27, 32 |
| 0018 s2 | 3; 3; 12, 25, 26, 32, 35, 40 | 14; 1; - |
| 0024 s0 | 1; 4; 2, 3, 5, 18 | 1; 7; 10, 11, 13, 14, 15, 17, 21, 24, 25, 26, 29, 33, 34, 37, 40 |
| 0024 s1 | 3; 4; 4, 5, 15, 35, 37 | 3; 4; 4, 5, 9, 10, 15, 16, 18, 19, 22, 30, 34, 39 |
| 0024 s2 | 2; 2; 10, 15, 17, 18, 19, 21, 22, 24, 29, 34 | 3; 6; 5, 8, 12, 13, 14, 16, 27, 28, 29, 30, 31, 32, 33, 39 |
| 0025 s0 | 0; 13; 1, 2, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23, 24, 25, 28, 29, 30, 31, 32, 33, 36, 38 | 0; 11; 1, 2, 3, 5, 6, 8, 9, 10, 11, 13, 15, 17, 18, 20, 21, 22, 27, 33, 34, 37, 39 |
| 0025 s1 | 0; 12; 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 19, 21, 26, 29, 30, 33 | 0; 8; 3, 4, 5, 6, 7, 11, 19, 20, 26, 35 |
| 0025 s2 | 0; 5; 1, 2, 3, 4, 5, 9, 28 | 0; 5; 1, 3, 5, 17, 21, 23 |
| 0031 s0 | 0; 12; 3, 4, 5, 6, 7, 9, 13, 16, 20, 26, 27, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38 | 0; 7; 6, 7, 9, 11, 15, 16, 17, 18, 19, 22, 23, 26, 28, 34, 35, 36, 37, 39 |
| 0031 s1 | 0; 17; 2, 4, 6, 7, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21, 23, 24, 26, 28, 29, 32, 33, 34, 37 | 0; 16; 1, 3, 4, 7, 8, 9, 11, 12, 15, 18, 19, 20, 21, 22, 24, 25, 26, 27, 28, 30, 31, 39 |
| 0031 s2 | 0; 15; 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 19, 20, 23, 25, 26, 29, 31, 32, 34, 35, 37 | 0; 11; 3, 8, 9, 11, 12, 13, 14, 15, 16, 19, 20, 21, 23, 25, 27, 37, 39 |
| 0044 s0 | 10; 4; 11, 12, 13, 14, 16, 19, 20 | 5; 6; 7, 8, 10, 13, 15, 16, 17, 19, 20, 22, 23, 24, 25, 29, 30, 32, 34, 35, 38, 39 |
| 0044 s1 | 10; 9; 11, 12, 13, 15, 16, 18, 23, 24, 25, 26, 28, 32, 34, 36, 39 | 5; 8; 6, 7, 8, 9, 10, 13, 14, 15, 16, 17, 18, 19, 22, 25, 26, 38 |
| 0044 s2 | 20; 4; 21, 22, 23, 26, 27, 28, 29, 30, 31, 32, 34, 35, 36, 38, 39, 40 | 14; 6; 15, 16, 19, 20, 22, 23, 26, 35, 37 |
| 0051 s0 | 0; 14; 1, 2, 3, 4, 6, 7, 8, 9, 12, 13, 15, 17, 19, 21, 22, 23, 24, 25, 27, 28, 31, 33, 35 | 0; 11; 1, 2, 3, 4, 5, 9, 10, 11, 12, 13, 14, 15, 20, 21, 22, 24, 25, 26, 27, 32, 33, 34 |
| 0051 s1 | 0; 15; 3, 4, 5, 6, 7, 9, 10, 13, 14, 17, 18, 19, 20, 21, 22, 23, 26, 27, 28, 29, 30, 31, 33, 34, 36, 37, 38 | 0; 7; 1, 3, 4, 6, 8, 10, 12, 13, 14, 15, 16, 21, 24, 25, 35 |
| 0051 s2 | 0; 14; 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 19, 21, 24, 25, 26, 29, 30, 31, 33, 34, 35, 37, 40 | 0; 12; 1, 2, 3, 5, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23, 24, 26, 28, 29, 32, 34, 36, 37, 38, 40 |
| 0057 s0 | 0; 15; 1, 2, 3, 6, 10, 12, 14, 15, 16, 17, 18, 21, 22, 25, 26, 29, 30, 32, 34, 37 | 0; 14; 1, 3, 4, 5, 6, 9, 10, 11, 12, 14, 15, 17, 18, 19, 20, 21, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 37, 38, 39, 40 |
| 0057 s1 | 0; 11; 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 16, 19, 20, 21, 25, 33, 34, 35, 36, 38, 39, 40 | 0; 11; 1, 3, 4, 6, 7, 8, 9, 11, 14, 17, 20, 21, 31, 38, 39 |
| 0057 s2 | 0; 12; 1, 2, 5, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 27, 28, 29, 31, 33, 35, 37, 39 | 0; 14; 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 19, 21, 22, 24, 25, 26, 27, 28, 29, 33, 36 |
| 0084 s0 | 8; 2; 24 | 6; 1; 15, 28 |
| 0084 s1 | 3; 8; 6, 7, 8, 10, 11, 12, 13, 16, 31, 35 | 4; 2; 34 |
| 0084 s2 | 4; 8; 5, 6, 7, 8, 19, 25, 26, 30, 31, 33 | 4; 6; 5, 6, 7, 8, 9, 10, 12, 15, 19, 24, 36, 38, 39 |
| 0091 s0 | 0; 15; 1, 2, 3, 4, 5, 7, 8, 9, 10, 13, 14, 16, 17, 19, 20, 22, 23, 24, 25, 26, 27, 30, 31, 33, 34, 35, 36, 37, 38, 39, 40 | 0; 10; 1, 2, 3, 4, 8, 9, 10, 11, 12, 14, 15, 17, 20, 21, 24, 38 |
| 0091 s1 | 0; 11; 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 18, 20, 22, 24, 26, 28, 29, 33, 36, 37, 39 | 0; 12; 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 18, 20, 22, 23, 24, 26, 35, 37 |
| 0091 s2 | 0; 8; 1, 2, 3, 4, 5, 7, 8, 9, 10, 13, 18 | 0; 12; 1, 2, 4, 5, 6, 7, 8, 9, 10, 14, 15, 16, 18, 19, 20, 26, 29, 31, 35 |
| 0108 s0 | 9; 4; 12, 13, 15, 17, 20, 35, 36, 39 | 13; 9; 14, 15, 16, 17, 18, 19, 25, 26, 27, 28, 29, 32, 33, 36, 37 |
| 0108 s1 | 29; 4; 30, 31, 32, 33, 34, 36, 37, 38, 39, 40 | 1; 10; 2, 3, 4, 5, 9, 10, 13, 15, 16, 17, 25, 27, 28, 29, 30, 31, 34, 35, 36, 37, 38, 39, 40 |
| 0108 s2 | 16; 5; 17, 18, 19, 20, 25, 26, 31, 32, 34, 36, 38, 39 | 18; 12; 19, 20, 21, 22, 23, 24, 25, 26, 27, 29, 30, 31, 33, 34, 36, 37, 38, 39, 40 |

## 2. T4_board_0044 and T4_board_0108 before the first feasible design

Source: EP-g, EP-f; S_40 from SC. "Think budget reached" counts replies cut at 8,000 think tokens; such a reply still gives an action, so it can also be refused, malformed or accepted.

| board, seed | arm | first feasible call | refused | malformed | infeasible accepted | think budget reached | calls of budget ends | S_40 finished |
|---|---|---|---|---|---|---|---|---|
| 0044 s0 | gpk1g28 | 10 | 6 | 0 | 3 | 3 | 1, 4, 10 | 0.737 |
| 0044 s0 | fcr1g17 | 5 | 0 | 0 | 4 | 2 | 1, 5 | 0.705 |
| 0044 s1 | gpk1g28 | 10 | 8 | 0 | 1 | 0 | - | 0.604 |
| 0044 s1 | fcr1g17 | 5 | 3 | 0 | 1 | 2 | 1, 2 | 0.797 |
| 0044 s2 | gpk1g28 | 20 | 8 | 0 | 11 | 7 | 1, 6, 10, 13, 15, 16, 20 | 0.393 |
| 0044 s2 | fcr1g17 | 14 | 9 | 2 | 2 | 6 | 1, 3, 5, 8, 11, 13 | 0.659 |
| 0108 s0 | gpk1g28 | 9 | 6 | 0 | 2 | 3 | 1, 4, 7 | 0.696 |
| 0108 s0 | fcr1g17 | 13 | 9 | 3 | 0 | 8 | 1, 2, 3, 5, 8, 9, 10, 11 | 0.673 |
| 0108 s1 | gpk1g28 | 29 | 14 | 1 | 13 | 11 | 1, 4, 6, 7, 10, 13, 18, 21, 24, 25, 27 | 0.303 |
| 0108 s1 | fcr1g17 | 1 | 0 | 0 | 0 | 0 | - | 0.558 |
| 0108 s2 | gpk1g28 | 16 | 12 | 1 | 2 | 8 | 1, 2, 3, 4, 6, 7, 9, 15 | 0.449 |
| 0108 s2 | fcr1g17 | 18 | 16 | 1 | 0 | 13 | 1, 2, 3, 5, 7, 8, 11, 12, 13, 14, 15, 16, 17 | 0.502 |

**Refused and malformed replies by reason, and the first accepted moves.** Reasons: spacing = two footprints closer than 1 mm; rail = part on the cold-plate rail; edge = closer than 1 mm to the board edge; keep-out = overlap with a keep-out.

| Board, seed | Arm | Reasons | First three accepted moves (call: edits, violated constraints, cost in USD) |
|---|---|---|---|
| 0044 s0 | gpk1g28 | spacing 5, edge 1 | 3: 6 PLACE, 5 violated, 0; 8: 6 PLACE, 5 violated, 0; 9: 4 ADD_SPREADER, 3 violated, 0.87 |
| 0044 s0 | fcr1g17 | none | 1: 6 PLACE, 4 violated, 0; 2: 10 ADD_SPREADER, 1 violated, 2.54; 3: 10 ADD_SPREADER, 4 violated, 1.56 |
| 0044 s1 | gpk1g28 | spacing 4, edge 2, rail 2 | 9: 6 PLACE, 4 violated, 0; 10: 6 ADD_SPREADER, **feasible**, 15.26; 11: 1 REMOVE_SPREADER, feasible, 12.72 |
| 0044 s1 | fcr1g17 | spacing 2, edge 1 | 4: 6 PLACE, 5 violated, 0; 5: 5 ADD_SPREADER, **feasible**, 12.72; 6: 1 REMOVE_SPREADER, 2 violated, 10.18 |
| 0044 s2 | gpk1g28 | spacing 7, rail 1 | 3: 6 PLACE, 7 violated, 0; 4: 8 SET_REGION_K, 5 violated, 0.32; 5: 8 SET_REGION_K, 4 violated, 0.76 |
| 0044 s2 | fcr1g17 | spacing 7, edge 1, rail 1, malformed 2 | 10: 6 PLACE + 1 MOVE_SINK, 4 violated, 0; 12: same edits, 4 violated, 0; 14: 8 ADD_SPREADER, **feasible**, 20.35 |
| 0108 s0 | gpk1g28 | spacing 4, keep-out 1, rail 1 | 7: 7 PLACE + 2 MOVE_SINK, 8 violated, 0; 8: 1 PLACE + 4 ADD_SPREADER, 1 violated, 0.73; 9: 4 ADD_SPREADER, **feasible**, 0.73 |
| 0108 s0 | fcr1g17 | spacing 6, keep-out 2, rail 1, malformed 3 | 13: 7 PLACE + 2 MOVE_SINK + 9 ADD_SPREADER, **feasible**, 1.42; 14: 2 REMOVE_SPREADER, feasible, 1.10; 15: 1 REMOVE_SPREADER, feasible, 0.95 |
| 0108 s1 | gpk1g28 | spacing 12, keep-out 2, malformed 1 | 2: 6 ADD_SPREADER, 5 violated, 14.78; 4: 4 SET_REGION_K, 5 violated, 15.21; 5: 6 REMOVE_SPREADER + 6 ADD_SPREADER, 6 violated, 2.11 |
| 0108 s1 | fcr1g17 | none | 1: 20 ADD_SPREADER, **feasible**, 49.28; 2: 4 REMOVE_SPREADER, feasible, 39.42; 3: 4 REMOVE_SPREADER, 6 violated, 29.57 |
| 0108 s2 | gpk1g28 | spacing 6, edge 3, keep-out 2, rail 1, malformed 1 | 14: 7 PLACE + 2 MOVE_SINK, 8 violated, 0; 15: same edits, 7 violated, 0; 16: 7 ADD_SPREADER, **feasible**, 17.25 |
| 0108 s2 | fcr1g17 | spacing 5, edge 5, keep-out 5, rail 1, malformed 1 | 18: 7 PLACE + 2 MOVE_SINK + 12 ADD_SPREADER, **feasible**, 29.57; 19: 4 REMOVE_SPREADER, 5 violated, 19.71; 20: 12 ADD_SPREADER, 5 violated, 1.82 |

The full action texts and refusal reasons are in `out/eval.md`.

## 3. Training side, updates 9 to 28

### 3a. T4 improve chains

Source: REC, POOL, LOG. One stored chain and six unguided sessions per visit. "Admitted" = the chain's G is above every unguided G of the visit. L = turns in the drawn chain. Starts: s_0, a 9B state, a 27B state.

| update | visits | drawn L 1/2/3/4 | drawn s_0 / 9B / 27B | admitted | adm. L 1/2/3/4 | adm. s_0 / 9B / 27B | chain share of PG weight % | all guided % | ratio mean | clipped % | retired |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 9 | 17 | 12/4/1/0 | 5 / 6 / 6 | 6 | 4/1/1/0 | 3 / 2 / 1 | 3.53 | 5.35 | 1.0009 | 2.0 | 9 |
| 10 | 17 | 13/2/0/2 | 8 / 4 / 5 | 6 | 3/1/0/2 | 2 / 2 / 2 | 5.23 | 6.14 | 0.9994 | 2.2 | 5 |
| 11 | 17 | 11/3/3/0 | 7 / 8 / 2 | 4 | 3/1/0/0 | 2 / 1 / 1 | 1.99 | 2.72 | 1.0005 | 1.8 | 9 |
| 12 | 17 | 10/3/4/0 | 6 / 9 / 2 | 6 | 3/2/1/0 | 2 / 3 / 1 | 4.99 | 6.11 | 1.0010 | 1.5 | 9 |
| 13 | 17 | 11/5/0/1 | 2 / 11 / 4 | 3 | 2/1/0/0 | 0 / 2 / 1 | 2.58 | 2.85 | 1.0013 | 1.5 | 12 |
| 14 | 17 | 9/6/1/1 | 4 / 10 / 3 | 1 | 0/1/0/0 | 0 / 1 / 0 | 0.54 | 0.54 | 1.0000 | 1.3 | 12 |
| 15 | 17 | 9/5/3/0 | 5 / 6 / 6 | 5 | 2/2/1/0 | 3 / 1 / 1 | 1.20 | 2.31 | 0.9999 | 1.4 | 10 |
| 16 | 17 | 10/4/3/0 | 2 / 8 / 7 | 3 | 2/0/1/0 | 1 / 0 / 2 | 2.27 | 3.13 | 1.0000 | 1.5 | 10 |
| 17 | 17 | 10/7/0/0 | 5 / 8 / 4 | 3 | 3/0/0/0 | 0 / 0 / 3 | 0.63 | 1.49 | 0.9998 | 2.1 | 13 |
| 18 | 17 | 12/4/1/0 | 4 / 10 / 3 | 3 | 2/0/1/0 | 1 / 2 / 0 | 4.77 | 4.88 | 1.0011 | 1.6 | 11 |
| 19 | 17 | 10/6/1/0 | 6 / 7 / 4 | 8 | 4/4/0/0 | 1 / 5 / 2 | 4.96 | 5.41 | 1.0013 | 1.8 | 7 |
| 20 | 17 | 11/4/2/0 | 7 / 7 / 3 | 2 | 1/1/0/0 | 0 / 1 / 1 | 1.39 | 2.32 | 0.9995 | 1.9 | 13 |
| 21 | 17 | 8/6/3/0 | 7 / 6 / 4 | 5 | 3/2/0/0 | 1 / 1 / 3 | 2.54 | 3.41 | 0.9999 | 2.1 | 7 |
| 22 | 17 | 11/5/1/0 | 3 / 9 / 5 | 3 | 3/0/0/0 | 0 / 2 / 1 | 0.78 | 1.92 | 1.0013 | 1.9 | 12 |
| 23 | 17 | 12/2/2/1 | 5 / 4 / 8 | 6 | 4/1/0/1 | 2 / 3 / 1 | 4.53 | 5.36 | 1.0028 | 1.9 | 9 |
| 24 | 17 | 8/6/3/0 | 7 / 6 / 4 | 7 | 2/3/2/0 | 5 / 1 / 1 | 4.09 | 5.12 | 1.0014 | 1.6 | 8 |
| 25 | 17 | 12/1/4/0 | 5 / 8 / 4 | 6 | 3/0/3/0 | 4 / 1 / 1 | 4.63 | 4.63 | 1.0029 | 1.5 | 9 |
| 26 | 17 | 8/5/4/0 | 7 / 5 / 5 | 7 | 3/1/3/0 | 2 / 1 / 4 | 8.42 | 9.01 | 1.0025 | 1.8 | 4 |
| 27 | 17 | 7/7/3/0 | 8 / 6 / 3 | 5 | 2/2/1/0 | 3 / 1 / 1 | 5.45 | 6.59 | 1.0021 | 1.7 | 7 |
| 28 | 17 | 7/2/7/1 | 8 / 5 / 4 | 4 | 1/1/2/0 | 1 / 2 / 1 | 4.34 | 4.35 | 1.0031 | 1.6 | 7 |
| 9-18 | 170 | 107/43/16/4 | 48 / 80 / 42 | 40 | 24/9/5/2 | 14 / 14 / 12 | 2.66 | 3.40 | 1.0004 | 1.7 | 100 |
| 19-28 | 170 | 94/44/30/2 | 63 / 63 / 44 | 53 | 26/15/11/1 | 19 / 18 / 16 | 4.14 | 4.83 | 1.0019 | 1.7 | 83 |

- Every chain not admitted (130 in updates 9 to 18, 117 in 19 to 28) was at or below the best unguided G.
- At 27 of the 93 admitted chains (13 and 14) no unguided session had G > 0.
- Retired: 183 of the 320 chain entries, 155 of them at their first visit. The retired set in checkpoint 28 gives the same 183. 239 of the 320 entries were drawn at least once.

**Ratio on admitted chain turns, by turn index**

| turn | 9-18: rows, tokens, mean, clipped | 19-28: rows, tokens, mean, clipped |
|---|---|---|
| 1 | 40, 89667, 1.0003, 1.7 % | 53, 124101, 1.0019, 1.8 % |
| 2 | 16, 34226, 1.0004, 1.6 % | 27, 60726, 1.0009, 1.6 % |
| 3 | 7, 15011, 1.0015, 1.7 % | 12, 31933, 1.0035, 1.6 % |
| 4 | 2, 3172, 1.0001, 1.5 % | 1, 2117, 1.0055, 1.9 % |

### 3b. Unguided sessions on chain boards: reach of the chain's final class

Source: ROLL (every accepted feasible design made inside the session window), BUILD, POOL. Mean over visits (se over visits).
- **Tier 1:** the chain's exact final class, or the same sheets, rotations and quarters.
- **Tier 2 or better:** the same sheets and rotations, or any exact class outside the start tree (the build's rule). Since exact class includes positions, any shift of a part gives a class outside the start tree.

| | 9-18 | 19-28 | difference |
|---|---|---|---|
| **all visits** | | | |
| share of unguided sessions with a feasible design in tier 1 | 0.346 (0.028), n 170 | 0.348 (0.029), n 170 | +0.002 (0.040) |
| ... same sheets + rotations | 0.426 (0.029), n 170 | 0.488 (0.030), n 170 | +0.062 (0.042) |
| ... tier 2 or better (same sheets + rotations, or any class outside the start tree) | 0.890 (0.016), n 170 | 0.883 (0.016), n 170 | -0.007 (0.022) |
| visits with >= 1 session in tier 1 | 0.653 (0.037), n 170 | 0.635 (0.037), n 170 | -0.018 (0.052) |
| share of unguided sessions with G > 0 | 0.601 (0.024), n 170 | 0.547 (0.023), n 170 | -0.054 (0.034) |
| share of unguided sessions clean with G >= the chain's G | 0.379 (0.024), n 170 | 0.309 (0.023), n 170 | -0.071 (0.033) |
| **start tree lacks the final sheets + rotations** | | | |
| share of unguided sessions with a feasible design in tier 1 | 0.215 (0.027), n 99 | 0.266 (0.034), n 84 | +0.050 (0.043) |
| ... same sheets + rotations | 0.239 (0.027), n 99 | 0.313 (0.036), n 84 | +0.074 (0.045) |
| ... tier 2 or better (same sheets + rotations, or any class outside the start tree) | 0.921 (0.016), n 99 | 0.903 (0.017), n 84 | -0.018 (0.023) |
| visits with >= 1 session in tier 1 | 0.566 (0.050), n 99 | 0.571 (0.054), n 84 | +0.006 (0.074) |
| share of unguided sessions with G > 0 | 0.715 (0.026), n 99 | 0.665 (0.028), n 84 | -0.051 (0.039) |
| share of unguided sessions clean with G >= the chain's G | 0.497 (0.031), n 99 | 0.446 (0.033), n 84 | -0.050 (0.045) |
| tier 1 share, start 27B state | 0.437 (0.066), n 42 | 0.386 (0.057), n 44 | -0.050 (0.087) |
| tier 1 share, start 9B state | 0.325 (0.035), n 80 | 0.304 (0.042), n 63 | -0.021 (0.055) |
| tier 1 share, start s0 | 0.302 (0.053), n 48 | 0.365 (0.052), n 63 | +0.063 (0.074) |
| tier 1 share, L 1 | 0.449 (0.036), n 107 | 0.420 (0.039), n 94 | -0.028 (0.053) |
| tier 1 share, L 2 | 0.174 (0.042), n 43 | 0.348 (0.057), n 44 | +0.174 (0.071) |
| tier 1 share, L 3 | 0.177 (0.077), n 16 | 0.144 (0.049), n 30 | -0.033 (0.091) |
| tier 1 share, L 4 | 0.125 (0.080), n 4 | 0.000 (0.000), n 2 | -0.125 (0.080) |

- The start tree already held the final sheets and rotations at 71 visits of updates 9 to 18 and 86 of updates 19 to 28 (final tier-1 class: 50 and 46).
- The two windows hold different entries, because entries retire once two clean unguided sessions reach the chain's G.

**The 32 entries drawn in both windows** (19 to 28 minus 9 to 18, se over entries)

| Share of unguided sessions | Difference |
|---|---|
| Tier 1 | +0.031 (0.039) |
| Same sheets + rotations | +0.044 (0.039) |
| Tier 2 or better | +0.011 (0.024) |
| G > 0 | +0.062 (0.036) |
| Clean with G >= the chain's G | +0.110 (0.031) |

These 32 are entries that did not retire in updates 9 to 18, so their first-window rates of G >= the chain's G are low by selection. The size of that effect is not measured.

### 3c. T4 repair and T1pub guided rows

Source: REC, LOG. "Guided rows" are REC's guided records (one record can cover two sessions with the same stored reply). A final class is stored only for the T4 improve chains, so class reach is not measured for these cells; the last two columns give the unguided sessions' G instead.

| cell | updates | visits | guided rows | admitted | not admitted, why | weight % of PG | ratio mean | clipped % | retired | unguided G > 0 (se over visits) | unguided G >= best guided G |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T4 repair | 9-18 | 9 | 15 | 1 | {'G<=max_on': 11, 'unclean': 3} | 0.07 | 0.9986 | 1.2 | 4 | 0.296 (0.082) | 0.229 (0.054), n 8 |
| T4 repair | 19-28 | 0 | 0 | 0 | {} | 0.00 | - | - | 0 | no visit | no visit |
| T1pub improve | 9-18 | 40 | 61 | 12 | {'G<=max_on': 29, 'unclean': 8, 'D': 10, 'G<=0': 2} | 0.52 | 1.0080 | 2.9 | 14 | 0.417 (0.045) | 0.198 (0.041), n 32 |
| T1pub improve | 19-28 | 40 | 63 | 10 | {'G<=max_on': 27, 'G<=0': 7, 'unclean': 7, 'D': 12} | 0.60 | 1.0210 | 4.5 | 8 | 0.342 (0.050) | 0.137 (0.033), n 28 |
| T1pub repair | 9-18 | 80 | 134 | 4 | {'G<=0': 39, 'unclean': 83, 'G<=max_on': 8} | 0.15 | 1.0010 | 1.0 | 7 | 0.123 (0.021) | 0.250 (0.056), n 12 |
| T1pub repair | 19-28 | 80 | 129 | 3 | {'unclean': 96, 'G<=max_on': 5, 'G<=0': 25} | 0.09 | 1.0013 | 1.1 | 2 | 0.110 (0.016) | 0.130 (0.037), n 9 |

All 56 T4 repair bridge entries were retired by update 11, and the cell had no bridge visit after that.

**Per update**

| update | T4 repair: visits, guided, admitted, weight %, retired | T1pub improve: visits, guided, admitted, weight %, retired | T1pub repair: visits, guided, admitted, weight %, retired |
|---|---|---|---|
| 9 | 3, 5, 0, 0.00, 2 | 4, 4, 2, 1.23, 0 | 8, 16, 2, 0.60, 1 |
| 10 | 3, 4, 1, 0.80, 1 | 4, 5, 1, 0.11, 2 | 8, 13, 0, 0.00, 1 |
| 11 | 3, 6, 0, 0.00, 1 | 4, 5, 1, 0.74, 2 | 8, 12, 0, 0.00, 1 |
| 12 | 0, 0, 0, 0.00, 0 | 4, 8, 2, 0.27, 1 | 8, 13, 1, 0.85, 0 |
| 13 | 0, 0, 0, 0.00, 0 | 4, 7, 2, 0.27, 0 | 8, 15, 0, 0.00, 2 |
| 14 | 0, 0, 0, 0.00, 0 | 4, 6, 0, 0.00, 3 | 8, 13, 0, 0.00, 1 |
| 15 | 0, 0, 0, 0.00, 0 | 4, 6, 1, 0.93, 2 | 8, 14, 1, 0.18, 1 |
| 16 | 0, 0, 0, 0.00, 0 | 4, 7, 1, 0.86, 2 | 8, 13, 0, 0.00, 0 |
| 17 | 0, 0, 0, 0.00, 0 | 4, 7, 1, 0.86, 1 | 8, 13, 0, 0.00, 0 |
| 18 | 0, 0, 0, 0.00, 0 | 4, 6, 1, 0.11, 1 | 8, 12, 0, 0.00, 0 |
| 19 | 0, 0, 0, 0.00, 0 | 4, 7, 1, 0.45, 1 | 8, 13, 0, 0.00, 0 |
| 20 | 0, 0, 0, 0.00, 0 | 4, 6, 1, 0.93, 2 | 8, 12, 0, 0.00, 0 |
| 21 | 0, 0, 0, 0.00, 0 | 4, 6, 1, 0.87, 1 | 8, 14, 0, 0.00, 0 |
| 22 | 0, 0, 0, 0.00, 0 | 4, 4, 2, 1.14, 0 | 8, 13, 0, 0.00, 0 |
| 23 | 0, 0, 0, 0.00, 0 | 4, 7, 1, 0.83, 0 | 8, 13, 0, 0.00, 0 |
| 24 | 0, 0, 0, 0.00, 0 | 4, 6, 1, 0.73, 0 | 8, 13, 1, 0.30, 0 |
| 25 | 0, 0, 0, 0.00, 0 | 4, 6, 0, 0.00, 0 | 8, 13, 0, 0.00, 0 |
| 26 | 0, 0, 0, 0.00, 0 | 4, 8, 0, 0.00, 1 | 8, 14, 2, 0.59, 0 |
| 27 | 0, 0, 0, 0.00, 0 | 4, 7, 2, 1.14, 3 | 8, 13, 0, 0.00, 2 |
| 28 | 0, 0, 0, 0.00, 0 | 4, 6, 1, 0.01, 0 | 8, 11, 0, 0.00, 0 |

## 4. Held-aside 20 % of the 27B-tree states (T4)

Source: REC, `pool_gpk1i/fixed_27b.jsonl` (86 T4 improve and 25 T4 repair states).

**These states were trained on.** They were never drawn as bridge starts, so they carry no guided row. The sampler uses them as one of the two sources of fixed starts (`impl_gpk1i/dopt_rl/pool_gpk1.py`), with eight unguided sessions each, and those sessions enter the policy gradient. Their unguided G is therefore stored:

| cell | updates | groups | states | sessions | sessions with a nonzero advantage | mean G (se over groups) | G > 0 |
|---|---|---|---|---|---|---|---|
| T4 improve | 1-8 | 48 | 38 | 384 | 328 | 0.266 (0.068) | 0.372 (0.043) |
| T4 improve | 9-18 | 60 | 43 | 480 | 400 | 0.238 (0.073) | 0.335 (0.034) |
| T4 improve | 19-28 | 60 | 43 | 480 | 360 | 0.312 (0.071) | 0.398 (0.043) |
| T4 repair | 1-8 | 32 | 19 | 256 | 216 | 0.161 (0.024) | 0.352 (0.055) |
| T4 repair | 9-18 | 50 | 21 | 400 | 376 | 0.239 (0.019) | 0.527 (0.042) |
| T4 repair | 19-28 | 55 | 20 | 440 | 424 | 0.245 (0.018) | 0.550 (0.041) |

**Same state, later minus earlier window** (mean G, se over states)

| Cell | 19-28 minus 9-18 | 19-28 minus 1-8 |
|---|---|---|
| T4 improve | +0.010 (0.020), 28 states | -0.002 (0.068), 21 states |
| T4 repair | -0.011 (0.015), 18 states | +0.056 (0.018), 17 states |

G on T4 states that were never trained on: not measured; no such sessions are stored.

## 5. T2pub_15, T2pub_21, T3_cantilever_0244

Source: EP-g, EP-f (episode footers give q and S_40; raw). "Behind" = gpk1g28's incumbent q below fcr1g17's of the same seed at that call; "behind for good" = from that call to call 40.

| problem, seed | arm | solve | refused | malformed | divergence | revisit | other | think budget | first feasible | q5 | q10 | q20 | q30 | q40 | S_40 | gpk1g28 behind: first call | behind for good from call |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T2pub_15 s0 | gpk1g28 | 39 | 0 | 0 | 1 | 0 | 0 | 2 | 1 | 0.500 | 0.624 | 0.972 | 0.981 | 0.994 | 0.887 | 4 | not at call 40 |
| T2pub_15 s0 | fcr1g17 | 37 | 1 | 0 | 2 | 0 | 0 | 0 | 1 | 0.615 | 0.752 | 0.801 | 0.866 | 0.941 | 0.840 | | |
| T2pub_15 s1 | gpk1g28 | 35 | 2 | 0 | 3 | 0 | 0 | 0 | 3 | 0.500 | 0.500 | 0.500 | 0.571 | 0.609 | 0.535 | 1 | 1 |
| T2pub_15 s1 | fcr1g17 | 38 | 0 | 0 | 2 | 0 | 0 | 1 | 1 | 0.534 | 0.817 | 0.944 | 0.966 | 0.988 | 0.905 | | |
| T2pub_15 s2 | gpk1g28 | 37 | 0 | 0 | 3 | 0 | 0 | 0 | 1 | 0.500 | 0.500 | 0.500 | 0.553 | 0.612 | 0.553 | 12 | 12 |
| T2pub_15 s2 | fcr1g17 | 37 | 1 | 0 | 2 | 0 | 0 | 0 | 1 | 0.500 | 0.500 | 0.783 | 0.842 | 0.873 | 0.759 | | |
| T2pub_15 mean of 3 | gap gpk1g28 - fcr1g17 | | | | | | | | | -0.050 | -0.148 | -0.185 | -0.189 | -0.196 | | 1 | 1 |
| T2pub_21 s0 | gpk1g28 | 35 | 2 | 0 | 3 | 0 | 0 | 1 | 0 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 4 | 4 |
| T2pub_21 s0 | fcr1g17 | 32 | 1 | 0 | 7 | 0 | 0 | 0 | 0 | 0.514 | 0.746 | 0.922 | 0.942 | 0.957 | 0.876 | | |
| T2pub_21 s1 | gpk1g28 | 38 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0.500 | 0.604 | 0.618 | 0.702 | 0.844 | 0.705 | 1 | 1 |
| T2pub_21 s1 | fcr1g17 | 36 | 0 | 0 | 4 | 0 | 0 | 0 | 0 | 0.702 | 0.734 | 0.780 | 0.867 | 0.928 | 0.832 | | |
| T2pub_21 s2 | gpk1g28 | 37 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0.647 | 0.809 | 0.913 | 0.951 | 0.957 | 0.883 | 4 | not at call 40 |
| T2pub_21 s2 | fcr1g17 | 38 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0.838 | 0.838 | 0.902 | 0.925 | 0.945 | 0.890 | | |
| T2pub_21 mean of 3 | gap gpk1g28 - fcr1g17 | | | | | | | | | -0.136 | -0.135 | -0.191 | -0.194 | -0.176 | | 1 | 1 |
| T3_cantilever_0244 s0 | gpk1g28 | 40 | 0 | 0 | 0 | 0 | 0 | 1 | 2 | 0.605 | 0.615 | 0.644 | 0.678 | 0.682 | 0.644 | 4 | 4 |
| T3_cantilever_0244 s0 | fcr1g17 | 39 | 1 | 0 | 0 | 0 | 0 | 5 | 4 | 0.719 | 0.822 | 0.897 | 0.916 | 0.925 | 0.847 | | |
| T3_cantilever_0244 s1 | gpk1g28 | 40 | 0 | 0 | 0 | 0 | 0 | 2 | 5 | 0.500 | 0.632 | 0.672 | 0.679 | 0.685 | 0.620 | 4 | 4 |
| T3_cantilever_0244 s1 | fcr1g17 | 39 | 1 | 0 | 0 | 0 | 0 | 2 | 4 | 0.678 | 0.871 | 0.894 | 0.920 | 0.927 | 0.850 | | |
| T3_cantilever_0244 s2 | gpk1g28 | 40 | 0 | 0 | 0 | 0 | 0 | 4 | 5 | 0.624 | 0.624 | 0.782 | 0.842 | 0.861 | 0.747 | 6 | 6 |
| T3_cantilever_0244 s2 | fcr1g17 | 39 | 1 | 0 | 0 | 0 | 0 | 2 | 6 | 0.000 | 0.803 | 0.867 | 0.902 | 0.915 | 0.800 | | |
| T3_cantilever_0244 mean of 3 | gap gpk1g28 - fcr1g17 | | | | | | | | | +0.110 | -0.208 | -0.187 | -0.179 | -0.180 | | 4 | 6 |
