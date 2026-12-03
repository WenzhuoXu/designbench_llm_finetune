# Cold-start teacher pilot1 on T1–T4 (2026-12-02)

## Setup

- **Problems:** family set v2, 10 per family (the first 5 repair and the first 5 headroom starts by problem_id), B = 40, thinking budget 8,000.
- **Teacher:** DeepSeek-V4.1-Flash-1017 via OpenRouter on deepinfra/fp8. It ran 40 episodes and none failed.
- **Effort:** low, chosen by the calibration in `effort_report.json`. The first draws fit at these rates: max 0.40, high 0.72, low 0.93.
- **Comparators:** 3 seeds each. The gates are uniform, greedy, phi_select and evo; the references are turbo, cmaes and nsga2.
- **Compute:** trace cpuonly-debug, jobs 774472 (run) and 774531 (finish).

## Outputs

- **Trace:** `/trace/scratch/biosimmlab/wxu2/dopt/runs/harness/pilot1/`
- **Drive:** `gdrive:dopt_backup/trace/scratch/dopt/runs/harness/pilot1`, 941 files, 649 MB, md5 checked. The trace copy is kept.

## Scores

Each cell gives the value at 20 calls / at B. The teacher has n = 10 episodes per family; each comparator method has n = 30.

| family | teacher S | teacher feas | best gate S | best gate feas | best reference S |
|---|---|---|---|---|---|
| T1_analog | 0.579 / 0.687 | 0.60 / 0.80 | uniform 0.275 / 0.297 | 0.57 / 0.60 | turbo 0.355 / 0.432 |
| T2_airfoil | 0.646 / 0.757 | 1.00 / 1.00 | greedy 0.304 / 0.406 | 0.60 / 0.77 | cmaes 0.393 / 0.504 |
| T3_frame | 0.905 / 0.951 | 1.00 / 1.00 | greedy 0.305 / 0.330 | 0.50 / 0.50 | turbo 0.271 / 0.275 |
| T4_thermal | 0.931 / 0.966 | 1.00 / 1.00 | greedy 0.259 / phi_select 0.275 | 0.50 / 0.53 | turbo 0.264 / 0.302 |

The full method table is in `report.md` on trace.

## Teacher decisions

| family | decisions | accepted | eligible | redraws | format refusals | Qwen thinking p50 / p90 / max (first draws) |
|---|---|---|---|---|---|---|
| T1 | 402 | 0.99 | 392 | 24 | 1 | 1,495 / 6,082 / 13,546 |
| T2 | 401 | 0.99 | 393 | 15 | 0 | 647 / 2,625 / 16,007 |
| T3 | 391 | 0.89 | 345 | 105 | 0 | 3,876 / 11,628 / 34,375 |
| T4 | 276 | 1.00 | 247 | 13 | 0 | 1,348 / 4,547 / 11,416 |

**Rows:** 988, which is 247 per family; T4's supply of 247 sets the quota. Repair / improve rows per family:

| family | repair | improve |
|---|---|---|
| T1 | 52 | 195 |
| T2 | 7 | 240 |
| T3 | 9 | 238 |
| T4 | 13 | 234 |

**Spend:** $2.64 in total (calibration $0.53, run $2.12) against a $10 cap.

## Replay

- **Teacher:** 40 of 40 episodes replay.
- **Comparators:** 829 of 840 episodes replay. The 11 that do not are all T2 XFOIL calls.
  - The log reads "viscous solution did not converge"; the replay reads "XFOIL timed out after 60 s".
  - Both are failed calls, so scores and ledgers match.
  - The failure text depends on machine load.

## Per-problem facts

### T1: phase-margin readings out of range

- PM_deg above 180° appears in all 10 T1 problems, up to 2,787°, and 622 feasible designs read above 180°. A −1e9 sentinel also occurs.
- The Ramos_PFC start design reads 309.7°.
- Three teacher incumbents are feasible only at PM above 180°:

  | problem | PM_deg |
  |---|---|
  | HoiLee_0004 | 201° |
  | NMCF_0000 | 238° |
  | Ramos_0007 | 219° |

### T4: added cost reaches its floor of 0

- The teacher moves the components toward the cold plate and removes every spreader. This brings added cost to 0.0 within 2–4 calls on 4 problems.
- On all 10 problems it ends at 0.14 USD or less, against better witnesses of 3.2–43 USD.
- q therefore saturates at 1 above the witness.

### T3: incumbents at all limits

- Teacher incumbents sit at all three limits: FOS_buckling, FOS_yielding and deflection.
- They are 5–35% below the better witness.

### Repair starts

- On T3, 0 of 60 gate episodes reach feasibility.
- On T4, 1 of 60 does.
- The teacher repairs all 10 T3 and T4 repair starts.
- On T1 the teacher repairs 3 of 5. It does not reach feasibility on DFCFC1_0010 or DFCFC2_0012.
