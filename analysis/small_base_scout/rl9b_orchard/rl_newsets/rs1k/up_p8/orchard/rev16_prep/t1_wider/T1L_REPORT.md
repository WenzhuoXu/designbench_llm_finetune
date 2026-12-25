# T1L cell: LOADBench two- and three-stage op-amps, admission (12-25)

Admission only; nothing is wired into `impl_rev16`. `TR` = trace `/trace/scratch/biosimmlab/wxu2/dopt`; results in `TR/rs16/t1l/adm`
(`tasks.jsonl`, `box.json`, `summary.json`). 9,371 solves, 18.9 CPU-h, median 6.5 s a solve with 24 in parallel.

**4,780 of 4,825 test points are admitted, on 47 topologies (36 two-stage with 3,692 tasks, 11 three-stage with 1,088).**

**The 12 target lines leave no slack.** A target is the reading of a point on the topology's Pareto front, taken exactly and without tolerance.
In the release's own values, no other stored front point (test or train, about 1,000 per topology) is as good on all 12 lines, for any of the 4,825
test points. The only design known to meet a task is the point itself, with margin 0 on every line. The targets are trace's readings. For T1s, 20
of 3,251 readings differed between trace and Orchard, so a T1L point's margins on Orchard can fall below 0; that has not been measured.

## Files

- On disk: `FinalPOFtest.csv` and `FinalPOFtrain.csv` for 38 two-stage and 11 three-stage topologies, in `TR/inv/lb_release/<family>/<topology>/`
  (Zenodo 21759759). 6 two-stage and 7 three-stage topologies have no such file.
- On disk: `TR/inv/lb_scripts/inverse_sizing.py` (github.com/FilipeAz/LOADBench-Scripts, commit 03cc4562). Nothing was fetched.
- Rule in it (`METRIC_DIRECTION`): higher is better for DC gain, ft, phase margin, SR+, ICMR max, Vout max; lower for power, SR-, offset, ICMR min,
  Vout min, area. Signed and exact, no tolerance.

## Admitted tasks per topology

The parameter column counts the release's columns, including those tied to another device and the multipliers. Independent W, L and C:
11 to 32 per topology, median 23.

| topology | stage | free parameters | test points | admitted | left out |
|---|---|---|---|---|---|
| SimpleTwo 10_10 | two | 37 | 103 | 102 | Table 2 1 |
| SimpleTwo 10_8 | two | 49 | 103 | 103 | - |
| SimpleTwo 11_7 | two | 31 | 1 | 0 | Table 2 1 |
| SimpleTwo 12_10 | two | 40 | 103 | 103 | - |
| SimpleTwo 12_9 | two | 55 | 103 | 103 | - |
| SimpleTwo 1_1 | two | 17 | 103 | 102 | no reading 1 |
| SimpleTwo 1_5 | two | 30 | 103 | 103 | - |
| SimpleTwo 29_7 | two | 40 | 102 | 102 | - |
| SimpleTwo 30_8 | two | 49 | 102 | 102 | - |
| SimpleTwo 31_9 | two | 40 | 103 | 102 | Table 2 1 |
| SimpleTwo 33_7 | two | 49 | 103 | 103 | - |
| SimpleTwo 35_7 | two | 46 | 1 | 0 | Table 2 1 |
| SimpleTwo 39_7 | two | 32 | 103 | 103 | - |
| SimpleTwo 39_9 | two | 55 | 103 | 103 | - |
| SimpleTwo 3_2 | two | 37 | 103 | 103 | - |
| SimpleTwo 3_6 | two | 55 | 103 | 103 | - |
| SimpleTwo 43_10 | two | 58 | 103 | 103 | - |
| SimpleTwo 43_5 | two | 58 | 103 | 103 | - |
| SimpleTwo 43_9 | two | 58 | 103 | 102 | Table 2 1 |
| SimpleTwo 44_7 | two | 40 | 103 | 103 | - |
| SimpleTwo 46_5 | two | 64 | 102 | 102 | - |
| SimpleTwo 46_9 | two | 40 | 103 | 103 | - |
| SimpleTwo 47_1 | two | 58 | 103 | 103 | - |
| SimpleTwo 47_9 | two | 70 | 103 | 103 | - |
| SimpleTwo 4_1 | two | 31 | 102 | 102 | - |
| SimpleTwo 4_5 | two | 49 | 102 | 102 | - |
| SimpleTwo 50_3 | two | 49 | 103 | 103 | - |
| SimpleTwo 51_3 | two | 52 | 103 | 103 | - |
| SimpleTwo 55_5 | two | 64 | 103 | 103 | - |
| SimpleTwo 5_2 | two | 40 | 103 | 103 | - |
| SimpleTwo 71_5 | two | 64 | 103 | 103 | - |
| SimpleTwo 71_7 | two | 55 | 103 | 103 | - |
| SimpleTwo 72_1 | two | 55 | 102 | 102 | - |
| SimpleTwo 73_3 | two | 58 | 103 | 103 | - |
| SimpleTwo 77_7 | two | 61 | 103 | 103 | - |
| SimpleTwo 81_5 | two | 70 | 103 | 103 | - |
| SimpleTwo 8_7 | two | 25 | 99 | 98 | Table 2 1 |
| SimpleTwo 92_9 | two | 55 | 103 | 102 | Table 2 1 |
| SimpleThree 1_1_10 | three | 53 | 103 | 102 | no reading 1 |
| SimpleThree 1_1_3 | three | 53 | 103 | 102 | no reading 1 |
| SimpleThree 1_1_4 | three | 62 | 102 | 101 | no reading 1 |
| SimpleThree 1_1_5 | three | 56 | 102 | 100 | Table 2 2 |
| SimpleThree 1_1_6 | three | 65 | 103 | 95 | no reading 5; Table 2 3 |
| SimpleThree 1_1_9 | three | 56 | 102 | 94 | no reading 8 |
| SimpleThree 1_2_1 | three | 38 | 101 | 100 | no reading 1 |
| SimpleThree 47_2_1 | three | 71 | 102 | 95 | no reading 7 |
| SimpleThree 47_2_pfc1 | three | 71 | 102 | 94 | no reading 7; Table 2 1 |
| SimpleThree 54_2_1 | three | 74 | 103 | 103 | - |
| SimpleThree 8_1_7 | three | 38 | 102 | 102 | - |

Left out, 45: an objective not read 32, a Table 2 line not met 13. None was left out for a sizing rule.

## Starts

- Another train point in sha256(task id) order: the first one was used for 4,746 tasks; 34 tasks passed over one or two that gave no reading.
  No start missed zero lines. 4,514 different start rows.
- All starts meet every sizing rule; 6 starts miss a Table 2 line.
- Lines missed by the start:

| lines missed | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tasks | 14 | 125 | 336 | 624 | 860 | 890 | 831 | 610 | 367 | 102 | 21 |

| line | tasks whose start misses it | median relative miss |
|---|---|---|
| area | 2,432 | 0.23 |
| DC gain | 2,424 | 0.14 |
| offset | 2,421 | 1.15 |
| ICMR min | 2,412 | 0.29 |
| ft | 2,393 | 0.55 |
| power | 2,389 | 0.62 |
| SR- | 2,380 | 0.57 |
| SR+ | 2,373 | 0.58 |
| Vout min | 2,373 | 0.22 |
| phase margin | 2,360 | 0.14 |
| ICMR max | 2,359 | 0.07 |
| Vout max | 2,343 | 0.06 |

## Our reading against the release

All 12 objectives agree within 1e-3 (relative) on 3,860 of 4,825 test points. The rest differ mostly in SR- (645), SR+ (370) and Vout min (176);
Vout max 53, ICMR min 36, ICMR max 24, offset 21, DC gain 6, phase margin 4, ft 2, power 2. Targets use our reading, as settled.

## What LoadbenchEnv needs to carry the 12 lines

1. **Eight more performances as constraint metrics.** It passes on only power, DC gain, ft, phase margin and the share of sizing rules met. Area, SR+, SR-, offset,
   ICMR min and max, Vout min and max are already read (`perf`) but only printed.
2. **Four further limits beside the 12.** CMRR >= 40, PSRR >= 40, phase margin <= 90, all sizing rules met. The other Table 2 lines are implied by the
   targets, because every admitted point meets them. That makes 16 limits.
3. **No zero limit arises.** `ConstraintValue` refuses a limit of 0; no target is 0, and the zero lines of Table 2 (DC gain, SR+, SR-) are among
   the implied ones. The smallest offset target is 2.7e-8 V, so relative margins on that line can be very large.
4. **No objective.** The same handling as `T1sEnv`.
5. **The observed box, marked "observed, not published"**, in place of the project box: W 0.42 to 1,010 um, L 0.15 to 20.2 um, C 0.2 to 10 pF, M = 1 in every
   stored row, so SET_M has nothing to change. Now: W to 1,000, L to 30, C 0.01 to 100 pF, M 1 to 100.
6. **State text**: the 12 targets with their directions, and the CMRR, PSRR and sizing-rule lines.
7. Tied columns need nothing: the bench ties them, and in every row of both splits they equal the parameter they are tied to.
