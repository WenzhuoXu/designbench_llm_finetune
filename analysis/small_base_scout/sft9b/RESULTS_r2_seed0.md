# 9B SFT round 2: seed-0 heldout measurement (2026-12-05) and the round-3 start

## Round 2 (drc j2950)

Init run1e1c/final (AdamW restarted). 6,236 rows (1,559 per family: the 2,937 round-1 rows + 3,299 new v4 Flash rows),
133.9M tokens, 390 steps of 16 rows, lr 1e-4, 10 warm-up steps, cosine. 09:59:38 → 23:49:03 on 12-04, rc 0,
2,694 tok/s. Supervised per-token NLL (token-weighted 40-step windows) 0.864 → 0.807-0.835. Adapter drc
`/home/wxu/dopt_9b/run2/final`, sha1 bc7411c161db.

## Measurement (drc j2951, `dopt9b_eval_r2.sh` / `dopt9b_measure_r2.sh`)

The same 40 v4 heldout problems, settings and harness as round 1 (`RESULTS_seed0.md`). Method cs2_qwen35_9b, seed 0. The
round-1, base-9B, base-27B and gate episodes are the existing ones. Ran 23:53:51 → 01:35:13; 40/40 episodes verified.

### Paired, per family (per problem, at the scale of record): mean (se, W/T/L, n)

| family | r2 − base 9B dS_B | r2 − r1 dS_B | r2 − r1 dS_20 | 27B − r2 dS_B | share of the base-9B→27B S_B gap closed: r1 → r2 |
|---|---|---|---|---|---|
| T1 | +.181 (.108, 8/0/2) | +.021 (.137, 6/0/4) | +.069 (.129, 7/0/3) | +.044 (.057, 6/0/4) | 71% → 80% |
| T2 | +.226 (.047, 9/0/1) | +.118 (.037, 7/0/3) | +.119 (.040, 7/1/2) | −.033 (.029, 4/0/6) | 56% → 117% |
| T3 | +.218 (.027, 10/0/0) | +.056 (.021, 9/0/1) | +.050 (.023, 7/0/3) | +.081 (.026, 9/0/1) | 54% → 73% |
| T4 | +.190 (.063, 10/0/0) | +.045 (.030, 5/0/5) | +.079 (.068, 5/1/4) | +.211 (.027, 10/0/0) | 36% → 47% |
| all 40 | +.211 (.034, 37/0/3) | +.057 (.036, 27/0/13) | +.077 (.041, 26/2/12) | | |

### Per arm

| family | S_B: base 9B · r1 · r2 · 27B | refused / decision: base · r1 · r2 · 27B | invalid / decision: base · r1 · r2 · 27B | thinking tok / decision: base · r1 · r2 · 27B | forced close r2 | feasible@B r2 |
|---|---|---|---|---|---|---|
| T1 | .494 · .653 · .675 · .719 | .080 · .030 · .030 · .015 | .106 · .030 · .030 · .037 | 535 · 1,918 · 2,064 · 6,942 | .005 | .90 |
| T2 | .547 · .656 · .773 · .740 | .005 · .030 · .000 · .000 | .030 · .030 · .000 · .005 | 532 · 1,573 · 1,720 · 6,485 | .008 | 1.00 |
| T3 | .474 · .635 · .691 · .772 | .019 · .022 · .020 · .006 | .094 · .045 · .047 · .106 | 640 · 2,790 · 2,836 · 6,892 | .070 | 1.00 |
| T4 | .430 · .574 · .619 · .831 | .197 · .369 · .268 · .050 | .256 · .369 · .268 · .090 | 673 · 2,418 · 2,814 · 7,093 | .040 | 1.00 |

Gates (evo, greedy, phi_select, uniform) are unchanged from round 1 and stay below base 9B in every family. The Flash teacher has
no episodes on these problems. Full table: drc `/home/wxu/dopt_9b/meas_r2/compare_s1.md`; Drive `drc/home/dopt_9b/meas_r2`.

## SFT checklist on round 2

- **Gap to the teacher.** Flash on heldout is not measured. The 27B is level with Flash on train problems (`REPORT.md` §2.1),
  so it is used here as the teacher level. Measured against the 27B, round 2 is:
  - at the 27B level on T2 (−.033, se .029);
  - below it on T1 (+.044, se .057), T3 (+.081, se .026) and T4 (+.211, se .027).
  - T4 refusals remain above base (.268 vs .197).
- **Convergence.** The training loss was still falling slowly at the end of round 2. The heldout S_B rose from round 1 to
  round 2 in every family (+.057, se .036, 27/0/13), with the most data and steps added since round 1. No family has
  flattened yet.
- **Data used against data available.** Round 2 used 6,236 of 7,339 eligible v4 rows. Round 3 uses the 1,103 rows round 2
  left out plus all 12,475 rows of the 649-episode Flash 9B set (`rows_r3/RESULT.md`). After round 3, every eligible Flash
  row has been trained at least once.

## Round 3 (drc j2968), started 2026-12-05 01:39:36

`run3/GO` was written at 01:38:47, after the table above had been read: lr 1e-4 and 10 warm-up steps (WR 0.0117 of 849),
the same as rounds 1-2. The round-2 gain came with this lr and schedule, and round 3 adds new data rather than more passes
over the same rows.

The run starts from run2/final (sha1 bc7411c161db) with AdamW restarted. It trains on 13,578 rows (T1 2,962, T2 3,883,
T3 3,152, T4 3,581; sha1 5d176e3ce9b1), 849 steps of 16 rows, one pass. CHECK_CC passed. GPU 4 was idle for 4 min
between the end of the evaluation (01:35:28) and the start of the weight load (01:39:06). At 2,694 tok/s the 271.5M
tokens take ~28 h, so the run should end about 05:40 on 12-06.
