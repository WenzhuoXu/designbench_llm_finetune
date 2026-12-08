# 9B B1 RL run2, checkpoint 40: held-out measurement

Run on drc GPU 4, job j3111, 12-07 23:05 – 12-08 01:40 EST. All 40/40 episodes finished; rc 0.

The pipeline was the unchanged step-24 pipeline, `eval_rl9b.sh` with N=40.

## Sources

On drc, `/home/wxu/dopt_9b/rl9beval/meas_rl9b_g40/`:
- `compare_s1.md`;
- `rescore_s1.md`.

The Drive copy is `gdrive:dopt_backup/drc/home/dopt_9b/rl9beval/meas_rl9b_g40`, written at 01:40:28.

## Policy

The policy is merged_run3 + the LoRA of run2 `global_step_40`:
- r 64 / α 128;
- 248 modules;
- adapter sha1 a699c196;
- merged in bf16.

The step-40 shards matched the md5s of Orchard's originals (`expected/ckpt_g40.md5`). drc's merged_run3 matched Orchard's sha1.

## Settings

The settings are the same as step 24 (`RESULT.md`): cs3's measurement settings, the same 40 v4 held-out problems, seed 0.

## Total against cs3 (seed 0), all 40 problems, paired

| scale | step 40 dS_B | step 24 dS_B | step 40 dS_20 | step 24 dS_20 |
|---|---|---|---|---|
| record | **+.005 (se .025, 22/0/18)** | −.005 (.026, 22/0/18) | — | — |
| linear | +.012 (.028, 21/0/19) | +.002 (.029, 21/0/19) | +.027 (.032) | +.019 (.029) |
| log | +.005 (.024, 22/0/18) | −.005 (.025, 23/0/17) | +.014 (.027) | +.007 |

The record-scale figure is computed from the per-problem S_B in `rescore_s1.md`: linear for T1–T3, log for T4. Its
family means reproduce `compare_s1.md` to the third decimal.

**Mean S_B (four-family mean):**

| policy | S_B |
|---|---|
| step 40 | .719 |
| step 24 | .709 |
| cs3 | .714 |
| base 27B | .766 |

## Per family

| family | S_B step 40 (se) | S_B step 24 | S_B cs3 | dS_B step 40 paired (se, W/T/L) | dS_B step 24 paired | dS_20 step 40 | objective log gain step 40 / step 24 | feasible@B 40 / 24 / cs3 |
|---|---|---|---|---|---|---|---|---|
| T1 | .712 (.070) | .718 | .747 | −.034 (.052, 4/0/6) | −.028 (.073, 5/0/5) | +.013 (.088, 4/0/6) | −.295 (.141) / +.014 | 1.00 / .90 / 1.00 |
| T2 | .743 (.049) | .719 | .810 | −.066 (.057, 4/0/6) | −.090 (.042, 4/0/6) | −.075 (.058, 5/0/5) | −.031 (.050) / −.053 | 1.00 / 1.00 / 1.00 |
| T3 | .727 (.027) | .721 | .745 | −.018 (.014, 4/0/6) | −.024 (.016, 3/0/7) | −.011 (.016, 4/0/6) | −.022 (.012) / −.039 | 1.00 / 1.00 / 1.00 |
| T4 | .692 (.039) | .676 | .553 | +.139 (.048, 10/0/0) | +.123 (.043, 10/0/0) | +.137 (.042, 9/0/1) | +.840 (.284) / +.801 | 1.00 / 1.00 / .90 |

### Notable problems

**T1.**
- T1_ldo_simple_0181 was never feasible at step 24. At step 40 it is feasible late: q@B .704, S_B .360 against cs3's .653.
- T1_Peng_ACBC_Pin_3_0173 is .430 against cs3's .762.
- Together these two problems are −.063 of T1's −.034.

**T4.**
- On T4_board_0044 cs3 was never feasible (S_B 0); step 40 has .496.
- Without that problem T4 is +.100 over the other 9.

## T4 refusals (per decision)

| policy | refused |
|---|---|
| step 40 | .104 |
| step 24 | .127 |
| cs3 | .235 |

Invalid per decision is .111 at step 40, against .244 for cs3.

## Thinking tokens per decision

| family | step 40 | step 24 | cs3 | base 27B |
|---|---|---|---|---|
| T1 | 4,655 | 3,420 | 2,383 | 6,942 |
| T2 | 3,857 | 2,265 | 2,375 | 6,485 |
| T3 | 4,402 | 3,567 | 3,076 | 6,892 |
| T4 | 4,239 | 2,674 | 2,589 | 7,093 |

Thinking grew from step 24 to step 40 in every family: T1 +36%, T2 +70%, T3 +23%, T4 +59%.

## Forced closes (think budget 8,000 hit, per decision)

| family | step 40 | step 24 | cs3 |
|---|---|---|---|
| T1 | .236 | .096 | .017 |
| T2 | .117 | .013 | .015 |
| T3 | .186 | .090 | .072 |
| T4 | .159 | .055 | .035 |

- The self-closed rate is 1 − forced close, about .83 as the mean of the four families.
- Malformed per decision at step 40:

  | family | malformed |
  |---|---|
  | T1 | .000 |
  | T2 | .000 |
  | T3 | .010 |
  | T4 | .007 |

## Against the base models

| comparison | linear | log |
|---|---|---|
| base 27B (3-seed mean) − step 40, dS_B | +.033 (.014, 25/0/15) | +.046 (.016) |
| base 27B (3-seed mean) − step 24, dS_B | +.043 (.021, 26/0/14) | +.056 (.022) |
| step 40 − base Qwen3.5-9B, dS_B | +.248 (.032, 38/0/2) | +.221 (.028) |

## Not computed

- Step 40 − step 24, paired per problem.
- The S@10/20/30/40 horizon table and the call breakdown (`run_steps.sh`, `run_breakdown.sh`) for step 40.
