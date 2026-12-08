# 9B B1 RL run2k (run2 recipe + KL 0.05 low_var_kl to merged_run3), checkpoint 32: held-out measurement

## The run

- run2k continues run2 from step 24, so step 32 is run2 step 24 plus 8 updates with the KL term.
- Run on drc GPU 4: the waiter j3115 ran `eval_rl9b_run2k.sh` with N=32, 12-08 05:41–07:14 EST.
- All 40/40 episodes finished; rc 0. The measurement took 1 h 30; run2 step 40 took 2 h 31.

## Pipeline and sources

- The pipeline was the step-24 pipeline with the run2k source and labels; the differences are recorded in
  `rk/EVAL_RK.diff`.
- On drc: `/home/wxu/dopt_9b/rl9beval/meas_rl9b_rk32/{compare_s1.md, rescore_s1.md}`.
- On Drive: `gdrive:dopt_backup/drc/home/dopt_9b/rl9beval/meas_rl9b_rk32`.

## Policy

- merged_run3 + the LoRA of run2k `global_step_32`: r 64 / α 128, 248 modules, adapter sha1 fc00cc68, merged in bf16.
- Source: `gdrive:dopt_backup/orchard/project/dopt_b1_9b/run2k/ckpt_gpg/global_step_32/actor`. The trigger was
  ckpt_backed.list, 223 s after the checkpoint, so the fallback copy was not used.
- The shards matched the md5s of Orchard's originals. drc's merged_run3 matched Orchard's sha1.

## Settings

The settings are the same as step 24 (`RESULT.md`): cs3's measurement settings, the same 40 v4 held-out problems, seed 0.

## Total against cs3 (seed 0), all 40 problems, paired

| scale | run2k step 32 | run2 step 24 | run2 step 40 |
|---|---|---|---|
| record | **+.029 (se .027, 24/0/16)** | −.005 (.026, 22/0/18) | +.005 (.025, 22/0/18) |
| linear | +.028 (.029, 24/0/16) | +.002 (.029, 21/0/19) | +.012 (.028, 21/0/19) |
| log | +.026 (.027, 23/0/17) | −.005 (.025, 23/0/17) | +.005 (.024, 22/0/18) |
| dS_20, linear | +.032 (.031) | +.019 (.029) | +.027 (.032) |

- The record-scale figure is computed from the per-problem S_B in `rescore_s1.md`: linear for T1–T3, log for T4. Its
  family means reproduce `compare_s1.md`.
- T4_board_0044 is never feasible for cs3 (S_B 0) and is .846 at run2k step 32. That one problem is +.021 of the
  +.029. Over the other 39 problems the total is +.008.

**Mean S_B (four-family mean):**

| policy | S_B |
|---|---|
| run2k step 32 | .743 |
| run2 step 24 | .709 |
| run2 step 40 | .719 |
| cs3 | .714 |
| base 27B | .766 |

## Per family

| family | S_B rk32 (se) | S_B cs3 | dS_B rk32 paired (se, W/T/L) | dS_B run2 s24 | dS_B run2 s40 | dS_20 rk32 | objective log gain rk32 | feasible@B rk32 |
|---|---|---|---|---|---|---|---|---|
| T1 | .767 (.046) | .747 | +.020 (.033, 7/0/3) | −.028 | −.034 | +.028 (.034, 5/1/4) | −.039 (.183, 6/0/4) | 1.00 |
| T2 | .768 (.044) | .810 | −.042 (.039, 5/0/5) | −.090 | −.066 | −.042 (.049, 5/0/5) | −.068 (.029, 3/0/7) | 1.00 |
| T3 | .743 (.026) | .745 | −.002 (.019, 5/0/5) | −.024 | −.018 | +.006 (.027, 5/0/5) | −.014 (.010, 2/0/8) | 1.00 |
| T4 | .693 (.043) | .553 | +.140 (.087, 7/0/3) | +.123 | +.139 | +.128 (.088, 7/0/3) | +.848 (.470, 8/0/1) | 1.00 |

### Notable problems

**T4 lost on 3 problems.** Run2 lost on none at either step.

| problem | dS_B |
|---|---|
| board_0018 | −.131 |
| board_0031 | −.122 |
| board_0057 | −.010 |

- board_0031 ends at q@B .538, near the feasibility floor.

**T2's losses are mostly two problems.**

| problem | dS_B |
|---|---|
| naca_0078 | −.283 |
| naca_0053 | −.224 |

**T1:**
- 0181 is +.096; at run2 step 40 it was −.293.
- 0173 is +.073; at run2 step 40 it was −.332.
- 0201 is −.191, with S_20 0 for both policies.

## T4 refusals (per decision)

| policy | refused |
|---|---|
| run2k step 32 | .203 |
| run2 step 24 | .127 |
| run2 step 40 | .104 |
| cs3 | .235 |

- Invalid per decision is .217 at rk32; cs3 has .244.
- Refusals in T1–T3 are .025 / .020 / .018 at rk32 and .017 / .012 / .018 for cs3.

## Thinking tokens per decision

| family | run2k s32 | run2 s24 | run2 s40 | cs3 |
|---|---|---|---|---|
| T1 | 2,036 | 3,420 | 4,655 | 2,383 |
| T2 | 1,683 | 2,265 | 3,857 | 2,375 |
| T3 | 2,988 | 3,567 | 4,402 | 3,076 |
| T4 | 2,257 | 2,674 | 4,239 | 2,589 |

Thinking is below cs3 in all four families and below run2 step 24, the point run2k started from.

## Forced closes (think budget 8,000 hit, per decision)

| family | run2k s32 | run2 s24 | run2 s40 | cs3 |
|---|---|---|---|---|
| T1 | .015 | .096 | .236 | .017 |
| T2 | .010 | .013 | .117 | .015 |
| T3 | .062 | .090 | .186 | .072 |
| T4 | .020 | .055 | .159 | .035 |

Malformed per decision at rk32:

| family | malformed |
|---|---|
| T1 | .005 |
| T2 | .000 |
| T3 | .010 |
| T4 | .014 |

## Against the base models

| comparison | linear | log |
|---|---|---|
| base 27B (3-seed mean) − rk32, dS_B | +.018 (.023, 22/0/18) | +.025 (.022) |
| rk32 − base Qwen3.5-9B, dS_B | +.264 (.026, 40/0/0) | +.243 (.025) |

At run2 step 40 the base 27B gap was +.033 (linear) and +.046 (log).

## Not computed

- rk32 − run2 step 24, paired per problem.
- The horizon table and the call breakdown for rk32.
