# 9B B1 RL run2, checkpoint 24: held-out measurement

Run on drc GPU 4, job j3099, 12-07 12:19–14:28 EST. All 40/40 episodes finished; rc 0.

## Sources

On drc, `/home/wxu/dopt_9b/rl9beval/meas_rl9b_g24/`:
- `compare_s1.md`;
- `rescore_s1.md`;
- `../breakdown/breakdown_rl9b.md` (call breakdown, j3102).

The Drive copy is `gdrive:dopt_backup/drc/home/dopt_9b/rl9beval/meas_rl9b_g24`, written by gbk.sh at the end of j3099.

## Policy

The policy is merged_run3 (Qwen3.5-9B + run3 SFT adapter) + the LoRA of run2 `global_step_24`:
- r 64 / α 128;
- 248 modules;
- adapter sha1 c3afece8;
- merged in bf16.

The step-24 shards matched Orchard's md5. drc's merged_run3 matched Orchard's sha1.

## Settings

The settings are cs3's measurement settings:
- T 1.0, top-p .95, top-k 20, presence 1.5;
- think 8,000 with forced close;
- answer cap 1,024;
- k_recent 3;
- B 40;
- max-model-len 131072;
- harness repo_meas 55159df;
- the same 40 v4 held-out problems, seed 0.

## How it is compared

- **Reference:** cs3 (SFT round 3) seed 0.
- **Paired:** RL − cs3 per problem: mean (se, W/T/L).
- **Base 27B:** shown beside, with 3 seeds.
- **Scale:** S at the scale of record (T4 log).

## Per family

| family | S_B RL (se) | S_B cs3 | dS_B paired | S_20 RL | S_20 cs3 | dS_20 paired | objective log gain | S_B base 27B | feasible@B RL / cs3 | think tok/decision RL / cs3 | forced close RL / cs3 | malformed RL / cs3 | refused RL / cs3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T1 | .718 (.091) | .747 | −.028 (.073, 5/0/5) | .653 | .604 | +.049 (.075, 5/0/5) | +.014 (.073, 5/0/4) | .719 | .90 / 1.00 | 3,420 / 2,383 | .096 / .017 | .002 / .000 | .010 / .017 |
| T2 | .719 (.045) | .810 | −.090 (.042, 4/0/6) | .610 | .713 | −.103 (.052, 4/0/6) | −.053 (.040, 3/0/7) | .740 | 1.00 / 1.00 | 2,265 / 2,375 | .013 / .015 | .000 / .000 | .037 / .012 |
| T3 | .721 (.018) | .745 | −.024 (.016, 3/0/7) | .639 | .649 | −.010 (.019, 5/0/5) | −.039 (.017, 2/0/8) | .772 | 1.00 / 1.00 | 3,567 / 3,076 | .090 / .072 | .005 / .015 | .010 / .018 |
| T4 | .676 (.037) | .553 | +.123 (.043, 10/0/0) | .577 | .469 | +.108 (.041, 9/0/1) | +.801 (.200, 9/0/0) | .831 | 1.00 / .90 | 2,674 / 2,589 | .055 / .035 | .012 / .010 | .127 / .235 |

## Overall

- **Mean of the four family dS_B:** −.005, se ≈ .024 from the family se's.
- **All 40 problems, paired against cs3:**

  | scale | dS_B | dS_20 |
  |---|---|---|
  | record | −.005 (.026, 22/0/18) | — |
  | linear | +.002 (.029, 21/0/19) | +.019 (.029) |
  | log | −.005 (.025, 23/0/17) | +.007 |

- **Mean S_B:** RL .709, cs3 .714, base 27B .766.
- **Against base 27B:**

  | comparison | dS_B |
  |---|---|
  | base 27B (3-seed mean) − RL, linear | +.043 (.021, 26/0/14) |
  | base 27B (3-seed mean) − RL, log | +.056 (.022) |
  | RL − base 27B s0, scale of record | −.047 (.022, 12/0/28) |

- **Against base Qwen3.5-9B:** +.238 (.030, 37/1/2).

## What changed against cs3

**T4 gained everywhere.**
- 10/0/0 problems better, with refusals down from .235 to .127 per decision.
- All 10 problems were feasible at B; cs3 had 9.
- Calls to first feasible were 4.0 fewer on average, earlier on 5 problems and later on none. That average counts
  cs3's never-feasible problem at 41 calls.

**T2 lost** −.090, 4/0/6.

**T1 had one problem that was never feasible.**
- T1_ldo_simple_0181 has q 0 at every horizon. cs3 reached feasibility on it.
- That one problem is about −.07 of T1's family mean.

**Early gains do not last.**

| horizon | S@10 | S@20 | S@30 | S@40 |
|---|---|---|---|---|
| RL − cs3 (se) | +.026 (.025) | +.011 (.027) | −.003 (.026) | −.005 (.026) |

- In T1 the feasible-hit rate per charged call falls from .330 in calls 1–20 to .225 in calls 21–40. cs3 rises from .365 to .420.
- Over all families, RL's improvement hit rate is .306 in calls 1–20 and .321 in calls 21–40. cs3's is .291 and .309.

**Thinking changes by family.**
- Per decision, thinking is longer in T1 (3,420 vs 2,383) and T3 (3,567 vs 3,076), and level in T2 and T4.
- In T1 thinking rises with call index:
  - think tokens 2,742 → 3,218 → 3,765 → 3,917;
  - forced close .07 → .13.
- The 27B RL shortened its thinking instead, 5,681 → 4,454 tokens over the episode.
