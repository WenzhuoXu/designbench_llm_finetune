# Three-seed cs3 reference: g40 and rk32 restated, readout D at three seeds (coordinator 12-09 01:45, orders 1 and 2)

CPU only, stored episodes only, on drc. Scripts: `readout_seed3.py` (imports `../hzn2_prep/readout_d.py` unchanged),
`run_seed3.sh`. Full tables on drc `rl9beval/seed3/out/seed3_order2.{md,json}`; Drive
`gdrive:dopt_backup/drc/home/dopt_9b/rl9beval/seed3/`.

## Inputs

| arm | episodes |
|---|---|
| cs3 seeds 0, 1, 2 | `rl9beval/meas_cs3_s12/runs/sft/episodes_T*/cs3_qwen35_9b/*__s{0,1,2}.jsonl` (seed 0 = md5-checked copies of meas_r3) |
| g40 (run2 step 40), seed 0 | `rl9beval/meas_rl9b_g40/runs/sft/episodes_T*/b1rl_qwen35_9b_g40/*__s0.jsonl` |
| rk32 (run2k step 32), seed 0 | `rl9beval/meas_rl9b_rk32/runs/sft/episodes_T*/b1rl_qwen35_9b_rk32/*__s0.jsonl` |

- 40 paired problems per arm-seed, B = 40, 0 failed or excluded episodes.
- Problem files' sha256/16: T1 7303320373698f3f, T2 4fee7ef481c01536, T3 3a9e29ad393866d5, T4 472217f162ac69d6.
- Scale of record: T4 log, the others linear.
- **Seed 0 reproduces readout D exactly** (`../hzn2_prep/RESULT_D.md`):
  - S_B: cs3 .714, g40 .719, rk32 .743.
  - dS_B per family: g40 −.034 / −.066 / −.018 / +.139; rk32 +.020 / −.042 / −.002 / +.140.
  - The (a)/(b) split.
  - The bounds: +.013 / +.028 / +.032.
  - cs3 first feasible call: 3.10 overall, T4 3.89 (n 9).
- The pooled per-decision quantities reproduce `meas_cs3_s12/compare_s3.md`. For example, T4: think 2370, forced close .032, refused .218.

Definitions:

- A problem's **arm value** is the mean of S_B over the arm's seeds.
- **d** is the per-problem (arm value − cs3 three-seed mean), averaged over the cell. Its se is over problems.
- **cs3 seed sd** is the sd over cs3's three seeds of the cell mean.

## 1. S_B per seed

| arm | seed | all | T1 | T2 | T3 | T4 | all w/o T4_board_0044 | T4 w/o T4_board_0044 |
|---|---|---|---|---|---|---|---|---|
| cs3 | 0 | .714 | .747 | .810 | .745 | .553 | .732 | .615 |
| cs3 | 1 | .745 | .802 | .779 | .703 | .695 | .752 | .719 |
| cs3 | 2 | .722 | .737 | .784 | .670 | .697 | .720 | .683 |
| cs3 | mean (se_seeds; se_problems) | .727 (.009; .021) | .762 (.020; .047) | .791 (.009; .039) | .706 (.022; .039) | .648 (.048; .033) | .734 (.009; .020) | .672 (.031; .025) |
| g40 | 0 | .719 | .712 | .743 | .727 | .692 | .724 | .714 |
| rk32 | 0 | .743 | .767 | .768 | .743 | .693 | .740 | .676 |

## 2. g40 and rk32 against the cs3 three-seed mean

| arm | cell (n) | d (se) W/L | cs3 seed sd (se_seeds) | d vs cs3 s0 | d vs s1 | d vs s2 |
|---|---|---|---|---|---|---|
| g40 | all (40) | −.008 (.019) 24/16 | .016 (.009) | +.005 | −.026 | −.003 |
| g40 | T1 (10) | −.050 (.050) 4/6 | .035 (.020) | −.034 | −.090 | −.025 |
| g40 | T2 (10) | −.048 (.045) 5/5 | .016 (.009) | −.066 | −.036 | −.041 |
| g40 | T3 (10) | +.021 (.023) 7/3 | .038 (.022) | −.018 | +.024 | +.057 |
| g40 | T4 (10) | +.044 (.024) 8/2 | .082 (.048) | +.139 | −.002 | −.004 |
| g40 | all w/o T4_board_0044 (39) | −.010 (.020) 23/16 | .016 (.009) | −.007 | −.027 | +.005 |
| g40 | T4 w/o T4_board_0044 (9) | +.042 (.027) 7/2 | .053 (.031) | +.100 | −.005 | +.032 |
| rk32 | all (40) | +.016 (.019) 23/17 | .016 (.009) | +.029 | −.002 | +.021 |
| rk32 | T1 (10) | +.005 (.034) 6/4 | .035 (.020) | +.020 | −.035 | +.029 |
| rk32 | T2 (10) | −.023 (.030) 4/6 | .016 (.009) | −.042 | −.011 | −.016 |
| rk32 | T3 (10) | +.037 (.033) 6/4 | .038 (.022) | −.002 | +.040 | +.073 |
| rk32 | T4 (10) | +.045 (.052) 7/3 | .082 (.048) | +.140 | −.002 | −.004 |
| rk32 | all w/o T4_board_0044 (39) | +.006 (.016) 22/17 | .016 (.009) | +.008 | −.012 | +.020 |
| rk32 | T4 w/o T4_board_0044 (9) | +.004 (.035) 6/3 | .053 (.031) | +.061 | −.043 | −.007 |

The two problems that are never feasible in one cs3 seed are shown as S_B (first feasible call):

| problem | cs3 s0 | cs3 s1 | cs3 s2 | g40 s0 | rk32 s0 |
|---|---|---|---|---|---|
| T4_board_0044 | 0 (never) | .477 (27) | .822 (7) | .496 (12) | .846 (5) |
| T3_tower_0243 | .620 (7) | .601 (4) | 0 (never) | .615 (4) | .710 (6) |

- The seed-0 T4 gains of g40 (+.139) and rk32 (+.140) are measured against cs3's lowest T4 seed. Against seeds 1 and 2 they are −.002 to −.004.
- Against the three-seed mean, T4 is +.044 (se .024) for g40 and +.045 (.052) for rk32. With T4_board_0044 left out, it is +.042 (.027) for g40 and +.004 (.035) for rk32.
- The T3 differences against cs3 s2 (+.057, +.073) carry T3_tower_0243, which is never feasible in that seed.

## 3. Readout-D bounds on cs3 at three seeds

Gain over cs3's own S_B. se_problems is over the per-problem three-seed mean gain. se_seeds is over the three per-seed cell gains.

| cell (n) | S_B | (i) no-design calls removed | (ii) first feasible at teacher train mean | both | per seed, both (s0 / s1 / s2) |
|---|---|---|---|---|---|
| all (40) | .727 | +.015 (.005; .002) | +.029 (.009; .001) | **+.034 (.009; .001)** | +.032 / +.033 / +.036 |
| T1 (10) | .762 | +.004 (.002; .001) | +.040 (.027; .009) | +.040 (.027; .009) | +.042 / +.023 / +.055 |
| T2 (10) | .791 | +.002 (.002; .002) | +.008 (.003; .002) | +.010 (.004; .001) | +.011 / +.009 / +.010 |
| T3 (10) | .706 | +.005 (.002; .001) | +.019 (.008; .001) | +.022 (.007; .001) | +.023 / +.020 / +.024 |
| T4 (10) | .648 | +.051 (.016; .009) | +.051 (.020; .008) | +.062 (.018; .009) | +.051 / +.080 / +.055 |
| all w/o T4_board_0044 (39) | .734 | +.012 (.004; .001) | +.026 (.008; .003) | +.030 (.008; .003) | +.033 / +.024 / +.035 |
| T4 w/o T4_board_0044 (9) | .672 | +.039 (.012; .004) | +.039 (.018; .005) | +.050 (.016; .003) | +.056 / +.045 / +.051 |

The seed-0 bound (+.032) holds at three seeds: +.034, with se .001 over seeds and .009 over problems.

Two problems move a seed's gain:

- **T4_board_0044.** In seed 0 it is never feasible, so no bound moves it. In seed 1 it is feasible at call 27, and (ii) moves it. Its own gain is +.40, which is +.040 of seed 1's T4 +.080 (10 × .080 − 9 × .045).
- **T1.** In every seed, two T1 episodes are moved by (ii). These carry T1's gain.

| seed | episodes moved by (ii) | never feasible | episodes with a no-design call |
|---|---|---|---|
| 0 | 15 | 1 | 22 |
| 1 | 16 | 0 | 21 |
| 2 | 14 | 1 | 25 |

## 4. cs3 feasibility timing, refusals, never feasible (per seed; pooled = 30 episodes per family)

| cell | first feasible call, feasible eps: s0 / s1 / s2 / pooled (se) | never feasible s0 / s1 / s2 | refused / ep s0 / s1 / s2 / pooled | charged no-design / ep pooled |
|---|---|---|---|---|
| all | 3.10 / 3.12 / 3.21 / 3.14 (.50) | 1 / 0 / 1 | 2.85 / 2.60 / 2.90 / 2.78 | 3.26 |
| T1 | 4.40 / 3.20 / 5.20 / 4.27 (1.45) | 0 / 0 / 0 | .70 / .70 / .50 / .63 | .67 |
| T2 | 1.70 / 1.40 / 1.10 / 1.40 (.31) | 0 / 0 / 0 | .50 / .20 / 1.50 / .73 | .73 |
| T3 | 2.50 / 2.80 / 2.78 / 2.69 (.58) | 0 / 0 / 1 (T3_tower_0243) | .70 / .60 / 1.40 / .90 | 2.50 |
| T4 | 3.89 / 5.10 / 3.70 / 4.24 (1.15) | 1 (T4_board_0044) / 0 / 0 | 9.50 / 8.90 / 8.20 / 8.87 | 9.13 |

- Half of the episodes in every seed and family are feasible at call 0: 5 per family.
- In seed 2, T3 has 4.10 malformed + unfinished calls per episode, against .60 and .10 in seeds 0 and 1.
- For comparison, g40 seed 0:

  | | all | T4 |
  |---|---|---|
  | first feasible call | 2.83 | 2.80 |
  | refused / ep | 1.30 | 4.30 |
  | never feasible | 0 | 0 |

- rk32 seed 0:

  | | all | T4 |
  |---|---|---|
  | first feasible call | 3.40 | 3.50 |
  | refused / ep | 2.75 | 8.50 |
  | never feasible | 0 | 0 |

## 5. Readout-D split of g40 and rk32 against the three cs3 seeds

(a) covers the calls before both episodes are feasible. (b) covers the calls from then on, plus the .3 final term. Values are the mean over the three (arm s0, cs3 sk) pairs, with (se_problems; se_pairs).

| arm | cell | dS_B | (a) | (b) | (a) vs cs3 s0 / s1 / s2 |
|---|---|---|---|---|---|
| g40 | all | −.008 (.019) | +.014 (.010; .007) | −.023 (.015; .004) | +.020 / +.001 / +.023 |
| g40 | T4 | +.044 (.024) | +.035 (.019; .019) | +.009 (.026; .029) | +.072 / +.023 / +.011 |
| g40 | all w/o T4_board_0044 | −.010 (.020) | +.010 (.009; .008) | −.020 (.015; .003) | +.007 / −.003 / +.025 |
| rk32 | all | +.016 (.019) | +.010 (.013; .007) | +.006 (.011; .003) | +.017 / −.004 / +.017 |
| rk32 | T4 | +.045 (.052) | +.040 (.042; .026) | +.004 (.026; .023) | +.091 / +.026 / +.004 |
| rk32 | all w/o T4_board_0044 | +.006 (.016) | −.000 (.009; .009) | +.006 (.012; .003) | −.004 / −.013 / +.017 |

The family rows, and the per-pair dS_B, (a) and (b) with their se's, are in `seed3_order2.md` sections 2 and 6.

## Order 1: cap1 (and cap2) at seeds 0, 1, 2

- **Seed 0 is untouched.** The armed path is the waiter `wait_eval_cap1.sh` STEPS=20, then `eval_rl9b_cap1.sh`, which writes `meas_rl9b_cap20`. It runs as it is.
- **Seeds 1–2 run back to back after seed 0, on the same merged model.** They do not share a server with seed 0. The new file `eval_cap1_s12.sh` (drc `rl9beval/eval_cap1_s12.sh`, md5 acdf60fb) has run since 02:01 drc clock, pid 2845304. In order, it:
  1. waits until `meas_rl9b_cap20/EVAL_DONE` exists and `eval_rl9b_cap1.sh` has exited, including its Drive backup;
  2. seeds `meas_rl9b_cap20_s3` with md5-checked copies of the 40 seed-0 episodes;
  3. takes `gpu4.lock`;
  4. serves `merged_cap20` as rl9b on 127.0.0.1, with eval_rl9b_cap1.sh's vLLM flags;
  5. runs `code/measure_rl9b_cap.sh` (md5 checked) with SEED_PHASES=3, so the seed-0 episodes are skipped and seeds 1–2 are generated with CONC 10 and the same settings;
  6. backs up to Drive;
  7. runs `run_seed3.sh` ARM=cap1 into `meas_rl9b_cap20_s3/seed3_vs_cs3.{md,json}`.
- **The cap1 report tables come from that last step:**
  - S_B per seed;
  - the seed-by-seed paired difference to cs3 with its mean, se over seeds and over problems;
  - refused, forced close and think tokens per decision per family;
  - the readout-D split, seed by seed.
- **The merged model stays in place.** No armed script removes `merged_cap20`: `eval_rl9b_cap1.sh` removes nothing, and the cap1 waiter frees merged dirs only before its own single evaluation.
- **cap2 will be built with SEED_PHASES=3 from the start.** Its eval is not built yet. It will use new files and the same three-seed table. Its waiter will not remove `merged_cap20` before `meas_rl9b_cap20_s3/EVAL_DONE` exists.
- **Expected timing (drc clock):**
  - seed 0 runs about 1 h 50 min from its start (cs3 seed 0: 1 h 52 min);
  - seeds 1–2 run about 3 h 15 min after that (cs3 seeds 1–2: 3 h 15 min, 22:14–01:30);
  - with the cap1 checkpoint landing at 04:30–05:00, all three seeds end at about 10:00–11:00.
