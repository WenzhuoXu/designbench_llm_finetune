# Call breakdown of existing held-out episodes, seed 0 (coordinator 12-07 12:25, task 2)

CPU only, no new generation: drc job j3101, `call_breakdown.py` via `run_breakdown.sh`. Output is in drc
`/home/wxu/dopt_9b/rl9beval/breakdown/breakdown.{md,json}`.

## What was compared

Arms, 40 v4 held-out problems each, seed 0:
- **27B RL ckpt-24** (`b1rl_qwen38_27b_g24`).
- **Base 27B** (`base_qwen38`, s0 only).
- **9B cs3** (`cs3_qwen35_9b`).

## How the numbers are computed

- **Scoring.** Witnesses and q scale come from the measurement's problem files, at the scale of record (T4 log). Every
  number comes from `dopt.score.trajectory` and `s_at`.
- **Hit definitions.** Hits are per charged call, pooled over episodes:
  - **feas:** the solve returned a feasible design.
  - **impr:** the call replaced the incumbent.
  - **refused:** the harness refused the action.
- **Think-token bins.** Think tokens are per decision. Each decision is binned by the call index it leads to.

## Reading the gap

The RESULT.md gap of −.014 is against base's three-seed mean. Against base s0 alone, the 27B gap in S_B is −.004.

## Starts

20 of the 40 problems start feasible, 5 per family, at q = .5. "Calls to first feasible" is therefore only informative
on the 20 repair starts.

| repair starts (5/family) | T1 | T2 | T3 | T4 | all 20 |
|---|---|---|---|---|---|
| calls to 1st feasible, 27B RL | 1, 6, 8, 12, 20 (9.4) | 2, 2, 3, 3, 5 (3.0) | 3, 3, 3, 3, 11 (4.6) | 2, 2, 3, 3, 5 (3.0) | 5.0 |
| calls to 1st feasible, base 27B | 1, 2, 8, 10, 36 (11.4) | 1, 2, 2, 2, 2 (1.8) | 3, 4, 7, 7, 7 (5.6) | 2, 2, 3, 6, 6 (3.8) | 5.65 |
| calls to 1st feasible, 9B cs3 | 1, 2, 4, 15, 22 (8.8) | 2, 3, 3, 4, 5 (3.4) | 2, 4, 5, 7, 7 (5.0) | 6, 8, 9, 12, never | 6.4 + 1 never |
| q of 1st feasible design, 27B RL / base / cs3 | .737 / .593 / .659 | .507 / .511 / .517 | .630 / .597 / .581 | .737 / .720 / .552 | |

## S at 10 / 20 / 30 / 40 calls

The S columns are arm means. The paired columns are per problem: mean (se), with W/T/L for S@40.

| | S@10 | S@20 | S@30 | S@40 |
|---|---|---|---|---|
| 27B RL | .538 | .662 | .717 | .752 |
| base 27B s0 | .566 | .664 | .713 | .756 |
| 9B cs3 | .495 | .609 | .676 | .714 |
| RL − base, all | −.029 (.022) | −.002 (.020) | +.005 (.024) | −.004 (.023) 18/0/22 |
| RL − base T1 | −.064 (.047) | +.018 (.047) | +.044 (.065) | +.031 (.053) 4/0/6 |
| RL − base T2 | −.064 (.033) | −.058 (.047) | −.052 (.058) | −.051 (.061) 3/0/7 |
| RL − base T3 | +.017 (.052) | +.023 (.023) | +.012 (.027) | −.009 (.024) 5/0/5 |
| RL − base T4 | −.006 (.045) | +.008 (.035) | +.015 (.035) | +.013 (.036) 6/0/4 |
| cs3 − base, all | −.071 (.035) | −.055 (.037) | −.037 (.036) | −.042 (.034) 17/0/23 |
| cs3 − base T1 | −.029 (.043) | −.032 (.080) | +.018 (.074) | +.012 (.059) 4/0/6 |
| cs3 − base T2 | +.040 (.064) | +.063 (.071) | +.077 (.069) | +.071 (.067) 6/0/4 |
| cs3 − base T3 | +.002 (.039) | +.012 (.033) | +.013 (.032) | .000 (.029) 7/0/3 |
| cs3 − base T4 | −.298 (.077) | −.265 (.065) | −.254 (.068) | −.253 (.070) 0/0/10 |

## Hit rate per charged call, calls 1–20 vs 21–40

Each cell gives feas / impr / refused.

| | 27B RL 1–20 | 27B RL 21–40 | base 1–20 | base 21–40 | cs3 1–20 | cs3 21–40 |
|---|---|---|---|---|---|---|
| T1 | .390 / .330 / .000 | .465 / .375 / .010 | .385 / .285 / .020 | .360 / .275 / .010 | .365 / .245 / .025 | .420 / .315 / .010 |
| T2 | .695 / .485 / .010 | .800 / .540 / .000 | .765 / .470 / .000 | .695 / .445 / .000 | .565 / .380 / .000 | .710 / .370 / .025 |
| T3 | .255 / .255 / .000 | .460 / .450 / .000 | .245 / .240 / .005 | .310 / .295 / .005 | .320 / .300 / .020 | .340 / .310 / .015 |
| T4 | .450 / .380 / .090 | .434 / .381 / .106 | .440 / .385 / .105 | .375 / .295 / .050 | .280 / .240 / .310 | .325 / .240 / .165 |
| all | .448 / .362 / .025 | .541 / .437 / .028 | .459 / .345 / .033 | .435 / .328 / .016 | .383 / .291 / .089 | .449 / .309 / .054 |

## Think tokens per decision by call index

Each cell gives mean think tokens (forced-close share).

| | 1–10 | 11–20 | 21–30 | 31–40 |
|---|---|---|---|---|
| 27B RL all | 5,681 (.58) | 5,137 (.45) | 4,931 (.43) | 4,454 (.31) |
| base 27B all | 6,917 (.68) | 7,296 (.77) | 7,309 (.81) | 6,512 (.63) |
| 9B cs3 all | 2,769 (.05) | 2,563 (.02) | 2,536 (.03) | 2,554 (.04) |
| 27B RL T1 / T2 / T3 / T4 | 6,172 / 3,478 / 6,959 / 6,093 | 5,725 / 2,835 / 6,620 / 5,352 | 5,810 / 2,944 / 6,496 / 4,629 | 4,766 / 3,344 / 5,311 / 4,206 |
| base 27B T1 / T2 / T3 / T4 | 6,861 / 5,817 / 7,593 / 7,396 | 7,584 / 6,993 / 7,053 / 7,542 | 7,441 / 7,086 / 6,951 / 7,702 | 6,075 / 6,656 / 6,368 / 7,097 |
| 9B cs3 T1 / T2 / T3 / T4 | 2,249 / 2,117 / 3,444 / 3,271 | 2,547 / 2,246 / 3,014 / 2,448 | 2,429 / 2,485 / 2,886 / 2,350 | 2,316 / 2,667 / 2,961 / 2,286 |

## What the numbers show

**27B RL against base s0.**
- **Early S is lower.** S@10 is −.029.
- **Later calls hit more.** By call 30 RL is level. Its calls 21–40 hit more often than base's:
  - feas .541 vs .435;
  - impr .437 vs .328.
- **Where the late gain shows.** The late rise over base is in T1, T2 and T3. T2 is still behind in S at every horizon
  because of its early deficit.
- **T2 first feasibility is later.** On T2 repair starts RL reaches its first feasible design later: 0/7/3 problems
  earlier/same/later, mean +0.6 calls.
- **First feasible designs are better on T1.** The q of the first feasible design on repair starts is higher in T1
  (.737 vs .593).
- **Thinking shortens over the episode.** RL's thinking falls with call index, 5,681 → 4,454, and the forced-close
  share falls .58 → .31. Base stays near 7,000 with forced close .63–.81.

**9B cs3 against base 27B.**
- **The gap is T4.** The −.042 gap at S@40 is all T4: −.253, 0/0/10. In T4, calls 1–20 are refused at .31 vs .105,
  and one T4 problem never reaches feasibility.
- **T2 is ahead.** T2 is +.071.
- **Thinking is short and flat.** cs3 thinks about 2,500 tokens per decision with almost no forced closes.

## Pending

When j3099 ends, the same breakdown runs with the 9B RL arm added (`RL9B=24 bash run_breakdown.sh`).

## Added 14:30: 9B RL run2 step 24 (j3102, `breakdown_rl9b.md`)

| | S@10 | S@20 | S@30 | S@40 |
|---|---|---|---|---|
| 9B RL g24 | .521 | .620 | .673 | .709 |
| RL9B − cs3, all | +.026 (.025) | +.011 (.027) | −.003 (.026) | −.005 (.026) 22/0/18 |
| RL9B − cs3 T4 | +.123 (.055) | +.108 (.041) | +.118 (.041) | +.123 (.043) 10/0/0 |
| RL9B − cs3 T2 | −.108 (.043) | −.103 (.052) | −.105 (.049) | −.090 (.042) 4/0/6 |
| RL9B − base27 s0, all | −.045 (.027) | −.045 (.024) | −.040 (.022) | −.047 (.022) 12/0/28 |

**Hit rate per charged call.** Each cell gives feas / impr / refused.

| | calls 1–20 | calls 21–40 |
|---|---|---|
| 9B RL, all | .430 / .306 / .049 | .416 / .321 / .046 |
| 9B RL, T1 | .330 / .260 / .010 | .225 / .165 / .010 |
| cs3, T1 | .365 / .245 / .025 | .420 / .315 / .010 |

**Think tokens per decision** by call bin. Each cell gives tokens (forced-close share).

| | 1–10 | 11–20 | 21–30 | 31–40 |
|---|---|---|---|---|
| all | 3,151 (.09) | 2,982 (.05) | 3,053 (.06) | 2,789 (.06) |
| T1 | 2,742 (.07) | 3,218 (.07) | 3,765 (.11) | 3,917 (.13) |

**Never feasible:** T1_ldo_simple_0181 (1 of 40).
