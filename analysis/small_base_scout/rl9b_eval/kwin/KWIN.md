# How much of a state's gain to the end of the episode arrives in the next k calls (coordinator 12-07 17:40)

CPU only, existing full 40-call episodes, no generation.

**Runs.**
- `kwin.py extract` of the 9B train-pool episodes: trace job 780360.
- `kwin.py extract` of the held-out episodes, then `kwin.py report`: drc jobs j3107 and j3108.

**Outputs.** On drc, in `/home/wxu/dopt_9b/rl9beval/kwin/`:
- `kwin.md`: every cell, per family, by phase, both units with and without S weights;
- `kwin.json`;
- `series_ho.jsonl` and `series_train.jsonl`: per-call series, md5 4853d783 and 713ce82f.

## Data

| model | set | episodes | problems |
|---|---|---|---|
| 9B after SFT round 3 | train pool (cs3 merged, s0; the 200 logs of pool_v1_9b) | 200 | 50 per family |
| 9B | held-out cs3, s0 | 40 | 10 per family |
| 9B | held-out run2-g24, s0 | 40 | the same 40 |
| 27B | held-out base, s0-s2 | 120 | 10 per family × 3 seeds |
| 27B | held-out RL g24, s0 | 40 | the same 40 |

No complete episode was skipped. The 27B base `.partial` files are not episodes.

## Definitions

**Per-call value of call c** (c = 1..40):
- **r_c (reward units).** reward.py `call_reward` as it now stands (r3h), from the held state before and after the call:
  - infeasible → infeasible: C_P·(V_before − V_after);
  - entering feasibility: C_P·V_before + C_F;
  - once feasible: C_O·(incumbent objective gain)/s_P.
  - This holds whatever the phase at the start state.
  - Held state, V, s_P (`objective_scale`, family units of pool_v1_9b) and C_P = C_F = 0.5, C_O = 1 are as in reward.py.
- **dq_c (q units).** q[c] − q[c−1] at the scale of record: `dopt.score.trajectory` with the problems files' witnesses, held-out T4 on the log scale of rev 2.
- **S weights.** S-weighted versions multiply call c by 0.3 + 0.7·(B − c + 1)/B.

**Per start call t** (t = 0, 5, …, 30):
- G_k(t) = Σ_{c = t+1..t+k}, with k = 1, 2, 4, 8.
- G_end(t) = Σ_{c = t+1..40}.
- rest = G_end − G_k.

**Columns in the tables:**
- **sp:** Spearman(G_k, G_end).
- **sp_rest:** Spearman(G_k, rest).
- **share:** the mean over episodes with G_end > 0 of G_k / G_end.
- **Pearson R².** The full output also has Pearson R² and corr(G_k, rest).
- **Why Spearman leads.** Reward units have a heavy upper tail, so Pearson is carried by a few episodes. The largest single reward is 5.8 s_P: one T4 call of cs3 on T4_board_0014. The 99th percentile of positive 9B rewards is 0.83.

**Caveat.** These are different episodes, not siblings from one state, so differences between problems inflate the between-episode correlations.
- The within-problem columns use each problem's episodes after removing the problem's mean.
- 27B: the 3 base seeds on 40 held-out problems (120 episodes).
- 9B: cs3 and g24 on the same 40 held-out problems. That is a pair per problem from two policies, and with two episodes the within value is the correlation of the differences.

**Uniform arrival.** If gains arrived uniformly over the remaining calls, share would be k/(40 − t): at t = 0 that is .05 / .10 / .20 for k = 2 / 4 / 8, and at t = 20 it is .10 / .20 / .40.

## All families, between episodes: sp / sp_rest / share

| model | unit | t | k = 2 | k = 4 | k = 8 |
|---|---|---|---|---|---|
| 9B (280) | r | 0 | .27 / −.29 / .20 | .39 / −.42 / .37 | .65 / −.37 / .59 |
| | | 10 | .19 / −.02 / .16 | .43 / .14 / .28 | .73 / .28 / .50 |
| | | 20 | .48 / .32 / .17 | .63 / .40 / .30 | .81 / .48 / .52 |
| | | 30 | .53 / .29 / .26 | .75 / .32 / .48 | .98 / .29 / .85 |
| | q, S-wt | 0 | .17 / −.51 / .15 | .41 / −.57 / .33 | .77 / −.49 / .60 |
| | | 10 | .39 / .12 / .20 | .53 / .19 / .34 | .81 / .32 / .58 |
| | | 20 | .63 / .50 / .20 | .73 / .53 / .33 | .88 / .63 / .57 |
| | | 30 | .69 / .55 / .29 | .86 / .63 / .52 | .98 / .58 / .90 |
| 27B (160) | r | 0 | .49 / −.21 / .24 | .60 / −.44 / .43 | .78 / −.44 / .66 |
| | | 10 | .35 / .20 / .17 | .57 / .39 / .32 | .77 / .53 / .49 |
| | | 20 | .49 / .35 / .17 | .70 / .49 / .31 | .85 / .47 / .51 |
| | | 30 | .59 / .38 / .24 | .73 / .42 / .43 | .94 / .38 / .81 |
| | q, S-wt | 0 | .32 / −.41 / .16 | .57 / −.56 / .33 | .81 / −.55 / .57 |
| | | 10 | .21 / −.10 / .18 | .38 / .01 / .34 | .64 / .10 / .52 |
| | | 20 | .46 / .26 / .17 | .66 / .34 / .33 | .82 / .34 / .55 |
| | | 30 | .63 / .41 / .26 | .73 / .40 / .46 | .96 / .38 / .82 |

**Pearson R² of G_end on G_k at t = 0 (k = 2 / 4 / 8):**

| model | r | q, S-wt |
|---|---|---|
| 9B | .07 / .09 / .26 | .09 / .25 / .57 |
| 27B | .43 / .66 / .80 | .21 / .50 / .75 |

## All families, within problem: sp / sp_rest

| model | unit | t | k = 2 | k = 4 | k = 8 |
|---|---|---|---|---|---|
| 9B (40 problems × cs3, g24) | r | 0 | .16 / −.56 | .29 / −.60 | .36 / −.55 |
| | | 20 | .58 / .19 | .56 / .11 | .72 / .08 |
| | q, S-wt | 0 | .24 / −.62 | .39 / −.54 | .65 / −.57 |
| | | 20 | .54 / .21 | .67 / .19 | .85 / .34 |
| 27B (40 problems × 3 base seeds) | r | 0 | −.03 / −.69 | .30 / −.71 | .40 / −.52 |
| | | 20 | .23 / .04 | .44 / .12 | .75 / .11 |
| | q, S-wt | 0 | .14 / −.53 | .38 / −.70 | .39 / −.60 |
| | | 20 | .39 / .02 | .52 / .03 | .80 / −.06 |

## By phase at t, all families, between: sp / sp_rest / share (k = 2 || k = 8)

| model | unit | phase | t | n | k = 2 | k = 8 |
|---|---|---|---|---|---|---|
| 9B | q, S-wt | improve | 0 | 101 | .38 / −.34 / .11 | .87 / −.64 / .50 |
| | | repair | 0 | 179 | .21 / −.61 / .18 | .82 / −.67 / .65 |
| | | improve | 10 | 243 | .45 / .19 / .20 | .84 / .41 / .56 |
| | | improve | 20 | 265 | .66 / .53 / .20 | .93 / .66 / .58 |
| 27B | q, S-wt | improve | 0 | 80 | .15 / −.21 / .06 | .65 / −.39 / .39 |
| | | repair | 0 | 80 | .27 / −.79 / .27 | .84 / −.64 / .75 |
| | | improve | 10 | 151 | .25 / −.04 / .17 | .72 / .16 / .52 |
| | | improve | 20 | 157 | .48 / .30 / .17 | .84 / .37 / .55 |

**Repair states are few after the start:**
- 9B: 37 at t = 10 and 15 at t = 20.
- 27B: 9 at t = 10 and 3 at t = 20.

## Lag correlations of single-call values, all families (Pearson raw / episode-demeaned / Spearman)

| model | unit | lag 1 | lag 2 | lag 4 | lag 8 |
|---|---|---|---|---|---|
| 9B | r | .11 / .09 / .13 | .07 / .05 / .12 | .03 / .00 / .09 | .03 / −.01 / .05 |
| 9B | q | .01 / .00 / .22 | .00 / −.01 / .21 | .01 / .00 / .18 | −.01 / −.01 / .14 |
| 27B | r | .12 / .10 / .14 | .14 / .12 / .16 | .06 / .05 / .11 | .02 / .00 / .09 |
| 27B | q | .01 / .00 / .12 | .03 / .02 / .15 | .01 / .01 / .10 | .02 / .01 / .08 |

- The single-call values are mostly zero (no gain).
- Spearman here mostly measures whether gain calls cluster in time; Pearson measures whether their sizes do.
- Episode-demeaned values carry a bias of about −1/39.

Per family (kwin.md):
- **sp_rest at t = 0, q units (S-weighted).** Negative in every family for both models at k = 2 and k = 8. The one exception is 9B T2 at k = 8 (+.07).
- **sp_rest at t = 0, reward units.** Mixed: 27B T3 at k = 2 is +.38, 9B T3 is about 0, and 9B T2 at k = 8 is +.23.
- **k = 8 share at t = 0.** .45–.68 in q units (S-weighted) and .51–.79 in reward units.
- **k = 2 sp at t = 10, q units (S-weighted).** From .06 (9B T2, 27B T1) to .55 (9B T4).

## Reading

1. **From the episode start (t = 0) the next two calls carry little of the eventual gain.**
   - Spearman of G_2 with G_end is .17–.49 and its mean share is .15–.24. Eight calls carry most of it: Spearman .65–.81, share .57–.66.
   - The gain in the first k calls is negatively related to what follows: Spearman −.2 to −.6 between episodes and −.5 to −.7 within problem, strongest in repair starts. An episode that gains early gains correspondingly less later.
2. **From call 10 on, that relation is zero to positive.**
   - Spearman of G_k with rest is −.1 to +.6, smaller within problem.
   - At t = 10–20, k = 2 holds .16–.20 of the remaining gain (uniform arrival would give .07–.10) and k = 8 holds .49–.58 (uniform .27–.40).
   - Call-to-call lag correlations are weakly positive: Spearman .12–.22 at lag 1, falling to .05–.14 at lag 8, never negative. Pearson is about 0 in q units.
   - The borrowing at t = 0 therefore appears in the sums, where the room left to gain shrinks, not as call-to-call alternation.
