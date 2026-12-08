# Readout C: the hzn and whole-episode quantities on the uncapped witness fraction f (coordinator 12-08 16:50; Orchard CPU, 16:43)

## Sources

- `readout_c.py` (md5 292f85ec on Orchard) and `c_perstart.py`, run through `srun --overlap` on chain job 182843.
- Outputs are in `out/c/`.
- Inputs:
  - the hzn1 and hzn2 run directories;
  - readout A's episode files: teacher v4 seed 0, and cs3 from pool_v1_9b (sha1 7594cc72a09a);
  - the 40 held-out cs3 seed-0 episodes of meas_r3, copied from gdrive:dopt_backup/drc/home/dopt_9b/meas_r3/runs (drc
    `/home/wxu/dopt_9b/meas_r3`, verify 40/40 ok);
  - the held-out problem files whose sha256 match meas_r3's LOG: v4.1 T1/T3, v4 T2 and v4.1 T4 heldout_rev2.

## How f is defined, per family

- f is the position of the incumbent objective x between the two witnesses: f = 0 at the ordinary witness o and f = 1 at
  the better witness b.
  - For a min objective: f = (o − x)/(o − b). For a max objective: f = (x − o)/(b − o).
  - With q_scale log the same formula uses ln o, ln b and ln x.
  - While feasible, q = .5 + .5 clip(f, 0, 1). f is undefined while no feasible design is held.
- f is recovered uncapped for every family from the stored files. The logs store each call's solver objective and the
  problem files store the witnesses. No family is missing.

| family | objective | ordinary witness o | better witness b, train (v4) | better witness b, held-out | witness gap |o − b|/|o| (train) |
|---|---|---|---|---|---|
| T1 | power µW, min | best of 40 sampled sizings around the AnalogGym default | o + coordinate search (×0.8/×1.25 per parameter, 360 ngspice calls) | v4.1: best feasible design known (search with 4,320 calls) | median .30, range .001–.99 |
| T2 | L/D, max | best feasible NACA 4-digit section in the catalogue | o + pattern search on 12 CST coefficients (480 XFOIL calls) | same construction as train (v4) | median .33, range .14–3.2 |
| T3 | mass kg, min | frame3d2 reference (lighter feasible of Al FSD / ...) | o + member-wise min-radius × material bisection, removals | v4.1: best feasible design known (search up to 818,913 calls) | median .13, range .025–.22 |
| T4 | added cost USD, min | start layout and pads, one uniform sheet | pads and parts moved by pattern search on the worst thermal margin | v4.1 rev 2: best known (7,467-call search), q_scale log | median .87, range .37–.997 |

- **Comparability.** f is counted in each problem's own witness gap, so one physical improvement gives a larger f where
  the gap is small. T1 has gaps down to 0.1% of the objective, and its f reaches 79. Medians are therefore the robust
  summary, and means and se are dominated by a few problems or starts.
- **On train**, f > 1 means beating a short local search from the ordinary witness. **On held-out**, it means beating
  the best design known (T1, T3, T4); T2 held-out uses the train construction.
- **T4 scale.** Linear f is bounded above by o/(o − b), about 1.15 at the median gap, because cost ≥ 0. Log f is
  unbounded.
  - The hzn units use log T4, the rule of the hzn readouts.
  - The train episodes use linear T4, the scale of FACTS line 145; log T4 is reported alongside.
  - The held-out episodes use the problem file's log scale.

## 1. hzn1, improve starts, fS = w_c df_c at k = 2 / 4 / 8 / 10

| cell | n | D_k (se) | icc (se) | zero | slope (se) | rate (se) |
|---|---|---|---|---|---|---|
| (a) all | 64 | +.058 (.021) / −.085 (.125) / +.004 (.024) / −.001 (.021) | .43 (.12) / .02 (.14) / −.16 (.15) / −.09 (.09) | .47/.20/.06/.04 | −.01 (.21) / −.20 (.25) / −.41 (.19) / −.56 (.15) | .074 (.024) / .135 (.079) / .097 (.054) / .085 (.046) |
| (b) f_start ≥ 1 | 31 | +.050 (.038) / +.030 (.021) / +.022 (.008) / −.000 (.026) | .71 (.16) / .38 (.11) / .22 (.09) / .16 (.17) | .45/.20/.06/.04 | +.26 (.03) / +.13 (.04) / −.14 (.03) / −.36 (.03) | .040 (.026) / .041 (.021) / .032 (.016) / .030 (.015) |
| (c) f_start < 1 | 33 | +.065 (.021) / −.192 (.241) / −.014 (.045) / −.001 (.034) | .36 (.10) / .00 (.10) / −.18 (.12) / −.10 (.06) | .48/.19/.06/.04 | −.46 (.19) / −.74 (.17) / −.85 (.12) / −.89 (.12) | .106 (.040) / .223 (.152) / .158 (.103) / .137 (.087) |
| (b), call 20-30 | 21 | +.063 (.054) / −.006 (.014) / +.012 (.005) / −.014 (.028) | .72 (.17) / .36 (.14) / .20 (.10) / .14 (.07) | .44/.21/.06/.04 | +.28 / +.16 / −.12 / −.34 (se .01) | .042 / .037 / .028 / .026 |
| (b), stall 0-1 | 21 | +.077 (.055) / +.035 (.030) / +.027 (.011) / −.003 (.038) | .71 (.18) / .38 (.11) / .22 (.09) / .17 (.18) | .46/.23/.05/.04 | +.26 / +.13 / −.14 / −.36 (se ≤ .04) | .054 / .054 / .043 / .040 |

- Too small (n < 10), not read:
  - (b) by call bin: 0-9 (3 starts), 10-19 (7);
  - (b) by stall bin: 2-4 (4), ≥ 5 (6).
- Per-start spread of D_k, counting starts above / below zero:

  | cell | k = 2 | k = 4 | k = 8 | k = 10 |
  |---|---|---|---|---|
  | (b) | 17/6 | 20/11 | 24/7 | 23/8 |
  | (c) | 20/5 | 21/11 | 14/19 | 14/19 |

  - Medians: (b) at k = 8 / 10, +.0057 / +.0071; (c) at k = 10, −.0125.
  - The largest single start holds .17-.30 of the sum of |D| in (b) at k = 8-10, .62 at k = 2, and .75 in (c) at k = 4.
- Cell (b) distributions:
  - f_start: median 1.84, p90 5.07, range 1.03-64.4.
  - f after 10 calls: median 2.09, p90 7.31.
  - 357 of 372 continuations (96%) raise f within 10 calls, in all 31 starts.
  - df_10 among those continuations: median .121, p90 .927, max 15.0.

## 2. hzn2, improve starts, fS at k = 1 / 2 / 4 / 8 / 10

| cell | n | L_k (se) | L_best,k (se) |
|---|---|---|---|
| (a) all | 66 | −.018 (.042) / +.003 (.023) / −.075 (.076) / +.028 (.042) / +.030 (.063) | −.127 (.122) / −.132 (.123) / −.253 (.220) / −.058 (.088) / −.019 (.113) |
| (b) f_start ≥ 1 | 38 | −.044 (.072) / +.001 (.037) / −.100 (.129) / −.031 (.034) / −.070 (.068) | −.198 (.212) / −.193 (.213) / −.357 (.381) / −.135 (.139) / −.169 (.167) |
| (c) f_start < 1 | 28 | +.019 (.016) / +.005 (.021) / −.042 (.045) / +.107 (.086) / +.166 (.115) | −.031 (.025) / −.050 (.029) / −.113 (.060) / +.047 (.084) / +.184 (.132) |

- Call-1 classes in (b), hit / no gain / refused: teacher .42 / .50 / .08; own .27 / .62 / .11.
- Per-start L_10:
  - (b): 19 starts above zero and 19 below, median +.0003; the largest start holds .52 of the sum of |L|.
  - (c): 15 above and 13 below, median +.016.
- In (b), 319 of 342 own continuations raise f within 10 calls; df_10 among those: median .156, p90 .907.

## 3. Whole episodes, 200 train problems, teacher vs cs3

f at calls 10 / 20 / 30 / 40, median over episodes feasible at that call:

| family | teacher | cs3 |
|---|---|---|
| all | 1.056 / 1.227 / 1.362 / 1.483 | .770 / 1.061 / 1.152 / 1.298 |
| T1 | 1.581 / 1.767 / 1.944 / 1.977 | 1.366 / 1.667 / 1.754 / 1.773 |
| T2 | .197 / .414 / .677 / .950 | .153 / .453 / .646 / .848 |
| T3 | 1.258 / 1.792 / 1.913 / 1.981 | .875 / 1.346 / 1.514 / 1.567 |
| T4 linear | 1.103 / 1.146 / 1.146 / 1.146 | 1.005 / 1.092 / 1.104 / 1.111 |
| T4 log | 1.976 / 2.760 / 2.919 / 3.238 | 1.160 / 1.687 / 2.200 / 2.257 |

Final f:

| family | share ending f > 1, T / C | mean (p90) of final f among those, T / C | final f, teacher − cs3, both feasible: mean (se), median, W/L, n |
|---|---|---|---|
| all | .74 / .69 | 2.587 (4.123) / 2.608 (3.375) | +.111 (.239), +.059, 143/49, 193 |
| T1 | .72 / .64 | 4.705 (11.566) / 5.783 (8.513) | −.409 (1.056), +.125, 32/11, 43 |
| T2 | .46 / .42 | 1.629 (2.027) / 1.490 (1.853) | +.113 (.077), +.043, 28/22, 50 |
| T3 | .84 / .78 | 2.671 (4.445) / 2.121 (3.043) | +.587 (.152), +.315, 38/12, 50 |
| T4 linear | .96 / .92 | 1.383 (2.058) / 1.322 (1.905) | +.082 (.028), +.008, 45/4, 50 |
| T4 log | .96 / .92 | 3.411 (6.122) / 2.706 (4.271) | +.770 (.122), +.428, 45/4, 50 |
| all, T4 log | .74 / .69 | 3.240 (5.006) / 3.069 (4.175) | +.290 (.242), +.268, 143/49, 193 |

Calls spent at q = 1, teacher vs cs3:

| | teacher | cs3 |
|---|---|---|
| share of calls (all) | .588 | .467 |
| share of calls, T1 / T2 / T3 / T4 | .57 / .20 / .72 / .86 | .49 / .16 / .57 / .65 |
| median first call at q = 1 | 6 | 11 |
| episodes at q = 1 by call 10 / 20 / 40 (of 200) | 105 / 128 / 149 | 65 / 106 / 138 |

## 4. Held-out, cs3 seed 0, 40 problems

- Share of calls at q = 1: all .079 (se .038); T1 .005, T2 .310, T3 0, T4 0.
- Problems at q = 1 by call 10 / 20 / 40: 2 / 4 / 5.
  - T1: one problem, T1_Peng_ACBC_Pin_3_0153, at call 39 (final f 1.002).
  - T2: four problems, at calls 3, 10, 11 and 16.
  - T3 and T4: none.
- Final f, median (mean): all .722 (.752); T1 .763; T2 .909; T3 .722; T4 (log) .320, n 9 (too small; T4_board_0044 was
  never feasible).
- Ending f > 1: 5 of 40 (T1 1, T2 4).
- The per-problem table is in `out/c/c_heldout.md`.
