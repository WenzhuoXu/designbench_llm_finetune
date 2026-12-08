# Readout E: hzn1 / hzn2 in the reward unit r by start f; held-out vs train f progress; witness strength (coordinator 12-08 16:55)

CPU only, existing files.

- Script: `readout_e.py`.
- Runner: `out/e/run_e.sh` (Orchard `dopt_b1_9b/hzn_split`).
- Full tables: `out/e/e_hzn1.md`, `e_hzn2.md`, `e_heldout.md`, `e_train.md`, `e_witness.md` (json beside each).
- The rules are in the script docstring.

Definitions:

- **Units** (hzn_readout.py):
  - r is the r3h call reward, C_O max(0, gain) / s_P while feasible.
  - rS = w_c r_c.
- **Cells** are improve starts with all 4 × 3 continuations, split by the start's uncapped f (T4 log), as in readout C:
  - (b) f_start >= 1;
  - (c) f_start < 1.
- se is over starts.
- **Sign counts** are the starts' D_k (or L_k) > 0 / = 0 / < 0.
- **"top share"** is the share of Σ|D_k| held by the start with the largest |D_k|.
- **At k = 1**, icc and slope are not defined, because call t0+1 is shared by a sibling's 3 continuations.

## 1. hzn1, unit r

Cell sizes: (b) n = 31 (T1 8, T2 3, T3 12, T4 8); (c) n = 33 (T1 5, T2 14, T3 5, T4 9). These are the readout C cells.

**(b) f_start >= 1, n 31**

| k | D_k (se) | signs +/0/− | median | top share | icc (se) | icc calls 2..k (se) | zero | slope (se) | mean v_k |
|---|---|---|---|---|---|---|---|---|---|
| 1 | +.0029 (.0010) | 17/14/0 | +.0001 | .25 | – | – | .61 | – | .0083 |
| 2 | +.0011 (.0012) | 17/8/6 | +.0001 | .24 | .30 (.12) | .13 (.12) | .45 | −.12 (.07) | .0117 |
| 3 | +.0023 (.0013) | 21/4/6 | +.0007 | .15 | .06 (.20) | −.11 (.15) | .30 | −.11 (.13) | .0159 |
| 4 | +.0046 (.0018) | 20/0/11 | +.0010 | .26 | .18 (.06) | .12 (.07) | .20 | −.29 (.10) | .0195 |
| 6 | +.0027 (.0014) | 20/0/11 | +.0007 | .17 | .07 (.08) | .07 (.08) | .11 | −.50 (.06) | .0249 |
| 8 | +.0018 (.0012) | 22/0/9 | +.0019 | .11 | −.01 (.07) | −.01 (.08) | .06 | −.49 (.08) | .0287 |
| 10 | +.0009 (.0015) | 20/0/11 | +.0006 | .12 | −.05 (.08) | −.01 (.08) | .04 | −.66 (.09) | .0325 |

**(c) f_start < 1, n 33**

| k | D_k (se) | signs +/0/− | median | top share | icc (se) | icc calls 2..k (se) | zero | slope (se) | mean v_k |
|---|---|---|---|---|---|---|---|---|---|
| 1 | +.0622 (.0210) | 21/12/0 | +.0116 | .30 | – | – | .66 | – | .0389 |
| 2 | +.0366 (.0145) | 20/8/5 | +.0059 | .24 | .44 (.11) | .44 (.11) | .48 | −.51 (.14) | .0826 |
| 3 | +.0130 (.0133) | 16/3/14 | +.0000 | .21 | .24 (.15) | .44 (.21) | .31 | −.80 (.16) | .1308 |
| 4 | +.0294 (.0136) | 21/2/10 | +.0051 | .19 | .09 (.17) | .37 (.19) | .19 | −.90 (.13) | .1718 |
| 6 | +.0125 (.0154) | 15/0/18 | −.0109 | .13 | .04 (.11) | .26 (.10) | .10 | −.93 (.16) | .2282 |
| 8 | +.0150 (.0135) | 15/0/18 | −.0023 | .14 | −.02 (.08) | .24 (.08) | .06 | −.98 (.13) | .2681 |
| 10 | +.0060 (.0148) | 14/0/19 | −.0050 | .14 | −.08 (.06) | .21 (.10) | .04 | −.99 (.12) | .2970 |

**Unit rS** (same pattern; the full table is in `e_hzn1.md`):

| cell | D_1 (se) | D_4 (se) | D_8 (se), signs | D_10 (se), signs | slope at 10 |
|---|---|---|---|---|---|
| (b) | +.0017 (.0006) | +.0032 (.0014) | +.0016 (.0007), 24/0/7 | +.0010 (.0008), 23/0/8 | −.60 (.05) |
| (c) | +.0475 (.0132) | +.0298 (.0122) | +.0171 (.0116), 15/0/18 | +.0086 (.0120), 14/0/19 | −.80 (.16) |

**(b) by family:** only T3 has n ≥ 10 (n 12). In unit r:

| k | D_k (se) | signs | icc |
|---|---|---|---|
| 1 | +.0018 (.0010) | 5/7/0 | – |
| 2 | +.0009 (.0009) | – | .48 (.23) |
| 4 | +.0009 (.0014) | 6/0/6 | .05 (.18) |
| 8 | +.0023 (.0018) | 9/0/3 | −.09 (.17) |
| 10 | +.0026 (.0022) | 8/0/4 | .04 (.14) |

The top share is .50 at k = 1 (T3_tower_0306). The mean v_10 is .019. T1, T2 and T4 in (b) have fewer than 10 starts, so they are pooled only.

**Read from the tables:**

- In unit r, everything in (b) is about a tenth of (c):
  - mean v_10: .033 vs .297;
  - D_1: .0029 vs .062.
- D_8 / D_1:
  - (b): .62 in r and .94 in rS;
  - (c): .24 in r and .36 in rS.
- At k = 8 and 10:
  - (b) keeps a positive sign majority: 22/9 and 20/11 in r; 24/7 and 23/8 in rS;
  - (c) does not: 15/18 and 14/19, with negative medians from k = 6.
- In (b), icc is about 0 from k = 6, and so is the icc of calls 2..k. In (c), the icc of calls 2..k stays .21–.26 to k = 10.

## 2. hzn2, unit r

There are 66 improve groups:

- (b): n 38 (T1 12, T2 1, T3 12, T4 13);
- (c): n 28 (T1 5, T2 16, T3 5, T4 2).

| cell | k | L_k (se) | signs +/0/− | median | L_best,k (se) | signs | median |
|---|---|---|---|---|---|---|---|
| (b) | 1 | +.0039 (.0017) | 16/18/4 | .0000 | +.0002 (.0011) | 8/24/6 | .0000 |
| (b) | 2 | +.0059 (.0029) | 20/6/12 | +.0001 | +.0017 (.0030) | 12/12/14 | .0000 |
| (b) | 4 | +.0013 (.0021) | 22/0/16 | +.0006 | −.0008 (.0033) | 22/1/15 | +.0007 |
| (b) | 8 | +.0001 (.0019) | 22/0/16 | +.0006 | +.0011 (.0029) | 26/1/11 | +.0007 |
| (b) | 10 | −.0011 (.0018) | 16/0/22 | −.0001 | −.0017 (.0023) | 22/0/16 | +.0002 |
| (c) | 1 | +.0550 (.0487) | 11/8/9 | .0000 | +.0068 (.0182) | 6/10/12 | .0000 |
| (c) | 2 | +.0728 (.0714) | 12/1/15 | −.0002 | −.0277 (.0175) | 9/3/16 | −.0036 |
| (c) | 4 | +.0195 (.0327) | 12/0/16 | −.0106 | +.0859 (.1155) | 9/0/19 | −.0083 |
| (c) | 8 | +.0069 (.0113) | 14/0/14 | +.0031 | +.0537 (.0499) | 18/0/10 | +.0071 |
| (c) | 10 | +.0262 (.0218) | 15/0/13 | +.0036 | +.0690 (.0619) | 17/0/11 | +.0065 |

The k = 3 and k = 6 rows are in `e_hzn2.md`. In (c), the means come from a few large starts: the medians are close to 0 and the signs are close to even.

## 3. f progress: held-out cs3 vs train cs3

- **Held-out:** cs3 seed 0 on the 40 held-out problems.
- **Train:** cs3 seed 0 on the 200 v4 train problems, the readout A episodes.
- **Scale:** T4 is on the log scale in both.
- **Rate definition:** the rate is pooled Σdf / calls, over calls made whose incumbent before the call is feasible. se is clustered by problem.
- **Excluded data:** one train T4 incumbent has added cost ≤ 0. f_uncapped falls back to the linear formula there, as in readout C.

### 3a. Held-out f on the record witness (best known design)

Values are median [q1, q3] over episodes that are feasible at that call.

| family | f at 5 | f at 10 | f at 20 | f at 40 |
|---|---|---|---|---|
| T1 | +.19 [−.12, +.76] (8) | +.31 [+.13, +.77] (8) | +.51 [+.23, +.80] (9) | +.83 [+.61, +.94] (10) |
| T2 | +.07 [−.18, +.21] | +.34 [+.12, +.79] | +.61 [+.39, +1.47] | +.94 [+.68, +1.78] |
| T3 | +.09 [+.05, +.15] (8) | +.27 [+.14, +.38] | +.58 [+.44, +.65] | +.73 [+.50, +.85] |
| T4 | −.01 [−.02, .00] (5) | +.01 [.00, +.06] (8) | +.23 [+.14, +.54] (9) | +.32 [+.23, +.62] (9) |

Rate of f gain per call, all feasible calls:

| family | calls 1–10 | calls 11–20 | calls 21–40 |
|---|---|---|---|
| all | +.074 (.015) | +.030 (.005) | +.0084 (.0012) |
| T1 | +.112 | +.015 | +.009 |
| T2 | +.121 | +.048 | +.013 |
| T3 | +.034 | +.028 | +.007 |
| T4 | +.007 | +.025 | +.005 |

Held-out calls spent at f ≥ 1, by band (1–10 / 11–20 / 21–40):

| family | calls at f ≥ 1 | of total calls |
|---|---|---|
| all | 7 / 33 / 81 | 288 / 373 / 778 |
| T2 | almost all of those calls | – |
| T1 | 1 | – |
| T3, T4 | 0 | – |

So the held-out f < 1 rates are almost the same as the all-calls rates.

### Train cs3 rates

| family | f < 1: 1–10 / 11–20 / 21–40 | f ≥ 1: 1–10 / 11–20 / 21–40 |
|---|---|---|
| all | .172 (.027) / .102 (.033) / .056 (.020) | .240 (.099) / .076 (.026) / .037 (.010) |
| T1 | .613 / .476 / .237 | .410 / .160 / .069 |
| T2 | .056 / .032 / .021 | – (0 calls) / .053 / .029 |
| T3 | .149 / .106 / .022 | .071 / .036 / .019 |
| T4 | .081 / .081 / .019 | .156 / .049 / .032 |

Train f at 40, median: all 1.55; T1 1.77, T2 .86, T3 1.60, T4 2.27.

### 3b. Held-out f on the stored train-style witness

The train-style better witness is stored for every held-out problem. It is `witnesses_private.better.v4_better_objective` in the v4.1 files, and the full witness is in v4 `heldout.jsonl`. It is built the same way as the train better witness: ordinary + the 360-call search. On that witness, held-out cs3 looks like train cs3:

| family | f at 10, held-out | f at 10, train | f at 40, held-out | f at 40, train |
|---|---|---|---|---|
| all | .50 | .71 | 1.72 | 1.55 |
| T1 | 1.76 | 1.42 | 2.79 | 1.77 |
| T2 | .34 | .15 | .94 | .86 |
| T3 | .75 | .88 | 1.62 | 1.60 |
| T4 | .04 | 1.21 | 1.72 | 2.27 |

- T2 is the same on both witnesses: T2's held-out file already has v4 witnesses.
- T4's slow start comes from its late feasibility: only 5 of 10 T4 episodes are feasible at call 5, and 8 at call 10.

Held-out rates on the train-style witness:

| calls | f < 1 | f ≥ 1 |
|---|---|---|
| 1–10 | .293 (.156) | .159 (.054) |
| 11–20 | .080 (.017) | .210 (.096) |
| 21–40 | .019 (.004) | .039 (.011) |

558 of the 778 calls in calls 21–40 are spent at f ≥ 1.

## 4. Train vs held-out better witnesses

All values are per family, median [q1, q3]. The relative gap is |o − b| / |o|; the log gap is |ln(b / o)|.

| family | train gap | held-out, train-style witness | held-out record witness | record witness on the train-style scale |
|---|---|---|---|---|
| T1 | rel .29 [.19, .44] | rel .22 [.06, .31] | rel .87 [.58, .93] | f = 3.6 [2.6, 20.1] (min 1.2, max 45.7) |
| T2 | rel .32 [.26, .47] | rel .25 [.21, .39] | same file (v4) | – |
| T3 | rel .124 [.085, .154] | rel .118 [.078, .153] | rel .33 [.29, .35] | f = 2.7 [2.0, 3.6] (min 1.8, max 10.8) |
| T4 | log 1.86 [.92, 2.64] | log 1.16 [.50, 2.34] | log 4.99 [4.09, 6.76] | f = 4.3 [3.3, 9.5] (log scale; min 2.0, max 11.4) |

- The held-out problems' own train-style gaps are equal to or smaller than the train gaps in every family.
- The record better witness lies 2.7 (T3), 3.6 (T1) and 4.3 (T4) train-style gaps past the problem's train-style better witness.
- So on held-out T1, T3 and T4, record f = 1 corresponds to train-style f of about 2.7–4.3.
- No train problem has a best-known design stored. The v4 train files carry only the ordinary witness and the 360-call search better witness.
