# hzn1 / hzn2 split by start state (coordinator 12-08 14:45; Orchard CPU, 16:30)

Question (owner): does a first-action lead last longer when the start state is late or stalled than when progress is
still fast? No generation was run. `hzn_split.py` (md5 7a465e77 on Orchard) read the finished hzn1 and hzn2 run
directories through `srun --overlap` on chain job 182843. Full tables: `out/hzn{1,2}_split.{md,json}`.

## Definitions

- Improve starts only, unit qS, se clustered by start; hzn1 64 starts, hzn2 66 groups.
- Start features come from the start prefix:
  - call index t0;
  - incumbent q[t0];
  - stall: t0 minus the last call at which the incumbent objective changed.
- Quality terciles are within family, ranked by the uncapped witness fraction f, where q = .5 + .5 clip(f, 0, 1).
  Ranking on f keeps the terciles equal in size, because q itself ties at 1 for about half the starts.
- Headroom bins are the three q regions:
  - q = 1: at or past the better witness;
  - between the witnesses;
  - q = .5: at or below the ordinary witness.
- hzn1 columns:
  - D_k, icc, zero share and slope as in hzn_readout.py.
  - rate: mean qS gain per continuation call over calls 2..k.
  - keep_8: d_8 / d_1, where d_k = v_k(siblings with r_1 > 0) − v_k(the others). It is computed over starts with both
    kinds of sibling, with a bootstrap se.
- hzn2 column: L_k = teacher − mean own.

## Findings

1. **Half the improve starts cannot move in qS.**
   - hzn1: 31 of 64 starts have q = 1 at the start. hzn2: 38 of 66.
   - q is capped at the better witness. In these starts every v_k, D_k and L_k is exactly 0.
   - Late and stalled starts are mostly of this kind. hzn1 starts at call 20–30 have mean q .902. All 6 hzn2 starts
     stalled ≥ 5 calls have q = 1.
2. **hzn1: no start bin shows a first-action lead that lasts longer.**
   - D_8 is within 1.6 se of 0 in every cell.
   - icc at k ≥ 4 is within 2 se of 0 in every cell except one: between the witnesses at k = 4, .25 (.11).
   - keep_8 by call bin: .28 (.53), .33 (.71), .38 (.10). By stall: .45 (1.18), .12 (.15), .72 (.25, 4 starts).
   - Catch-up slope at k = 10 by call bin: −.82, −.98, −.78. By stall: −.64, −.95, −.74.
3. **Progress slows sharply with the start call.**
   - Continuation rate at k = 10 by call bin: .0216 (.0035), then .0032 (.0010), then .0008 (.0004) per call.
   - Over all 100 hzn1 starts, v_10 by call bin: .407, .231, .023.
4. **hzn2: no start bin shows a teacher lead that lasts.**
   - L_10 by call bin: −.005 (.008), +.004 (.004), +.003 (.003).
   - L_10 by stall: −.002 (.004), +.011 (.008), and 0 for stall ≥ 5 (all q = 1).
   - L_10 between the witnesses: +.001 (.006). At q = .5: +.007 (.022).
   - Calls 0–9 show a teacher deficit at k = 4: −.027 (.014).

## hzn1 (cs3 siblings)

D_k with se, k = 2 / 4 / 8 / 10:

| cell | n | mean t0, q, stall | D_2 | D_4 | D_8 | D_10 |
|---|---|---|---|---|---|---|
| call 0-9 | 19 | 2.3, .584, 0.3 | +.0221 (.0096) | +.0102 (.0181) | +.0165 (.0157) | +.0125 (.0175) |
| call 10-19 | 15 | 14.1, .805, 2.3 | +.0033 (.0027) | +.0043 (.0024) | -.0008 (.0022) | -.0049 (.0043) |
| call 20-30 | 30 | 29.4, .902, 2.8 | +.0007 (.0005) | +.0006 (.0004) | +.0027 (.0025) | +.0025 (.0026) |
| q low | 23 | 7.1, .537, 1.2 | +.0188 (.0081) | +.0092 (.0149) | +.0120 (.0131) | +.0058 (.0147) |
| q mid | 22 | 20.2, .870, 3.0 | +.0007 (.0009) | +.0022 (.0013) | +.0049 (.0034) | +.0050 (.0036) |
| q high | 19 | 27.9, .987, 1.5 | +.0021 (.0019) | +.0009 (.0009) | -.0000 (.0002) | -.0002 (.0004) |
| stall 0-1 | 43 | 16.4, .770, 0.3 | +.0090 (.0045) | +.0045 (.0079) | +.0062 (.0069) | +.0046 (.0077) |
| stall 2-4 | 11 | 16.1, .788, 2.4 | +.0073 (.0048) | +.0052 (.0030) | +.0105 (.0071) | +.0054 (.0080) |
| stall >=5 | 10 | 25.4, .844, 8.4 | +.0022 (.0017) | +.0028 (.0019) | -.0002 (.0032) | -.0020 (.0059) |
| q = 1 | 31 | 24.7, 1, 2.2 | 0 | 0 | 0 | 0 |
| between witnesses | 13 | 18.9, .710, 2.3 | +.0183 (.0128) | +.0123 (.0067) | -.0016 (.0118) | +.0007 (.0090) |
| q = .5 | 20 | 6.3, .500, 1.2 | +.0126 (.0051) | +.0059 (.0167) | +.0202 (.0132) | +.0115 (.0164) |

icc (se), share v_k = 0, slope (se) and rate (se), each at k = 2 / 4 / 8 / 10, and keep_8:

| cell | icc | zero | slope | rate | keep_8 (se), starts |
|---|---|---|---|---|---|
| call 0-9 | .41 (.14) / .03 (.12) / .03 (.08) / -.01 (.10) | .79 / .50 / .27 / .22 | -.22 (.10) / -.72 (.19) / -.68 (.16) / -.82 (.09) | .0168 (.0070) / .0252 (.0055) / .0233 (.0041) / .0216 (.0035) | .28 (.53), 11 |
| call 10-19 | .36 (.21) / .13 (.09) / -.04 (.07) / -.11 (.17) | .78 / .61 / .54 / .52 | -.32 (.15) / -.55 (.13) / -.87 (.13) / -.98 (.18) | .0054 (.0027) / .0046 (.0020) / .0034 (.0011) / .0032 (.0010) | .33 (.71), 9 |
| call 20-30 | .65 (.27) / -.05 (.09) / .14 (.16) / .10 (.17) | .94 / .86 / .80 / .79 | -.36 (.05) / -.74 (.02) / -.79 (.06) / -.78 (.06) | .0005 (.0003) / .0010 (.0004) / .0009 (.0004) / .0008 (.0004) | .38 (.10), 11 |
| q low | .40 (.14) / .03 (.12) / .03 (.08) / -.02 (.09) | .78 / .53 / .28 / .21 | -.22 (.10) / -.72 (.19) / -.69 (.16) / -.83 (.08) | .0146 (.0059) / .0213 (.0049) / .0200 (.0037) / .0187 (.0032) | .28 (.46), 16 |
| q mid | .23 (.21) / .00 (.08) / .17 (.13) / .16 (.16) | .90 / .70 / .64 / .63 | -.42 (.04) / -.65 (.03) / -.84 (.05) / -.87 (.06) | .0019 (.0013) / .0026 (.0010) / .0020 (.0008) / .0019 (.0007) | .25 (.41), 6 |
| q high | .81 (.23) / .26 (.24) / -.08 (.11) / -.09 (.17) | .90 / .89 / .89 / .89 | +.29 (.24) / -.01 (.23) / -.37 (.20) / -.40 (.18) | .0019 (.0016) / .0016 (.0014) / .0008 (.0007) / .0007 (.0005) | 1.11 (–), 9; d_1 .0027 from one start |
| stall 0-1 | .37 (.17) / .03 (.12) / .02 (.08) / -.01 (.10) | .89 / .71 / .59 / .56 | -.06 (.10) / -.36 (.08) / -.36 (.11) / -.64 (.12) | .0070 (.0033) / .0110 (.0030) / .0104 (.0025) / .0096 (.0022) | .45 (1.18), 22 |
| stall 2-4 | .48 (.14) / .12 (.08) / .15 (.14) / .16 (.12) | .70 / .56 / .48 / .43 | -.33 (.02) / -.93 (.05) / -.90 (.01) / -.95 (.02) | .0090 (.0038) / .0082 (.0032) / .0055 (.0018) / .0050 (.0016) | .12 (.15), 5 |
| stall >=5 | .64 (.24) / .20 (.11) / .04 (.16) / -.16 (.29) | .89 / .78 / .70 / .69 | -.32 / -.72 / -.74 / -.74 (one start carries the call-1 spread) | .0013 (.0008) / .0014 (.0007) / .0015 (.0008) / .0015 (.0008) | .72 (.25), 4 |
| between witnesses | .84 (.24) / .25 (.11) / .06 (.08) / .07 (.11) | .60 / .22 / .11 / .06 | -.07 (.08) / -.41 (.05) / -.55 (.09) / -.80 (.05) | .0069 (.0030) / .0087 (.0023) / .0060 (.0012) / .0058 (.0012) | .40 (.15), 6 |
| q = .5 | .28 (.09) / .01 (.12) / .03 (.08) / -.02 (.09) | .80 / .53 / .25 / .19 | -.31 (.03) / -.88 (.10) / -.78 (.14) / -.84 (.10) | .0163 (.0067) / .0232 (.0054) / .0221 (.0040) / .0204 (.0035) | .21 (1.34), 13 |

Progress curve: mean v_k (se) over all 100 hzn1 starts (both phases), by start call index:

| bin | n (improve) | k1 | k2 | k4 | k6 | k8 | k10 |
|---|---|---|---|---|---|---|---|
| 0-9 | 34 (19) | .119 (.040) | .176 (.048) | .265 (.052) | .326 (.052) | .371 (.053) | .407 (.053) |
| 10-19 | 30 (15) | .069 (.028) | .143 (.040) | .186 (.045) | .205 (.047) | .221 (.049) | .231 (.049) |
| 20-30 | 36 (30) | .005 (.004) | .010 (.008) | .015 (.009) | .018 (.009) | .021 (.010) | .023 (.010) |

## hzn2 (teacher sibling vs 3 cs3 siblings), improve

L_k with se, k = 1 / 2 / 4 / 8 / 10:

| cell | n | mean t0, q, stall | L_1 | L_2 | L_4 | L_8 | L_10 |
|---|---|---|---|---|---|---|---|
| call 0-9 | 20 | 4.4, .761, 0.7 | +.0044 (.0085) | -.0012 (.0106) | -.0269 (.0140) | -.0147 (.0101) | -.0048 (.0080) |
| call 10-19 | 24 | 14.2, .881, 1.3 | +.0050 (.0043) | +.0066 (.0032) | +.0046 (.0040) | +.0041 (.0038) | +.0043 (.0037) |
| call 20-30 | 22 | 24.5, .929, 2.0 | -.0004 (.0003) | -.0010 (.0009) | +.0011 (.0012) | +.0011 (.0013) | +.0028 (.0031) |
| q low | 23 | 9.5, .693, 1.2 | +.0067 (.0080) | +.0032 (.0094) | -.0173 (.0124) | -.0029 (.0086) | +.0062 (.0079) |
| q mid | 23 | 15.7, .925, 1.3 | +.0025 (.0032) | +.0029 (.0029) | +.0003 (.0052) | -.0041 (.0052) | -.0023 (.0029) |
| q high | 20 | 19.4, .979, 1.6 | -.0005 (.0003) | -.0014 (.0009) | -.0005 (.0003) | -.0004 (.0003) | -.0011 (.0008) |
| stall 0-1 | 46 | 14.0, .837, 0.2 | +.0044 (.0043) | +.0019 (.0049) | -.0094 (.0066) | -.0056 (.0046) | -.0018 (.0035) |
| stall 2-4 | 14 | 15.3, .879, 2.6 | 0 | +.0019 (.0020) | +.0023 (.0046) | +.0062 (.0060) | +.0107 (.0077) |
| stall >=5 | 6 | 17.8, 1, 7.0 | 0 | 0 | 0 | 0 | 0 |
| q = 1 | 38 | 17.0, 1, 1.9 | 0 | 0 | 0 | 0 | 0 |
| between witnesses | 21 | 12.2, .729, 0.3 | +.0061 (.0088) | -.0020 (.0082) | -.0163 (.0132) | -.0024 (.0075) | +.0010 (.0063) |
| q = .5 | 7 | 9.0, .500, 1.1 | +.0104 (.0102) | +.0218 (.0209) | -.0086 (.0216) | -.0173 (.0249) | +.0067 (.0220) |
