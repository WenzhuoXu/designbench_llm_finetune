# Value model V_F v4, fit report

Roundtable 20261209-162936-8b24, adopted P7, (3). One instance per family and phase (arch mean, d 64, changed-token pool; improve V = k softplus(a h_scaled + Delta) calls left / B). Units: realized remaining S_B-weighted level gain / S_fit,{F,phase}. Figures on sibling groups left out of the fit (5 folds by start; out-of-fold predictions). b = cov(dg, dy) / var(dg) within groups, se clustered by start (CR1), EV = 1 - sum (dy - dg)^2 / sum dy^2. alpha candidate = clip(b - se, 0, 1); deployed (coordinator 12-09 amendments): R or H eligible only with >= 30 start states; both eligible with opposite slope signs -> 0 (R/H sign); both eligible, same sign -> the candidate with the smaller se; one eligible -> its candidate; none -> 0.

R = complete RL sibling groups (cap1-3, run2, run2k), post-call-1 state of each sibling, g = V(s) at source rl. H = hzn1/hzn2 sibling groups, y_i = mean over continuations of G_n / S_fit, g_i = rho_F(c_1, c_n) V(s_1,i) at source cs3. Equal-level subset: siblings whose call-1 reward is 0.

## All siblings

| family | head | R rows (groups, starts) | R EV | R slope (se) | R alpha cand. | H siblings (groups, starts) | H EV | H slope (se) | H alpha cand. | alpha deployed |
|---|---|---|---|---|---|---|---|---|---|---|
| T1 | repair | 148 (49, 37) | 0.443 | 2.10 (0.80) | 1.000 | 76 (20, 20) | 0.188 | 1.75 (0.38) | 1.000 | 1.000 (R) |
| T1 | improve | 155 (39, 30) | -0.098 | -9.78 (0.33) | 0.000 | 122 (31, 31) | 0.447 | 1.74 (0.26) | 1.000 | 0.000 (R/H sign) |
| T2 | repair | 356 (133, 72) | 0.492 | 0.98 (0.17) | 0.812 | 41 (13, 11) | 0.042 | 3.12 (2.16) | 0.954 | 0.812 (R) |
| T2 | improve | 692 (173, 121) | -0.014 | -0.42 (0.36) | 0.000 | 154 (40, 40) | -0.007 | 0.47 (0.40) | 0.072 | 0.000 (R/H sign) |
| T3 | repair | 284 (103, 49) | -0.120 | 0.46 (0.10) | 0.354 | 40 (12, 10) | -0.192 | 0.25 (0.08) | 0.169 | 0.354 (R) |
| T3 | improve | 72 (18, 14) | 0.008 | 1.82 (1.40) | 0.422 | 156 (40, 39) | 0.522 | 1.63 (0.30) | 1.000 | 1.000 (H) |
| T4 | repair | 403 (160, 72) | 0.711 | 1.03 (0.06) | 0.968 | 33 (10, 10) | 0.298 | 1.17 (0.49) | 0.678 | 0.968 (R) |
| T4 | improve | 324 (81, 53) | -0.034 | -0.71 (0.85) | 0.000 | 159 (42, 42) | 0.143 | 1.15 (0.70) | 0.459 | 0.000 (R/H sign) |

Heads whose deployed alpha changes under the 12-09 amendments (fit --realpha; weights and S_fit unchanged): T1 improve 1.000 (H) -> 0.000 (R/H sign); T3 repair 0.169 (H) -> 0.354 (R); T4 improve 0.459 (H) -> 0.000 (R/H sign).

## Equal-level subset (call-1 reward 0)

| family | head | R rows (groups, starts) | R EV | R slope (se) | R alpha cand. | H siblings (groups, starts) | H EV | H slope (se) | H alpha cand. |
|---|---|---|---|---|---|---|---|---|---|
| T1 | repair | 105 (34, 26) | -2.686 | -0.04 (0.05) | 0.000 | 58 (17, 17) | 0.076 | 1.23 (0.71) | 0.525 |
| T1 | improve | 91 (26, 21) | 0.046 | 31.59 (2.73) | 1.000 | 73 (22, 22) | -0.024 | -2.00 (3.15) | 0.000 |
| T2 | repair | 83 (37, 25) | - | - | - | 9 (3, 3) | 0.034 | 4.18 (7.32) | 0.000 |
| T2 | improve | 377 (116, 81) | -0.011 | -0.13 (0.48) | 0.000 | 52 (16, 16) | -0.083 | -0.53 (0.82) | 0.000 |
| T3 | repair | 45 (18, 12) | - | - | - | 9 (3, 3) | 0.076 | 2.05 (1.63) | 0.413 |
| T3 | improve | 64 (18, 14) | -0.001 | 0.37 (1.61) | 0.000 | 105 (29, 29) | -0.052 | 0.44 (0.44) | 0.000 |
| T4 | repair | 268 (106, 37) | -0.033 | 0.02 (0.03) | 0.000 | 25 (9, 9) | 0.235 | 5.28 (1.61) | 1.000 |
| T4 | improve | 159 (48, 35) | -0.032 | -2.09 (1.39) | 0.000 | 87 (26, 26) | -0.160 | -1.19 (0.57) | 0.000 |

## Within (problem, source, calls used), out-of-fold complete rows

| family | head | rows (groups, starts) | EV | slope (se) | OOF complete rows EV (rows) |
|---|---|---|---|---|---|
| T1 | repair | 3,412 (683, 216) | -0.032 | 0.36 (0.22) | 0.589 (4,483) |
| T1 | improve | 3,580 (1,584, 89) | 0.477 | 2.10 (0.59) | 0.663 (5,408) |
| T2 | repair | 3,600 (370, 267) | 0.242 | 0.67 (0.06) | 0.893 (3,885) |
| T2 | improve | 8,207 (2,345, 186) | 0.032 | 0.56 (0.20) | 0.739 (12,039) |
| T3 | repair | 3,385 (469, 347) | 0.756 | 0.98 (0.08) | 0.896 (3,886) |
| T3 | improve | 4,002 (1,535, 69) | -0.574 | 0.30 (0.13) | 0.678 (6,542) |
| T4 | repair | 5,425 (484, 496) | 0.864 | 1.04 (0.02) | 0.948 (5,799) |
| T4 | improve | 7,019 (2,105, 152) | 0.280 | 0.68 (0.11) | 0.847 (9,101) |

## Rows and fit

| family | head | rows by source | S_fit | p_td | steps s1 / s2 (stage-2 rows from) | loss s1 / s2 | rho mean (fallbacks) | params | seconds |
|---|---|---|---|---|---|---|---|---|---|
| T1 | repair | base_mc 234, cs3_mc 602, hzn_mc 380, hzn_td 1,272, rl_mc 1,444, rl_td 12,284, teacher_mc 1,823, teacher_td 293 | 0.9823 | 0.500 | 1500 / 300 (cap2/cap3, 1,795) | 0.0138 / 0.0151 | 0.787 (0) | 324,418 | 277.7 |
| T1 | improve | base_mc 309, cs3_mc 1,417, hzn_mc 187, hzn_td 3,308, rl_mc 328, rl_td 7,993, teacher_mc 3,167, teacher_td 226 | 0.4915 | 0.500 | 1500 / 300 (run2/run2k, 8,321) | 0.0029 / 0.0025 | 0.643 (0) | 324,418 | 291.1 |
| T2 | repair | base_mc 88, cs3_mc 119, hzn_mc 257, hzn_td 27, rl_mc 2,998, rl_td 1,698, teacher_mc 423 | 0.6162 | 0.307 | 1500 / 300 (cap2/cap3, 405) | 0.0010 / 0.0009 | 1.000 (0) | 324,418 | 173.4 |
| T2 | improve | base_mc 1,919, cs3_mc 1,886, hzn_mc 289, hzn_td 4,695, rl_mc 3,170, rl_td 56,274, teacher_mc 4,775, teacher_td 324 | 0.4401 | 0.500 | 1718 / 378 (cap2/cap3, 48,497) | 0.0110 / 0.0132 | 0.622 (0) | 324,418 | 173.8 |
| T3 | repair | base_mc 68, cs3_mc 224, hzn_mc 293, hzn_td 18, rl_mc 2,789, rl_td 4,902, teacher_mc 512 | 0.8128 | 0.500 | 1500 / 300 (cap2/cap3, 933) | 0.0020 / 0.0019 | 0.999 (0) | 324,418 | 4074.3 |
| T3 | improve | base_mc 384, cs3_mc 1,787, hzn_mc 205, hzn_td 4,675, rl_mc 148, rl_td 15,789, teacher_mc 4,018, teacher_td 602 | 0.1695 | 0.500 | 1500 / 300 (cap2/cap3, 5,649) | 0.0083 / 0.0082 | 0.739 (0) | 324,418 | 4060.6 |
| T4 | repair | base_mc 16, cs3_mc 248, hzn_mc 226, hzn_td 299, rl_mc 4,917, rl_td 6,117, teacher_mc 392 | 1.832 | 0.500 | 1500 / 300 (cap2/cap3, 1,153) | 0.0026 / 0.0019 | 0.982 (0) | 324,418 | 389.5 |
| T4 | improve | base_mc 491, cs3_mc 1,879, hzn_mc 256, hzn_td 4,773, rl_mc 1,268, rl_td 23,974, teacher_mc 5,207, teacher_td 327 | 2.67 | 0.500 | 1500 / 300 (cap2/cap3, 10,539) | 0.0062 / 0.0056 | 0.627 (0) | 324,418 | 362.5 |
