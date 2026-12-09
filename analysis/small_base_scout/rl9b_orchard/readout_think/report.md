# Advantage vs think tokens, pooled per stage (trained rows, |A| > 1e-12)

Source: rollouts_gpg logs of cap1 / cap2 / cap3; rewards from each stage's reward.py, advantages from each stage's adv.py with the divisors / clip reference / gain each update logged (think_adv.py). SE: bootstrap over sibling groups (uid of one update), 300 resamples. Validation per update in validation.tsv.

## 1. Full advantage A

| stage | cell | n | cov(A,think) (se) | rho (se) | think A>0 | think A<0 | diff (se) | n+ | n- |
|---|---|---|---|---|---|---|---|---|---|
| cap1 | ALL | 15693 | -23.7 (2.7) | -0.105 (0.008) | 2501 | 2939 | -437 (34) | 7248 | 8445 |
| cap1 | T1|repair | 3917 | -15.7 (5.1) | -0.060 (0.015) | 2739 | 3040 | -300 (66) | 1610 | 2307 |
| cap1 | T2|repair | 899 | 0.5 (8.2) | 0.015 (0.031) | 1760 | 1880 | -120 (109) | 475 | 424 |
| cap1 | T3|repair | 2358 | -17.7 (7.4) | -0.058 (0.019) | 3047 | 3201 | -154 (99) | 1056 | 1302 |
| cap1 | T4|improve | 4957 | -18.0 (3.5) | -0.086 (0.013) | 1766 | 2110 | -344 (51) | 2417 | 2540 |
| cap1 | T4|repair | 3562 | -51.3 (6.5) | -0.159 (0.014) | 3193 | 3996 | -803 (65) | 1690 | 1872 |
| cap2 | ALL | 11704 | -1.6 (1.9) | -0.009 (0.007) | 2057 | 2111 | -54 (34) | 5460 | 6244 |
| cap2 | T1|repair | 612 | -26.6 (13.8) | -0.095 (0.034) | 2929 | 3351 | -423 (171) | 297 | 315 |
| cap2 | T2|improve | 9092 | 2.1 (1.4) | 0.005 (0.007) | 1898 | 1907 | -9 (30) | 4193 | 4899 |
| cap2 | T2|repair | 148 | 28.4 (23.9) | 0.052 (0.068) | 2280 | 1997 | 282 (206) | 74 | 74 |
| cap2 | T3|repair | 336 | -21.3 (23.8) | -0.063 (0.054) | 3300 | 3832 | -531 (262) | 168 | 168 |
| cap2 | T4|improve | 1028 | 1.4 (5.5) | -0.024 (0.023) | 1811 | 1890 | -79 (94) | 476 | 552 |
| cap2 | T4|repair | 488 | -35.5 (19.8) | -0.079 (0.044) | 3261 | 4022 | -761 (211) | 252 | 236 |
| cap3 | ALL | 1400 | 3.0 (12.2) | 0.018 (0.019) | 3854 | 3764 | 91 (129) | 694 | 706 |
| cap3 | T1|repair | 52 | 6.1 (84.4) | -0.066 (0.152) | 3104 | 3772 | -668 (510) | 27 | 25 |
| cap3 | T2|improve | 188 | -0.2 (13.4) | -0.088 (0.059) | 3217 | 3504 | -287 (290) | 85 | 103 |
| cap3 | T2|repair | 24 | 0.4 (66.9) | 0.010 (0.182) | 2571 | 1926 | 646 (958) | 14 | 10 |
| cap3 | T3|anchor | 384 | -8.0 (3.1) | -0.118 (0.046) | 6972 | 7258 | -285 (161) | 211 | 173 |
| cap3 | T3|repair | 48 | 9.8 (71.4) | -0.038 (0.086) | 4096 | 4744 | -649 (686) | 25 | 23 |
| cap3 | T4|improve | 664 | 11.9 (15.7) | 0.020 (0.034) | 2030 | 2052 | -22 (123) | 310 | 354 |
| cap3 | T4|repair | 40 | -180.1 (163.0) | -0.090 (0.133) | 3585 | 5084 | -1499 (733) | 22 | 18 |

## 2a. Return part A_R = gain * clip(A_ret / div, +-ref)

| stage | cell | n | cov(A,think) (se) | rho (se) | think A>0 | think A<0 | diff (se) | n+ | n- |
|---|---|---|---|---|---|---|---|---|---|
| cap1 | ALL | 15693 | -17.5 (2.2) | -0.104 (0.007) | 2461 | 2904 | -443 (34) | 6288 | 8476 |
| cap1 | T1|repair | 3917 | -15.0 (4.7) | -0.065 (0.015) | 2620 | 3024 | -404 (62) | 1489 | 2295 |
| cap1 | T2|repair | 899 | 1.0 (7.4) | 0.014 (0.029) | 1741 | 1881 | -141 (106) | 470 | 425 |
| cap1 | T3|repair | 2358 | -13.0 (6.7) | -0.057 (0.019) | 3024 | 3220 | -196 (107) | 984 | 1342 |
| cap1 | T4|improve | 4957 | -10.3 (3.5) | -0.094 (0.013) | 1616 | 2013 | -397 (49) | 1783 | 2558 |
| cap1 | T4|repair | 3562 | -39.2 (5.3) | -0.157 (0.013) | 3137 | 3990 | -854 (66) | 1562 | 1856 |
| cap2 | ALL | 11704 | -0.8 (1.6) | -0.011 (0.007) | 2035 | 2106 | -71 (28) | 5345 | 6281 |
| cap2 | T1|repair | 612 | -26.3 (13.2) | -0.111 (0.034) | 2734 | 3337 | -603 (164) | 275 | 321 |
| cap2 | T2|improve | 9092 | 2.0 (1.5) | 0.002 (0.008) | 1892 | 1912 | -20 (34) | 4157 | 4931 |
| cap2 | T2|repair | 148 | 32.4 (24.8) | 0.054 (0.076) | 2280 | 1997 | 282 (234) | 74 | 74 |
| cap2 | T3|repair | 336 | -13.1 (20.9) | -0.055 (0.050) | 3290 | 3772 | -482 (259) | 158 | 170 |
| cap2 | T4|improve | 1028 | 4.2 (5.4) | -0.019 (0.025) | 1767 | 1827 | -61 (94) | 431 | 551 |
| cap2 | T4|repair | 488 | -27.3 (18.2) | -0.074 (0.042) | 3254 | 3986 | -732 (202) | 250 | 234 |
| cap3 | ALL | 1400 | 6.1 (11.3) | 0.008 (0.019) | 3222 | 3664 | -442 (124) | 568 | 704 |
| cap3 | T1|repair | 52 | 5.6 (77.5) | -0.064 (0.143) | 3104 | 3772 | -668 (484) | 27 | 25 |
| cap3 | T2|improve | 188 | 0.2 (12.8) | -0.090 (0.057) | 3225 | 3492 | -266 (301) | 83 | 105 |
| cap3 | T2|repair | 24 | 0.4 (67.6) | 0.010 (0.184) | 2571 | 1926 | 646 (909) | 14 | 10 |
| cap3 | T3|anchor | 384 | -3.0 (1.8) | -0.056 (0.059) | 6796 | 7119 | -323 (244) | 95 | 165 |
| cap3 | T3|repair | 48 | 14.3 (62.0) | -0.036 (0.082) | 4123 | 4690 | -566 (617) | 24 | 24 |
| cap3 | T4|improve | 664 | 14.1 (15.6) | 0.025 (0.033) | 2043 | 2019 | 24 (120) | 303 | 357 |
| cap3 | T4|repair | 40 | -162.6 (148.9) | -0.090 (0.133) | 3585 | 5084 | -1499 (698) | 22 | 18 |

## 2b. Validity part A_V = u - b^u

| stage | cell | n | cov(A,think) (se) | rho (se) | think A>0 | think A<0 | diff (se) | n+ | n- |
|---|---|---|---|---|---|---|---|---|---|
| cap1 | ALL | 15693 | -6.2 (0.5) | -0.073 (0.008) | 3062 | 4059 | -997 (60) | 3369 | 2471 |
| cap1 | T1|repair | 3917 | -0.8 (0.4) | 0.042 (0.016) | 3825 | 4345 | -520 (279) | 228 | 88 |
| cap1 | T2|repair | 899 | -0.5 (0.8) | -0.005 (0.042) | 2551 | 3152 | -601 (894) | 27 | 12 |
| cap1 | T3|repair | 2358 | -4.6 (1.4) | -0.014 (0.022) | 3674 | 4066 | -393 (170) | 547 | 396 |
| cap1 | T4|improve | 4957 | -7.7 (0.8) | -0.027 (0.013) | 2277 | 3350 | -1073 (94) | 1179 | 625 |
| cap1 | T4|repair | 3562 | -12.1 (1.2) | -0.147 (0.014) | 3374 | 4376 | -1002 (72) | 1388 | 1350 |
| cap2 | ALL | 11704 | -0.8 (0.2) | 0.024 (0.010) | 3076 | 3646 | -571 (166) | 611 | 365 |
| cap2 | T1|repair | 612 | -0.4 (1.5) | 0.101 (0.044) | 4489 | 4374 | 115 (785) | 51 | 21 |
| cap2 | T2|improve | 9092 | 0.1 (0.1) | 0.026 (0.008) | 2439 | 2141 | 298 (202) | 172 | 96 |
| cap2 | T2|repair | 148 | -4.0 (2.6) | -0.028 (0.070) | 2279 | 6215 | -3936 (740) | 6 | 2 |
| cap2 | T3|repair | 336 | -8.3 (3.1) | -0.043 (0.046) | 3975 | 4831 | -856 (336) | 87 | 57 |
| cap2 | T4|improve | 1028 | -2.8 (0.9) | -0.014 (0.024) | 2012 | 2682 | -670 (245) | 131 | 65 |
| cap2 | T4|repair | 488 | -8.2 (3.3) | -0.084 (0.045) | 3705 | 4607 | -902 (296) | 164 | 124 |
| cap3 | ALL | 1400 | -3.1 (0.9) | 0.101 (0.023) | 5765 | 6597 | -831 (192) | 258 | 122 |
| cap3 | T1|repair | 52 | 0.5 (3.2) | -0.074 (0.185) | 3363 | 3241 | 122 (839) | 9 | 3 |
| cap3 | T2|improve | 188 | -0.4 (0.5) | 0.057 (0.041) | 4793 | 5282 | -489 (629) | 6 | 2 |
| cap3 | T2|repair | 24 | 0.0 (0.0) | - (-) | - | - | - (-) | 0 | 0 |
| cap3 | T3|anchor | 384 | -5.0 (2.0) | -0.097 (0.042) | 6998 | 7455 | -458 (148) | 171 | 85 |
| cap3 | T3|repair | 48 | -4.4 (8.0) | 0.146 (0.113) | 5387 | 6158 | -771 (766) | 17 | 7 |
| cap3 | T4|improve | 664 | -2.2 (0.9) | -0.056 (0.034) | 2095 | 3687 | -1592 (421) | 44 | 20 |
| cap3 | T4|repair | 40 | -17.5 (10.0) | -0.136 (0.113) | 4370 | 6792 | -2422 (857) | 11 | 5 |

## 2c. A on rows whose thinking hit the budget (think_end = budget)

| stage | cell | n | cov(A,think) (se) | rho (se) | think A>0 | think A<0 | diff (se) | n+ | n- |
|---|---|---|---|---|---|---|---|---|---|
| cap1 | ALL | 670 | 0.0 (0.0) | - (-) | 8000 | 8000 | 0 (0) | 201 | 469 |
| cap1 | T1|repair | 190 | 0.0 (0.0) | - (-) | 8000 | 8000 | 0 (0) | 62 | 128 |
| cap1 | T2|repair | 16 | 0.0 (0.0) | - (-) | 8000 | 8000 | 0 (0) | 6 | 10 |
| cap1 | T3|repair | 195 | 0.0 (0.0) | - (-) | 8000 | 8000 | 0 (0) | 69 | 126 |
| cap1 | T4|improve | 65 | 0.0 (0.0) | - (-) | 8000 | 8000 | 0 (0) | 12 | 53 |
| cap1 | T4|repair | 204 | 0.0 (0.0) | - (-) | 8000 | 8000 | 0 (0) | 52 | 152 |
| cap2 | ALL | 289 | 0.0 (0.0) | - (-) | 8000 | 8000 | 0 (0) | 117 | 172 |
| cap2 | T1|repair | 43 | 0.0 (0.0) | - (-) | 8000 | 8000 | 0 (0) | 22 | 21 |
| cap2 | T2|improve | 152 | 0.0 (0.0) | - (-) | 8000 | 8000 | 0 (0) | 63 | 89 |
| cap2 | T2|repair | 4 | 0.0 (0.0) | - (-) | 8000 | 8000 | 0 (0) | 3 | 1 |
| cap2 | T3|repair | 37 | 0.0 (0.0) | - (-) | 8000 | 8000 | 0 (0) | 10 | 27 |
| cap2 | T4|improve | 7 | 0.0 (0.0) | - (-) | 8000 | 8000 | 0 (0) | 1 | 6 |
| cap2 | T4|repair | 46 | 0.0 (0.0) | - (-) | 8000 | 8000 | 0 (0) | 18 | 28 |
| cap3 | ALL | 297 | 0.0 (0.0) | - (-) | 8000 | 8000 | 0 (0) | 147 | 150 |
| cap3 | T1|repair | 3 | 0.0 (0.0) | - (-) | 8000 | 8000 | 0 (0) | 1 | 2 |
| cap3 | T2|improve | 17 | 0.0 (0.0) | - (-) | 8000 | 8000 | 0 (0) | 9 | 8 |
| cap3 | T3|anchor | 253 | 0.0 (0.0) | - (-) | 8000 | 8000 | 0 (0) | 129 | 124 |
| cap3 | T3|repair | 9 | 0.0 (0.0) | - (-) | 8000 | 8000 | 0 (0) | 4 | 5 |
| cap3 | T4|improve | 5 | 0.0 (0.0) | - (-) | - | 8000 | - (-) | 0 | 5 |
| cap3 | T4|repair | 9 | 0.0 (0.0) | - (-) | 8000 | 8000 | 0 (0) | 3 | 6 |

## 2d. A on rows that closed on their own (think_end = closed)

| stage | cell | n | cov(A,think) (se) | rho (se) | think A>0 | think A<0 | diff (se) | n+ | n- |
|---|---|---|---|---|---|---|---|---|---|
| cap1 | ALL | 15019 | -9.3 (2.1) | -0.079 (0.007) | 2343 | 2642 | -298 (30) | 7045 | 7974 |
| cap1 | T1|repair | 3727 | -8.6 (4.2) | -0.046 (0.014) | 2529 | 2748 | -220 (56) | 1548 | 2179 |
| cap1 | T2|repair | 883 | 5.2 (5.9) | 0.026 (0.027) | 1680 | 1732 | -52 (87) | 469 | 414 |
| cap1 | T3|repair | 2161 | 3.9 (6.3) | -0.018 (0.019) | 2700 | 2690 | 10 (84) | 987 | 1174 |
| cap1 | T4|improve | 4892 | -8.8 (2.5) | -0.067 (0.013) | 1735 | 1985 | -249 (43) | 2405 | 2487 |
| cap1 | T4|repair | 3356 | -27.7 (5.8) | -0.122 (0.015) | 3036 | 3643 | -606 (65) | 1636 | 1720 |
| cap2 | ALL | 11415 | 1.0 (1.7) | -0.002 (0.007) | 1927 | 1944 | -17 (28) | 5343 | 6072 |
| cap2 | T1|repair | 569 | -20.9 (11.8) | -0.106 (0.034) | 2523 | 3019 | -496 (141) | 275 | 294 |
| cap2 | T2|improve | 8940 | 1.7 (1.2) | 0.006 (0.008) | 1805 | 1794 | 10 (31) | 4130 | 4810 |
| cap2 | T2|repair | 144 | 5.6 (23.2) | 0.025 (0.086) | 2038 | 1915 | 123 (223) | 71 | 73 |
| cap2 | T3|repair | 299 | 42.9 (18.3) | 0.061 (0.058) | 3003 | 3034 | -31 (241) | 158 | 141 |
| cap2 | T4|improve | 1021 | 2.9 (5.0) | -0.016 (0.022) | 1798 | 1823 | -25 (82) | 475 | 546 |
| cap2 | T4|repair | 442 | -27.5 (21.4) | -0.067 (0.049) | 2896 | 3487 | -590 (189) | 234 | 208 |
| cap3 | ALL | 1103 | 17.7 (10.8) | 0.035 (0.027) | 2740 | 2621 | 119 (119) | 547 | 556 |
| cap3 | T1|repair | 49 | -14.0 (84.2) | -0.080 (0.163) | 2916 | 3405 | -489 (557) | 26 | 23 |
| cap3 | T2|improve | 171 | -9.6 (10.9) | -0.112 (0.066) | 2651 | 3125 | -474 (228) | 76 | 95 |
| cap3 | T2|repair | 23 | 0.4 (73.4) | 0.020 (0.219) | 2153 | 1926 | 228 (729) | 13 | 10 |
| cap3 | T3|anchor | 131 | -3.9 (6.6) | -0.047 (0.085) | 5355 | 5379 | -23 (316) | 82 | 49 |
| cap3 | T3|repair | 39 | 0.2 (63.6) | -0.004 (0.115) | 3352 | 3840 | -488 (538) | 21 | 18 |
| cap3 | T4|improve | 659 | 29.3 (15.2) | 0.036 (0.036) | 2030 | 1967 | 63 (125) | 310 | 349 |
| cap3 | T4|repair | 31 | -29.4 (74.4) | 0.050 (0.166) | 2888 | 3626 | -738 (566) | 19 | 12 |

## 2e. Budget-hit vs closed rows: mean A, share A < 0 (trained rows)

| stage | cell | n budget | mean A budget | share<0 budget | n closed | mean A closed | share<0 closed | n im_end |
|---|---|---|---|---|---|---|---|---|
| cap1 | ALL | 670 | -0.0659 | 0.700 | 15019 | 0.0009 | 0.531 | 4 |
| cap1 | T1|repair | 190 | -0.0327 | 0.674 | 3727 | -0.0021 | 0.585 | 0 |
| cap1 | T2|repair | 16 | -0.0408 | 0.625 | 883 | 0.0007 | 0.469 | 0 |
| cap1 | T3|repair | 195 | -0.0493 | 0.646 | 2161 | 0.0041 | 0.543 | 2 |
| cap1 | T4|improve | 65 | -0.1181 | 0.815 | 4892 | -0.0007 | 0.508 | 0 |
| cap1 | T4|repair | 204 | -0.0980 | 0.745 | 3356 | 0.0044 | 0.513 | 2 |
| cap2 | ALL | 289 | -0.0179 | 0.595 | 11415 | -0.0001 | 0.532 | 0 |
| cap2 | T1|repair | 43 | -0.0234 | 0.488 | 569 | -0.0024 | 0.517 | 0 |
| cap2 | T2|improve | 152 | 0.0044 | 0.586 | 8940 | -0.0002 | 0.538 | 0 |
| cap2 | T2|repair | 4 | 0.1409 | 0.250 | 144 | -0.0039 | 0.507 | 0 |
| cap2 | T3|repair | 37 | -0.1085 | 0.730 | 299 | 0.0134 | 0.472 | 0 |
| cap2 | T4|improve | 7 | -0.0354 | 0.857 | 1021 | -0.0009 | 0.535 | 0 |
| cap2 | T4|repair | 46 | -0.0251 | 0.609 | 442 | 0.0007 | 0.471 | 0 |
| cap3 | ALL | 297 | -0.0122 | 0.505 | 1103 | 0.0001 | 0.504 | 0 |
| cap3 | T1|repair | 3 | 0.0717 | 0.667 | 49 | -0.0016 | 0.469 | 0 |
| cap3 | T2|improve | 17 | 0.0185 | 0.471 | 171 | -0.0018 | 0.556 | 0 |
| cap3 | T2|repair | 1 | 0.0002 | 0.000 | 23 | -0.0000 | 0.435 | 0 |
| cap3 | T3|anchor | 253 | -0.0038 | 0.490 | 131 | 0.0074 | 0.374 | 0 |
| cap3 | T3|repair | 9 | 0.0095 | 0.556 | 39 | -0.0048 | 0.462 | 0 |
| cap3 | T4|improve | 5 | -0.3859 | 1.000 | 659 | -0.0022 | 0.530 | 0 |
| cap3 | T4|repair | 9 | -0.1493 | 0.667 | 31 | 0.0377 | 0.387 | 0 |

## 3. Mean advantage per cell and stage; zero within sibling groups?

Group = one uid (sibling sessions of one prefix draw) in one update; group sum over its trained rows.

| stage | cell | n trained | mean A | mean A_R | mean A_V | share A<0 | groups | mean group sum A | share groups abs(sum A) > 1e-9 | mean A all rows (j=0) |
|---|---|---|---|---|---|---|---|---|---|---|
| cap1 | ALL | 15693 | -0.0020 | -0.0018 | -0.0001 | 0.538 | 2233 | -0.01382 | 0.110 | -0.0022 |
| cap1 | T1|repair | 3917 | -0.0036 | -0.0036 | 0.0000 | 0.589 | 551 | -0.02572 | 0.136 | -0.0037 |
| cap1 | T2|repair | 899 | -0.0000 | 0.0000 | -0.0000 | 0.472 | 143 | 0.00000 | 0.000 | -0.0000 |
| cap1 | T3|repair | 2358 | -0.0004 | -0.0004 | -0.0000 | 0.552 | 320 | -0.00285 | 0.075 | -0.0006 |
| cap1 | T4|improve | 4957 | -0.0023 | -0.0023 | 0.0000 | 0.512 | 662 | -0.01694 | 0.095 | -0.0030 |
| cap1 | T4|repair | 3562 | -0.0013 | -0.0007 | -0.0006 | 0.526 | 557 | -0.00820 | 0.149 | -0.0009 |
| cap2 | ALL | 11704 | -0.0005 | -0.0005 | -0.0000 | 0.533 | 2926 | -0.00199 | 0.034 | -0.0005 |
| cap2 | T1|repair | 612 | -0.0039 | -0.0039 | -0.0000 | 0.515 | 153 | -0.01542 | 0.124 | -0.0031 |
| cap2 | T2|improve | 9092 | -0.0002 | -0.0002 | -0.0000 | 0.539 | 2273 | -0.00064 | 0.022 | -0.0002 |
| cap2 | T2|repair | 148 | -0.0000 | -0.0000 | -0.0000 | 0.500 | 37 | -0.00000 | 0.000 | -0.0000 |
| cap2 | T3|repair | 336 | -0.0000 | -0.0000 | -0.0000 | 0.500 | 84 | -0.00011 | 0.012 | -0.0000 |
| cap2 | T4|improve | 1028 | -0.0011 | -0.0011 | -0.0000 | 0.537 | 257 | -0.00457 | 0.039 | -0.0010 |
| cap2 | T4|repair | 488 | -0.0017 | -0.0017 | 0.0000 | 0.484 | 122 | -0.00680 | 0.156 | -0.0014 |
| cap3 | ALL | 1400 | -0.0025 | -0.0025 | -0.0000 | 0.504 | 350 | -0.01013 | 0.049 | -0.0023 |
| cap3 | T1|repair | 52 | 0.0027 | 0.0027 | -0.0000 | 0.481 | 13 | 0.01066 | 0.154 | 0.0019 |
| cap3 | T2|improve | 188 | -0.0000 | -0.0000 | -0.0000 | 0.548 | 47 | -0.00000 | 0.000 | -0.0000 |
| cap3 | T2|repair | 24 | 0.0000 | 0.0000 | 0.0000 | 0.417 | 6 | 0.00000 | 0.000 | 0.0000 |
| cap3 | T3|anchor | 384 | -0.0000 | -0.0000 | -0.0000 | 0.451 | 96 | -0.00000 | 0.000 | -0.0000 |
| cap3 | T3|repair | 48 | -0.0022 | -0.0022 | -0.0000 | 0.479 | 12 | -0.00862 | 0.083 | -0.0022 |
| cap3 | T4|improve | 664 | -0.0051 | -0.0051 | -0.0000 | 0.533 | 166 | -0.02051 | 0.078 | -0.0051 |
| cap3 | T4|repair | 40 | -0.0044 | -0.0044 | -0.0000 | 0.450 | 10 | -0.01763 | 0.100 | -0.0037 |

## 4. Sibling returns of the target cells (cap2 T2|improve, cap3 T4|improve and T3|anchor)

Per-call r = the weighted reward the update used; G = a sibling's return over its session (up to 5 charged calls); rtg0 = the j = 0 reward-to-go the estimator contrasts (G, or 0 when the j = 0 reply is invalid). Group = sibling sessions of one prefix draw in one update. S_cell = the adv_scale range the update divided by (rebuilt from adv_scale.json; check columns in 4d).

### cap2 T2|improve: updates 21-44, 9216 sessions, 2304 groups (siblings per group: {4: 2304})

**4a. Zero returns, equal siblings**

| quantity | value |
|---|---|
| sessions with G = 0 | 0.080 |
| sessions with rtg0 = 0 | 0.090 |
| groups of 4 with all four G equal | 0.011 (26 of 2304) |
| groups of 4 with all four rtg0 equal (no contrast) | 0.014 (32 of 2304) |
| groups of >= 2 with all G equal | 0.011 |
| groups of >= 2 with all rtg0 equal | 0.014 |
| decisions with r != 0 that are not charged calls | 0 |

**4b. Between-sibling variance of G: first call vs calls 2-5 (pooled within groups)**

| quantity | value |
|---|---|
| within-group sum of squares of G | 24.9849 |
| share from first call's reward, var(r1) / var(G) | 0.397 |
| share from calls 2-5, var(rest) / var(G) | 1.041 |
| share from 2 cov(r1, rest) / var(G) | -0.438 |
| within-group corr(r1, G) | 0.282 |
| corr(r1, G) over all sessions | 0.545 |

**4c. Reward by call index (charged calls)**

| updates | call | n | mean r (weighted) | mean r_raw | share r > 0 |
|---|---|---|---|---|---|
| 21-26 | 1 | 2304 | 0.01392 | 0.01774 | 0.497 |
| 21-26 | 2 | 2304 | 0.01341 | 0.01720 | 0.472 |
| 21-26 | 3 | 2304 | 0.01414 | 0.01834 | 0.503 |
| 21-26 | 4 | 2304 | 0.01559 | 0.01992 | 0.501 |
| 21-26 | 5 | 2304 | 0.01142 | 0.01535 | 0.495 |
| 21-26 | all | 11520 | 0.01370 | 0.01771 | 0.494 |
| 39-44 | 1 | 2304 | 0.01651 | 0.02002 | 0.496 |
| 39-44 | 2 | 2304 | 0.01574 | 0.01955 | 0.503 |
| 39-44 | 3 | 2304 | 0.01425 | 0.01832 | 0.500 |
| 39-44 | 4 | 2304 | 0.01182 | 0.01585 | 0.496 |
| 39-44 | 5 | 2304 | 0.01109 | 0.01516 | 0.486 |
| 39-44 | all | 11520 | 0.01388 | 0.01778 | 0.496 |

**4d. Within-group range against the cell's adv_scale range S_cell**

S_cell over these updates: 0.2623-0.3606 (first 0.3606, last 0.2647); rebuilt S vs log: max |ref - adv_ref| 6.7e-15, max |div - adv_div/T2|improve| 2.5e-14.

| quantity | value |
|---|---|
| groups (>= 2 siblings) | 2304 |
| groups with zero rtg0 range | 0.014 |
| groups with A_ret range (= 2 x rtg0 range) < 0.1 S_cell | 0.286 |
| groups with rtg0 range < 0.1 S_cell | 0.461 |
| same, among groups with a non-zero range: A_ret range < 0.1 S_cell | 0.276 (of 2272) |
| median A_ret range / S_cell (all groups; non-zero groups) | 0.229; 0.236 |

### cap3 T4|improve: updates 45-47, 672 sessions, 168 groups (siblings per group: {4: 168})

**4a. Zero returns, equal siblings**

| quantity | value |
|---|---|
| sessions with G = 0 | 0.092 |
| sessions with rtg0 = 0 | 0.112 |
| groups of 4 with all four G equal | 0.012 (2 of 168) |
| groups of 4 with all four rtg0 equal (no contrast) | 0.018 (3 of 168) |
| groups of >= 2 with all G equal | 0.012 |
| groups of >= 2 with all rtg0 equal | 0.018 |
| decisions with r != 0 that are not charged calls | 0 |

**4b. Between-sibling variance of G: first call vs calls 2-5 (pooled within groups)**

| quantity | value |
|---|---|
| within-group sum of squares of G | 23.7701 |
| share from first call's reward, var(r1) / var(G) | 0.153 |
| share from calls 2-5, var(rest) / var(G) | 1.031 |
| share from 2 cov(r1, rest) / var(G) | -0.184 |
| within-group corr(r1, G) | 0.156 |
| corr(r1, G) over all sessions | 0.628 |

**4c. Reward by call index (charged calls)**

| updates | call | n | mean r (weighted) | mean r_raw | share r > 0 |
|---|---|---|---|---|---|
| 45-47 | 1 | 672 | 0.07175 | 0.09358 | 0.484 |
| 45-47 | 2 | 671 | 0.06763 | 0.08906 | 0.490 |
| 45-47 | 3 | 668 | 0.04910 | 0.06707 | 0.445 |
| 45-47 | 4 | 665 | 0.04605 | 0.06349 | 0.438 |
| 45-47 | 5 | 661 | 0.04599 | 0.06363 | 0.399 |
| 45-47 | all | 3337 | 0.05616 | 0.07543 | 0.451 |

**4d. Within-group range against the cell's adv_scale range S_cell**

S_cell over these updates: 0.8558-0.8844 (first 0.8844, last 0.8558); rebuilt S vs log: max |ref - adv_ref| 1.1e-16, max |div - adv_div/T4|improve| 0.0e+00.

| quantity | value |
|---|---|
| groups (>= 2 siblings) | 168 |
| groups with zero rtg0 range | 0.018 |
| groups with A_ret range (= 2 x rtg0 range) < 0.1 S_cell | 0.250 |
| groups with rtg0 range < 0.1 S_cell | 0.399 |
| same, among groups with a non-zero range: A_ret range < 0.1 S_cell | 0.236 (of 165) |
| median A_ret range / S_cell (all groups; non-zero groups) | 0.270; 0.273 |

### cap3 T3|anchor: updates 45-47, 480 sessions, 120 groups (siblings per group: {4: 120})

**4a. Zero returns, equal siblings**

| quantity | value |
|---|---|
| sessions with G = 0 | 0.719 |
| sessions with rtg0 = 0 | 0.754 |
| groups of 4 with all four G equal | 0.417 (50 of 120) |
| groups of 4 with all four rtg0 equal (no contrast) | 0.458 (55 of 120) |
| groups of >= 2 with all G equal | 0.417 |
| groups of >= 2 with all rtg0 equal | 0.458 |
| decisions with r != 0 that are not charged calls | 0 |

**4b. Between-sibling variance of G: first call vs calls 2-5 (pooled within groups)**

| quantity | value |
|---|---|
| within-group sum of squares of G | 0.0871179 |
| share from first call's reward, var(r1) / var(G) | 0.037 |
| share from calls 2-5, var(rest) / var(G) | 0.992 |
| share from 2 cov(r1, rest) / var(G) | -0.029 |
| within-group corr(r1, G) | 0.117 |
| corr(r1, G) over all sessions | 0.145 |

**4c. Reward by call index (charged calls)**

| updates | call | n | mean r (weighted) | mean r_raw | share r > 0 |
|---|---|---|---|---|---|
| 45-47 | 1 | 480 | 0.00033 | 0.00033 | 0.025 |
| 45-47 | 2 | 480 | 0.00121 | 0.00123 | 0.058 |
| 45-47 | 3 | 480 | 0.00161 | 0.00167 | 0.058 |
| 45-47 | 4 | 480 | 0.00227 | 0.00240 | 0.104 |
| 45-47 | 5 | 480 | 0.00165 | 0.00178 | 0.133 |
| 45-47 | all | 2400 | 0.00141 | 0.00148 | 0.076 |

**4d. Within-group range against the cell's adv_scale range S_cell**

S_cell over these updates: 0.0961-0.0966 (first 0.0966, last 0.0961); rebuilt S vs log: max |ref - adv_ref| 1.1e-16, max |div - adv_div/T3|anchor| 0.0e+00.

| quantity | value |
|---|---|
| groups (>= 2 siblings) | 120 |
| groups with zero rtg0 range | 0.458 |
| groups with A_ret range (= 2 x rtg0 range) < 0.1 S_cell | 0.608 |
| groups with rtg0 range < 0.1 S_cell | 0.700 |
| same, among groups with a non-zero range: A_ret range < 0.1 S_cell | 0.277 (of 65) |
| median A_ret range / S_cell (all groups; non-zero groups) | 0.032; 0.240 |

