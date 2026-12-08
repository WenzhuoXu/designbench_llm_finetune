# Readout C, mode hzn2

improve groups 66; unit fS = w_c df_c (T4 log); cells under 10 starts marked

## all improve (n 66; families {'T1': 17, 'T2': 17, 'T3': 17, 'T4': 15})

| k | L (se) | L_best (se) | teacher | own |
|---|---|---|---|---|
| 1 | -0.0175 (+0.0420) | -0.1269 (+0.1224) | +0.0783 | +0.0958 |
| 2 | +0.0030 (+0.0232) | -0.1323 (+0.1229) | +0.1396 | +0.1366 |
| 4 | -0.0752 (+0.0763) | -0.2534 (+0.2202) | +0.2099 | +0.2852 |
| 8 | +0.0275 (+0.0419) | -0.0577 (+0.0877) | +0.4776 | +0.4501 |
| 10 | +0.0301 (+0.0634) | -0.0194 (+0.1127) | +0.5456 | +0.5155 |

call 1: teacher {"hit": 0.5, "no_gain": 0.44, "refused": 0.06}; own {"hit": 0.34, "no_gain": 0.59, "refused": 0.08}

- f_start: n 66: mean +1.747, median +1.383, p90 +3.935, min -15.361, max +18.823
- f after 10 calls: n 594: mean +2.450, median +1.648, p90 +4.476, min -15.361, max +42.469
- df_10 all continuations: n 594: mean +0.703, median +0.253, p90 +1.027, min +0.000, max +23.645
- df_10 among movers: n 570: mean +0.733, median +0.268, p90 +1.045, min +0.000, max +23.645
- movers: 570 of 594 continuations; 66 of 66 starts have one

## f_start >= 1 (n 38; families {'T1': 12, 'T2': 1, 'T3': 12, 'T4': 13})

| k | L (se) | L_best (se) | teacher | own |
|---|---|---|---|---|
| 1 | -0.0443 (+0.0721) | -0.1978 (+0.2123) | +0.0582 | +0.1025 |
| 2 | +0.0013 (+0.0374) | -0.1930 (+0.2131) | +0.1337 | +0.1323 |
| 4 | -0.0995 (+0.1290) | -0.3572 (+0.3811) | +0.1658 | +0.2653 |
| 8 | -0.0311 (+0.0343) | -0.1348 (+0.1388) | +0.3884 | +0.4195 |
| 10 | -0.0701 (+0.0675) | -0.1693 (+0.1671) | +0.4087 | +0.4788 |

call 1: teacher {"hit": 0.42, "no_gain": 0.5, "refused": 0.08}; own {"hit": 0.27, "no_gain": 0.62, "refused": 0.11}

- f_start: n 38: mean +3.385, median +2.194, p90 +7.246, min +1.099, max +18.823
- f after 10 calls: n 342: mean +4.049, median +2.437, p90 +7.291, min +1.195, max +42.469
- df_10 all continuations: n 342: mean +0.664, median +0.127, p90 +0.883, min +0.000, max +23.645
- df_10 among movers: n 319: mean +0.712, median +0.156, p90 +0.907, min +0.000, max +23.645
- movers: 319 of 342 continuations; 38 of 38 starts have one

## f_start < 1 (n 28; families {'T1': 5, 'T2': 16, 'T3': 5, 'T4': 2})

| k | L (se) | L_best (se) | teacher | own |
|---|---|---|---|---|
| 1 | +0.0190 (+0.0159) | -0.0307 (+0.0249) | +0.1057 | +0.0867 |
| 2 | +0.0053 (+0.0210) | -0.0501 (+0.0285) | +0.1477 | +0.1424 |
| 4 | -0.0423 (+0.0445) | -0.1126 (+0.0602) | +0.2698 | +0.3121 |
| 8 | +0.1071 (+0.0859) | +0.0469 (+0.0840) | +0.5985 | +0.4915 |
| 10 | +0.1661 (+0.1147) | +0.1841 (+0.1324) | +0.7314 | +0.5653 |

call 1: teacher {"hit": 0.61, "no_gain": 0.36, "refused": 0.04}; own {"hit": 0.43, "no_gain": 0.54, "refused": 0.04}

- f_start: n 28: mean -0.475, median +0.233, p90 +0.804, min -15.361, max +0.875
- f after 10 calls: n 252: mean +0.281, median +0.830, p90 +1.600, min -15.361, max +4.754
- df_10 all continuations: n 252: mean +0.756, median +0.419, p90 +1.301, min +0.000, max +6.652
- df_10 among movers: n 251: mean +0.759, median +0.424, p90 +1.301, min +0.024, max +6.652
- movers: 251 of 252 continuations; 28 of 28 starts have one
