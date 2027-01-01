# fcr1g17 - base27b on held-out T4, seeds [0, 1, 2] paired (seed k with seed k)

Problem file `data/T4.jsonl` (10 problems); paired 10 (problems every arm and base27b have at every seed); missing none; excluded files (failed or seed mismatch) 0; B [40].

Scored against `data/T4.jsonl` (sha256 26ee7d1898394dc86fa6a2054cad927f76acef0d4d17774d97c0c2f0cfa0fb1f): every episode rescored with this file's witnesses_private and objective (dopt.rescore score; T1pub linear), not the run-time footer score. No cell filled in.
- base27b: files 30, footers 30, failed 0, cells used 30
- fcr1g17: files 30, footers 30, failed 0, cells used 30
- pairs used: 30

- fcr1g17: `seeds_ext/meas_fcr1g17_T4/runs/episodes_T4/fcr1_qwen35_9b_g17/*__s{k}.jsonl`
- base27b: `seeds_ext/meas_27b_T4/runs/episodes_T4/base_qwen38/*__s{k}.jsonl`

Record scale (T4 log). (a) = calls before both episodes of the pair are feasible; (b) = calls from then on plus the .3 final term (to (a) when one is never feasible by B). d = a + b, arm - base27b. Definitions in t4pair.py.

## 1. Per seed (mean over problems, se over problems)

| cell (n) | arm | seed | arm S_B | base27b S_B | d (se) W/L | (a) (se) | (b) (se) | both feasible at call 0 | one never feasible |
|---|---|---|---|---|---|---|---|---|---|
| all (10) | fcr1g17 | 0 | 0.685 | 0.791 | -0.106 (0.039) 2/8 | -0.003 (0.004) | -0.103 (0.040) | 5 | 0 |
| all (10) | fcr1g17 | 1 | 0.700 | 0.803 | -0.103 (0.041) 2/8 | -0.005 (0.014) | -0.098 (0.042) | 5 | 0 |
| all (10) | fcr1g17 | 2 | 0.650 | 0.752 | -0.102 (0.034) 1/9 | -0.031 (0.017) | -0.071 (0.023) | 5 | 0 |
| all (10) | fcr1g17 | mean over seeds (se_problems; se_seeds) | 0.678 | 0.782 | -0.104 (0.024; 0.001) 1/9 | -0.013 (0.008; 0.009) | -0.091 (0.023; 0.010) | | |

## 2. Per problem and seed

| problem | seed | base27b S_B | fcr1g17 S_B | fcr1g17 d | fcr1g17 (a) | fcr1g17 (b) | fcr1g17 Fb | first feasible call fcr1g17 / base27b |
|---|---|---|---|---|---|---|---|---|
| T4_board_0018 | 0 | 0.731 | 0.807 | +0.076 | +0.000 | +0.076 | 3 | 3 / 3 |
| T4_board_0018 | 1 | 0.762 | 0.587 | -0.175 | -0.122 | -0.053 | 13 | 13 / 3 |
| T4_board_0018 | 2 | 0.752 | 0.587 | -0.165 | -0.095 | -0.070 | 14 | 14 / 6 |
| T4_board_0018 | mean | 0.749 | 0.661 | -0.088 | -0.072 | -0.016 |  | |
| T4_board_0024 | 0 | 0.779 | 0.656 | -0.123 | +0.017 | -0.141 | 3 | 1 / 3 |
| T4_board_0024 | 1 | 0.784 | 0.669 | -0.115 | +0.000 | -0.115 | 3 | 3 / 3 |
| T4_board_0024 | 2 | 0.636 | 0.579 | -0.057 | +0.009 | -0.067 | 4 | 3 / 4 |
| T4_board_0024 | mean | 0.733 | 0.635 | -0.099 | +0.009 | -0.108 |  | |
| T4_board_0025 | 0 | 0.762 | 0.673 | -0.090 | +0.000 | -0.090 | 0 | 0 / 0 |
| T4_board_0025 | 1 | 0.786 | 0.778 | -0.007 | +0.000 | -0.007 | 0 | 0 / 0 |
| T4_board_0025 | 2 | 0.759 | 0.636 | -0.123 | +0.000 | -0.123 | 0 | 0 / 0 |
| T4_board_0025 | mean | 0.769 | 0.696 | -0.073 | +0.000 | -0.073 |  | |
| T4_board_0031 | 0 | 0.812 | 0.522 | -0.290 | +0.000 | -0.290 | 0 | 0 / 0 |
| T4_board_0031 | 1 | 0.749 | 0.714 | -0.035 | +0.000 | -0.035 | 0 | 0 / 0 |
| T4_board_0031 | 2 | 0.785 | 0.753 | -0.032 | +0.000 | -0.032 | 0 | 0 / 0 |
| T4_board_0031 | mean | 0.782 | 0.663 | -0.119 | +0.000 | -0.119 |  | |
| T4_board_0044 | 0 | 0.841 | 0.698 | -0.143 | +0.000 | -0.143 | 5 | 5 / 5 |
| T4_board_0044 | 1 | 0.744 | 0.790 | +0.045 | +0.052 | -0.007 | 10 | 5 / 10 |
| T4_board_0044 | 2 | 0.790 | 0.652 | -0.138 | -0.059 | -0.079 | 14 | 14 / 10 |
| T4_board_0044 | mean | 0.792 | 0.713 | -0.079 | -0.002 | -0.076 |  | |
| T4_board_0051 | 0 | 0.910 | 0.598 | -0.312 | +0.000 | -0.312 | 0 | 0 / 0 |
| T4_board_0051 | 1 | 0.888 | 0.615 | -0.273 | +0.000 | -0.273 | 0 | 0 / 0 |
| T4_board_0051 | 2 | 0.669 | 0.620 | -0.049 | +0.000 | -0.049 | 0 | 0 / 0 |
| T4_board_0051 | mean | 0.822 | 0.611 | -0.211 | +0.000 | -0.211 |  | |
| T4_board_0057 | 0 | 0.689 | 0.647 | -0.042 | +0.000 | -0.042 | 0 | 0 / 0 |
| T4_board_0057 | 1 | 0.752 | 0.821 | +0.068 | +0.000 | +0.068 | 0 | 0 / 0 |
| T4_board_0057 | 2 | 0.781 | 0.649 | -0.132 | +0.000 | -0.132 | 0 | 0 / 0 |
| T4_board_0057 | mean | 0.741 | 0.705 | -0.035 | +0.000 | -0.035 |  | |
| T4_board_0084 | 0 | 0.915 | 0.843 | -0.072 | -0.030 | -0.042 | 6 | 6 / 4 |
| T4_board_0084 | 1 | 0.938 | 0.858 | -0.080 | -0.014 | -0.066 | 4 | 4 / 3 |
| T4_board_0084 | 2 | 0.914 | 0.806 | -0.108 | -0.014 | -0.094 | 4 | 4 / 3 |
| T4_board_0084 | mean | 0.922 | 0.836 | -0.086 | -0.019 | -0.067 |  | |
| T4_board_0091 | 0 | 0.697 | 0.740 | +0.043 | +0.000 | +0.043 | 0 | 0 / 0 |
| T4_board_0091 | 1 | 0.740 | 0.619 | -0.121 | +0.000 | -0.121 | 0 | 0 / 0 |
| T4_board_0091 | 2 | 0.636 | 0.734 | +0.097 | +0.000 | +0.097 | 0 | 0 / 0 |
| T4_board_0091 | mean | 0.691 | 0.697 | +0.007 | +0.000 | +0.007 |  | |
| T4_board_0108 | 0 | 0.774 | 0.669 | -0.105 | -0.014 | -0.090 | 13 | 13 / 12 |
| T4_board_0108 | 1 | 0.881 | 0.545 | -0.336 | +0.035 | -0.372 | 5 | 1 / 5 |
| T4_board_0108 | 2 | 0.798 | 0.481 | -0.318 | -0.151 | -0.167 | 18 | 18 / 8 |
| T4_board_0108 | mean | 0.818 | 0.565 | -0.253 | -0.043 | -0.210 |  | |
