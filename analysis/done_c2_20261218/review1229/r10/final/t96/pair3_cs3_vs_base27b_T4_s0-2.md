# cs3 - base27b on held-out T4, seeds [0, 1, 2] paired (seed k with seed k)

Problem file `data/T4.jsonl` (10 problems); paired 10 (problems every arm and base27b have at every seed); missing none; excluded files (failed or seed mismatch) 0; B [40].

Scored against `data/T4.jsonl` (sha256 26ee7d1898394dc86fa6a2054cad927f76acef0d4d17774d97c0c2f0cfa0fb1f): every episode rescored with this file's witnesses_private and objective (dopt.rescore score; T1pub linear), not the run-time footer score. No cell filled in.
- base27b: files 30, footers 30, failed 0, cells used 30
- cs3: files 30, footers 30, failed 0, cells used 30
- pairs used: 30

- cs3: `seeds_ext/meas_cs3_T4/runs/sft/episodes_T4/cs3_qwen35_9b/*__s{k}.jsonl`
- base27b: `seeds_ext/meas_27b_T4/runs/episodes_T4/base_qwen38/*__s{k}.jsonl`

Record scale (T4 log). (a) = calls before both episodes of the pair are feasible; (b) = calls from then on plus the .3 final term (to (a) when one is never feasible by B). d = a + b, arm - base27b. Definitions in t4pair.py.

## 1. Per seed (mean over problems, se over problems)

| cell (n) | arm | seed | arm S_B | base27b S_B | d (se) W/L | (a) (se) | (b) (se) | both feasible at call 0 | one never feasible |
|---|---|---|---|---|---|---|---|---|---|
| all (10) | cs3 | 0 | 0.550 | 0.791 | -0.241 (0.067) 0/10 | -0.102 (0.076) | -0.139 (0.033) | 5 | 1 |
| all (10) | cs3 | 1 | 0.619 | 0.803 | -0.184 (0.044) 0/10 | -0.016 (0.022) | -0.167 (0.028) | 5 | 0 |
| all (10) | cs3 | 2 | 0.622 | 0.752 | -0.130 (0.047) 3/7 | -0.062 (0.040) | -0.068 (0.028) | 5 | 0 |
| all (10) | cs3 | mean over seeds (se_problems; se_seeds) | 0.597 | 0.782 | -0.185 (0.040; 0.032) 0/10 | -0.060 (0.037; 0.025) | -0.125 (0.018; 0.030) | | |

## 2. Per problem and seed

| problem | seed | base27b S_B | cs3 S_B | cs3 d | cs3 (a) | cs3 (b) | cs3 Fb | first feasible call cs3 / base27b |
|---|---|---|---|---|---|---|---|---|
| T4_board_0018 | 0 | 0.731 | 0.626 | -0.105 | -0.010 | -0.094 | 4 | 4 / 3 |
| T4_board_0018 | 1 | 0.762 | 0.586 | -0.177 | +0.009 | -0.186 | 3 | 2 / 3 |
| T4_board_0018 | 2 | 0.752 | 0.765 | +0.012 | +0.043 | -0.031 | 6 | 2 / 6 |
| T4_board_0018 | mean | 0.749 | 0.659 | -0.090 | +0.014 | -0.104 |  | |
| T4_board_0024 | 0 | 0.779 | 0.562 | -0.217 | -0.032 | -0.185 | 6 | 6 / 3 |
| T4_board_0024 | 1 | 0.784 | 0.655 | -0.129 | +0.000 | -0.129 | 3 | 3 / 3 |
| T4_board_0024 | 2 | 0.636 | 0.663 | +0.027 | -0.039 | +0.066 | 8 | 8 / 4 |
| T4_board_0024 | mean | 0.733 | 0.627 | -0.106 | -0.024 | -0.083 |  | |
| T4_board_0025 | 0 | 0.762 | 0.620 | -0.142 | +0.000 | -0.142 | 0 | 0 / 0 |
| T4_board_0025 | 1 | 0.786 | 0.587 | -0.199 | +0.000 | -0.199 | 0 | 0 / 0 |
| T4_board_0025 | 2 | 0.759 | 0.648 | -0.111 | +0.000 | -0.111 | 0 | 0 / 0 |
| T4_board_0025 | mean | 0.769 | 0.618 | -0.151 | +0.000 | -0.151 |  | |
| T4_board_0031 | 0 | 0.812 | 0.629 | -0.182 | +0.000 | -0.182 | 0 | 0 / 0 |
| T4_board_0031 | 1 | 0.749 | 0.611 | -0.139 | +0.000 | -0.139 | 0 | 0 / 0 |
| T4_board_0031 | 2 | 0.785 | 0.546 | -0.239 | +0.000 | -0.239 | 0 | 0 / 0 |
| T4_board_0031 | mean | 0.782 | 0.595 | -0.186 | +0.000 | -0.186 |  | |
| T4_board_0044 | 0 | 0.841 | 0.509 | -0.332 | -0.088 | -0.243 | 11 | 11 / 5 |
| T4_board_0044 | 1 | 0.744 | 0.724 | -0.020 | +0.028 | -0.048 | 10 | 8 / 10 |
| T4_board_0044 | 2 | 0.790 | 0.364 | -0.426 | -0.386 | -0.040 | 34 | 34 / 10 |
| T4_board_0044 | mean | 0.792 | 0.533 | -0.259 | -0.149 | -0.110 |  | |
| T4_board_0051 | 0 | 0.910 | 0.566 | -0.345 | +0.000 | -0.345 | 0 | 0 / 0 |
| T4_board_0051 | 1 | 0.888 | 0.554 | -0.334 | +0.000 | -0.334 | 0 | 0 / 0 |
| T4_board_0051 | 2 | 0.669 | 0.588 | -0.081 | +0.000 | -0.081 | 0 | 0 / 0 |
| T4_board_0051 | mean | 0.822 | 0.569 | -0.253 | +0.000 | -0.253 |  | |
| T4_board_0057 | 0 | 0.689 | 0.671 | -0.018 | +0.000 | -0.018 | 0 | 0 / 0 |
| T4_board_0057 | 1 | 0.752 | 0.653 | -0.099 | +0.000 | -0.099 | 0 | 0 / 0 |
| T4_board_0057 | 2 | 0.781 | 0.651 | -0.130 | +0.000 | -0.130 | 0 | 0 / 0 |
| T4_board_0057 | mean | 0.741 | 0.658 | -0.083 | +0.000 | -0.083 |  | |
| T4_board_0084 | 0 | 0.915 | 0.716 | -0.199 | -0.113 | -0.086 | 11 | 11 / 4 |
| T4_board_0084 | 1 | 0.938 | 0.870 | -0.068 | +0.012 | -0.080 | 3 | 2 / 3 |
| T4_board_0084 | 2 | 0.914 | 0.690 | -0.224 | -0.154 | -0.070 | 13 | 13 / 3 |
| T4_board_0084 | mean | 0.922 | 0.758 | -0.164 | -0.085 | -0.078 |  | |
| T4_board_0091 | 0 | 0.697 | 0.601 | -0.096 | +0.000 | -0.096 | 0 | 0 / 0 |
| T4_board_0091 | 1 | 0.740 | 0.570 | -0.169 | +0.000 | -0.169 | 0 | 0 / 0 |
| T4_board_0091 | 2 | 0.636 | 0.694 | +0.058 | +0.000 | +0.058 | 0 | 0 / 0 |
| T4_board_0091 | mean | 0.691 | 0.622 | -0.069 | +0.000 | -0.069 |  | |
| T4_board_0108 | 0 | 0.774 | 0.000 | -0.774 | -0.774 | +0.000 | 41 | None / 12 |
| T4_board_0108 | 1 | 0.881 | 0.378 | -0.503 | -0.213 | -0.291 | 19 | 19 / 5 |
| T4_board_0108 | 2 | 0.798 | 0.607 | -0.191 | -0.090 | -0.102 | 14 | 14 / 8 |
| T4_board_0108 | mean | 0.818 | 0.328 | -0.489 | -0.359 | -0.131 |  | |
