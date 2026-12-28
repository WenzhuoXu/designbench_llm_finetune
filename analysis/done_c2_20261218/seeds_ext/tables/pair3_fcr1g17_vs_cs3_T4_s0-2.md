# fcr1g17 - cs3 on held-out T4, seeds [0, 1, 2] paired (seed k with seed k)

Problem file `data/T4.jsonl` (10 problems); paired 10 (problems every arm and cs3 have at every seed); missing none; excluded files (failed or seed mismatch) 0; B [40].

Scored against `data/T4.jsonl` (sha256 26ee7d1898394dc86fa6a2054cad927f76acef0d4d17774d97c0c2f0cfa0fb1f): every episode rescored with this file's witnesses_private and objective (dopt.rescore score; T1pub linear), not the run-time footer score. No cell filled in.
- cs3: files 30, footers 30, failed 0, cells used 30
- fcr1g17: files 30, footers 30, failed 0, cells used 30
- pairs used: 30

- fcr1g17: `seeds_ext/meas_fcr1g17_T4/runs/episodes_T4/fcr1_qwen35_9b_g17/*__s{k}.jsonl`
- cs3: `seeds_ext/meas_cs3_T4/runs/sft/episodes_T4/cs3_qwen35_9b/*__s{k}.jsonl`

Record scale (T4 log). (a) = calls before both episodes of the pair are feasible; (b) = calls from then on plus the .3 final term (to (a) when one is never feasible by B). d = a + b, arm - cs3. Definitions in t4pair.py.

## 1. Per seed (mean over problems, se over problems)

| cell (n) | arm | seed | arm S_B | cs3 S_B | d (se) W/L | (a) (se) | (b) (se) | both feasible at call 0 | one never feasible |
|---|---|---|---|---|---|---|---|---|---|
| all (10) | fcr1g17 | 0 | 0.685 | 0.550 | +0.135 (0.066) 8/2 | +0.086 (0.065) | +0.049 (0.026) | 5 | 1 |
| all (10) | fcr1g17 | 1 | 0.700 | 0.619 | +0.081 (0.023) 9/1 | +0.007 (0.021) | +0.074 (0.021) | 5 | 0 |
| all (10) | fcr1g17 | 2 | 0.650 | 0.622 | +0.028 (0.046) 5/5 | +0.022 (0.034) | +0.006 (0.028) | 5 | 0 |
| all (10) | fcr1g17 | mean over seeds (se_problems; se_seeds) | 0.678 | 0.597 | +0.081 (0.023; 0.031) 10/0 | +0.038 (0.029; 0.024) | +0.043 (0.012; 0.020) | | |

## 2. Per problem and seed

| problem | seed | cs3 S_B | fcr1g17 S_B | fcr1g17 d | fcr1g17 (a) | fcr1g17 (b) | fcr1g17 Fb | first feasible call fcr1g17 / cs3 |
|---|---|---|---|---|---|---|---|---|
| T4_board_0018 | 0 | 0.626 | 0.807 | +0.181 | +0.009 | +0.171 | 4 | 3 / 4 |
| T4_board_0018 | 1 | 0.586 | 0.587 | +0.002 | -0.105 | +0.107 | 13 | 13 / 2 |
| T4_board_0018 | 2 | 0.765 | 0.587 | -0.177 | -0.147 | -0.030 | 14 | 14 / 2 |
| T4_board_0018 | mean | 0.659 | 0.661 | +0.002 | -0.081 | +0.083 |  | |
| T4_board_0024 | 0 | 0.562 | 0.656 | +0.094 | +0.046 | +0.048 | 6 | 1 / 6 |
| T4_board_0024 | 1 | 0.655 | 0.669 | +0.013 | +0.000 | +0.013 | 3 | 3 / 3 |
| T4_board_0024 | 2 | 0.663 | 0.579 | -0.085 | +0.047 | -0.132 | 8 | 3 / 8 |
| T4_board_0024 | mean | 0.627 | 0.635 | +0.008 | +0.031 | -0.024 |  | |
| T4_board_0025 | 0 | 0.620 | 0.673 | +0.053 | +0.000 | +0.053 | 0 | 0 / 0 |
| T4_board_0025 | 1 | 0.587 | 0.778 | +0.192 | +0.000 | +0.192 | 0 | 0 / 0 |
| T4_board_0025 | 2 | 0.648 | 0.636 | -0.012 | +0.000 | -0.012 | 0 | 0 / 0 |
| T4_board_0025 | mean | 0.618 | 0.696 | +0.077 | +0.000 | +0.077 |  | |
| T4_board_0031 | 0 | 0.629 | 0.522 | -0.107 | +0.000 | -0.107 | 0 | 0 / 0 |
| T4_board_0031 | 1 | 0.611 | 0.714 | +0.104 | +0.000 | +0.104 | 0 | 0 / 0 |
| T4_board_0031 | 2 | 0.546 | 0.753 | +0.207 | +0.000 | +0.207 | 0 | 0 / 0 |
| T4_board_0031 | mean | 0.595 | 0.663 | +0.068 | +0.000 | +0.068 |  | |
| T4_board_0044 | 0 | 0.509 | 0.698 | +0.188 | +0.063 | +0.126 | 11 | 5 / 11 |
| T4_board_0044 | 1 | 0.724 | 0.790 | +0.066 | +0.031 | +0.034 | 8 | 5 / 8 |
| T4_board_0044 | 2 | 0.364 | 0.652 | +0.287 | +0.273 | +0.014 | 34 | 14 / 34 |
| T4_board_0044 | mean | 0.533 | 0.713 | +0.180 | +0.122 | +0.058 |  | |
| T4_board_0051 | 0 | 0.566 | 0.598 | +0.033 | +0.000 | +0.033 | 0 | 0 / 0 |
| T4_board_0051 | 1 | 0.554 | 0.615 | +0.061 | +0.000 | +0.061 | 0 | 0 / 0 |
| T4_board_0051 | 2 | 0.588 | 0.620 | +0.032 | +0.000 | +0.032 | 0 | 0 / 0 |
| T4_board_0051 | mean | 0.569 | 0.611 | +0.042 | +0.000 | +0.042 |  | |
| T4_board_0057 | 0 | 0.671 | 0.647 | -0.024 | +0.000 | -0.024 | 0 | 0 / 0 |
| T4_board_0057 | 1 | 0.653 | 0.821 | +0.168 | +0.000 | +0.168 | 0 | 0 / 0 |
| T4_board_0057 | 2 | 0.651 | 0.649 | -0.002 | +0.000 | -0.002 | 0 | 0 / 0 |
| T4_board_0057 | mean | 0.658 | 0.705 | +0.047 | +0.000 | +0.047 |  | |
| T4_board_0084 | 0 | 0.716 | 0.843 | +0.127 | +0.074 | +0.053 | 11 | 6 / 11 |
| T4_board_0084 | 1 | 0.870 | 0.858 | -0.012 | -0.024 | +0.012 | 4 | 4 / 2 |
| T4_board_0084 | 2 | 0.690 | 0.806 | +0.117 | +0.101 | +0.015 | 13 | 4 / 13 |
| T4_board_0084 | mean | 0.758 | 0.836 | +0.077 | +0.051 | +0.027 |  | |
| T4_board_0091 | 0 | 0.601 | 0.740 | +0.139 | +0.000 | +0.139 | 0 | 0 / 0 |
| T4_board_0091 | 1 | 0.570 | 0.619 | +0.049 | +0.000 | +0.049 | 0 | 0 / 0 |
| T4_board_0091 | 2 | 0.694 | 0.734 | +0.039 | +0.000 | +0.039 | 0 | 0 / 0 |
| T4_board_0091 | mean | 0.622 | 0.697 | +0.076 | +0.000 | +0.076 |  | |
| T4_board_0108 | 0 | 0.000 | 0.669 | +0.669 | +0.669 | +0.000 | 41 | 13 / None |
| T4_board_0108 | 1 | 0.378 | 0.545 | +0.167 | +0.164 | +0.003 | 19 | 1 / 19 |
| T4_board_0108 | 2 | 0.607 | 0.481 | -0.126 | -0.053 | -0.074 | 18 | 18 / 14 |
| T4_board_0108 | mean | 0.328 | 0.565 | +0.237 | +0.260 | -0.023 |  | |
