# fcr1g17 - cs3 on held-out T2pub, seeds [0, 1, 2] paired (seed k with seed k)

Problem file `data/T2pub.jsonl` (10 problems); paired 10 (problems every arm and cs3 have at every seed); missing none; excluded files (failed or seed mismatch) 0; B [40].

Scored against `data/T2pub.jsonl` (sha256 46b3048a21b17da90d8769dcd9df89afd29974dcbc16b1961d45a347b2fd5c95): every episode rescored with this file's witnesses_private and objective (dopt.rescore score; T1pub linear), not the run-time footer score. No cell filled in.
- cs3: files 30, footers 30, failed 0, cells used 30
- fcr1g17: files 30, footers 30, failed 0, cells used 30
- pairs used: 30

- fcr1g17: `seeds_ext/meas_fcr1g17_T2pub/runs/episodes_T2pub/fcr1_qwen35_9b_g17/*__s{k}.jsonl`
- cs3: `seeds_ext/meas_cs3_T2pub/runs/sft/episodes_T2pub/cs3_qwen35_9b/*__s{k}.jsonl`

Record scale (T2pub linear). (a) = calls before both episodes of the pair are feasible; (b) = calls from then on plus the .3 final term (to (a) when one is never feasible by B). d = a + b, arm - cs3. Definitions in t4pair.py.

## 1. Per seed (mean over problems, se over problems)

| cell (n) | arm | seed | arm S_B | cs3 S_B | d (se) W/L | (a) (se) | (b) (se) | both feasible at call 0 | one never feasible |
|---|---|---|---|---|---|---|---|---|---|
| all (10) | fcr1g17 | 0 | 0.731 | 0.686 | +0.045 (0.037) 5/5 | +0.001 (0.001) | +0.044 (0.037) | 9 | 0 |
| all (10) | fcr1g17 | 1 | 0.769 | 0.708 | +0.062 (0.040) 8/2 | +0.000 (0.000) | +0.062 (0.040) | 9 | 0 |
| all (10) | fcr1g17 | 2 | 0.757 | 0.690 | +0.067 (0.022) 9/1 | +0.001 (0.001) | +0.066 (0.022) | 9 | 0 |
| all (10) | fcr1g17 | mean over seeds (se_problems; se_seeds) | 0.752 | 0.694 | +0.058 (0.027; 0.007) 7/3 | +0.001 (0.001; 0.000) | +0.057 (0.027; 0.007) | | |

## 2. Per problem and seed

| problem | seed | cs3 S_B | fcr1g17 S_B | fcr1g17 d | fcr1g17 (a) | fcr1g17 (b) | fcr1g17 Fb | first feasible call fcr1g17 / cs3 |
|---|---|---|---|---|---|---|---|---|
| T2pub_03 | 0 | 0.551 | 0.760 | +0.209 | +0.000 | +0.209 | 0 | 0 / 0 |
| T2pub_03 | 1 | 0.715 | 0.747 | +0.033 | +0.000 | +0.033 | 0 | 0 / 0 |
| T2pub_03 | 2 | 0.612 | 0.797 | +0.185 | +0.000 | +0.185 | 0 | 0 / 0 |
| T2pub_03 | mean | 0.626 | 0.768 | +0.142 | +0.000 | +0.142 |  | |
| T2pub_09 | 0 | 0.605 | 0.848 | +0.243 | +0.000 | +0.243 | 0 | 0 / 0 |
| T2pub_09 | 1 | 0.601 | 0.851 | +0.250 | +0.000 | +0.250 | 0 | 0 / 0 |
| T2pub_09 | 2 | 0.798 | 0.859 | +0.061 | +0.000 | +0.061 | 0 | 0 / 0 |
| T2pub_09 | mean | 0.668 | 0.852 | +0.185 | +0.000 | +0.185 |  | |
| T2pub_15 | 0 | 0.702 | 0.840 | +0.139 | +0.009 | +0.130 | 2 | 1 / 2 |
| T2pub_15 | 1 | 0.709 | 0.905 | +0.196 | +0.000 | +0.196 | 1 | 1 / 1 |
| T2pub_15 | 2 | 0.626 | 0.759 | +0.133 | +0.009 | +0.124 | 2 | 1 / 2 |
| T2pub_15 | mean | 0.679 | 0.835 | +0.156 | +0.006 | +0.150 |  | |
| T2pub_21 | 0 | 0.794 | 0.876 | +0.082 | +0.000 | +0.082 | 0 | 0 / 0 |
| T2pub_21 | 1 | 0.707 | 0.832 | +0.125 | +0.000 | +0.125 | 0 | 0 / 0 |
| T2pub_21 | 2 | 0.782 | 0.890 | +0.108 | +0.000 | +0.108 | 0 | 0 / 0 |
| T2pub_21 | mean | 0.761 | 0.866 | +0.105 | +0.000 | +0.105 |  | |
| T2pub_27 | 0 | 0.692 | 0.630 | -0.062 | +0.000 | -0.062 | 0 | 0 / 0 |
| T2pub_27 | 1 | 0.723 | 0.808 | +0.085 | +0.000 | +0.085 | 0 | 0 / 0 |
| T2pub_27 | 2 | 0.750 | 0.773 | +0.023 | +0.000 | +0.023 | 0 | 0 / 0 |
| T2pub_27 | mean | 0.722 | 0.737 | +0.015 | +0.000 | +0.015 |  | |
| T2pub_33 | 0 | 0.683 | 0.672 | -0.011 | +0.000 | -0.011 | 0 | 0 / 0 |
| T2pub_33 | 1 | 0.656 | 0.696 | +0.040 | +0.000 | +0.040 | 0 | 0 / 0 |
| T2pub_33 | 2 | 0.605 | 0.713 | +0.108 | +0.000 | +0.108 | 0 | 0 / 0 |
| T2pub_33 | mean | 0.648 | 0.694 | +0.045 | +0.000 | +0.045 |  | |
| T2pub_39 | 0 | 0.691 | 0.619 | -0.072 | +0.000 | -0.072 | 0 | 0 / 0 |
| T2pub_39 | 1 | 0.683 | 0.794 | +0.111 | +0.000 | +0.111 | 0 | 0 / 0 |
| T2pub_39 | 2 | 0.759 | 0.689 | -0.070 | +0.000 | -0.070 | 0 | 0 / 0 |
| T2pub_39 | mean | 0.711 | 0.701 | -0.010 | +0.000 | -0.010 |  | |
| T2pub_45 | 0 | 0.723 | 0.758 | +0.035 | +0.000 | +0.035 | 0 | 0 / 0 |
| T2pub_45 | 1 | 0.699 | 0.742 | +0.043 | +0.000 | +0.043 | 0 | 0 / 0 |
| T2pub_45 | 2 | 0.658 | 0.692 | +0.034 | +0.000 | +0.034 | 0 | 0 / 0 |
| T2pub_45 | mean | 0.694 | 0.731 | +0.037 | +0.000 | +0.037 |  | |
| T2pub_51 | 0 | 0.626 | 0.543 | -0.084 | +0.000 | -0.084 | 0 | 0 / 0 |
| T2pub_51 | 1 | 0.831 | 0.637 | -0.193 | +0.000 | -0.193 | 0 | 0 / 0 |
| T2pub_51 | 2 | 0.688 | 0.714 | +0.027 | +0.000 | +0.027 | 0 | 0 / 0 |
| T2pub_51 | mean | 0.715 | 0.631 | -0.083 | +0.000 | -0.083 |  | |
| T2pub_57 | 0 | 0.793 | 0.765 | -0.028 | +0.000 | -0.028 | 0 | 0 / 0 |
| T2pub_57 | 1 | 0.753 | 0.682 | -0.071 | +0.000 | -0.071 | 0 | 0 / 0 |
| T2pub_57 | 2 | 0.620 | 0.679 | +0.059 | +0.000 | +0.059 | 0 | 0 / 0 |
| T2pub_57 | mean | 0.722 | 0.709 | -0.013 | +0.000 | -0.013 |  | |
