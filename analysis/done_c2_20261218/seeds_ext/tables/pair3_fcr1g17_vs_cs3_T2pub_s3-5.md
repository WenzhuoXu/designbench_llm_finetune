# fcr1g17 - cs3 on held-out T2pub, seeds [3, 4, 5] paired (seed k with seed k)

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
| all (10) | fcr1g17 | 3 | 0.701 | 0.698 | +0.004 (0.040) 6/4 | +0.000 (0.000) | +0.004 (0.040) | 9 | 0 |
| all (10) | fcr1g17 | 4 | 0.672 | 0.708 | -0.036 (0.035) 4/6 | +0.000 (0.000) | -0.036 (0.035) | 9 | 0 |
| all (10) | fcr1g17 | 5 | 0.754 | 0.709 | +0.045 (0.025) 7/3 | +0.000 (0.000) | +0.045 (0.025) | 9 | 0 |
| all (10) | fcr1g17 | mean over seeds (se_problems; se_seeds) | 0.709 | 0.705 | +0.004 (0.024; 0.023) 4/6 | +0.000 (0.000; 0.000) | +0.004 (0.024; 0.023) | | |

## 2. Per problem and seed

| problem | seed | cs3 S_B | fcr1g17 S_B | fcr1g17 d | fcr1g17 (a) | fcr1g17 (b) | fcr1g17 Fb | first feasible call fcr1g17 / cs3 |
|---|---|---|---|---|---|---|---|---|
| T2pub_03 | 3 | 0.813 | 0.842 | +0.028 | +0.000 | +0.028 | 0 | 0 / 0 |
| T2pub_03 | 4 | 0.788 | 0.744 | -0.044 | +0.000 | -0.044 | 0 | 0 / 0 |
| T2pub_03 | 5 | 0.741 | 0.865 | +0.124 | +0.000 | +0.124 | 0 | 0 / 0 |
| T2pub_03 | mean | 0.781 | 0.817 | +0.036 | +0.000 | +0.036 |  | |
| T2pub_09 | 3 | 0.764 | 0.744 | -0.020 | +0.000 | -0.020 | 0 | 0 / 0 |
| T2pub_09 | 4 | 0.778 | 0.831 | +0.053 | +0.000 | +0.053 | 0 | 0 / 0 |
| T2pub_09 | 5 | 0.770 | 0.732 | -0.038 | +0.000 | -0.038 | 0 | 0 / 0 |
| T2pub_09 | mean | 0.771 | 0.769 | -0.001 | +0.000 | -0.001 |  | |
| T2pub_15 | 3 | 0.725 | 0.771 | +0.046 | +0.000 | +0.046 | 1 | 1 / 1 |
| T2pub_15 | 4 | 0.594 | 0.500 | -0.094 | +0.000 | -0.094 | 1 | 1 / 1 |
| T2pub_15 | 5 | 0.809 | 0.925 | +0.115 | +0.000 | +0.115 | 1 | 1 / 1 |
| T2pub_15 | mean | 0.710 | 0.732 | +0.022 | +0.000 | +0.022 |  | |
| T2pub_21 | 3 | 0.724 | 0.535 | -0.189 | +0.000 | -0.189 | 0 | 0 / 0 |
| T2pub_21 | 4 | 0.795 | 0.709 | -0.087 | +0.000 | -0.087 | 0 | 0 / 0 |
| T2pub_21 | 5 | 0.681 | 0.767 | +0.086 | +0.000 | +0.086 | 0 | 0 / 0 |
| T2pub_21 | mean | 0.733 | 0.670 | -0.063 | +0.000 | -0.063 |  | |
| T2pub_27 | 3 | 0.712 | 0.651 | -0.062 | +0.000 | -0.062 | 0 | 0 / 0 |
| T2pub_27 | 4 | 0.771 | 0.656 | -0.115 | +0.000 | -0.115 | 0 | 0 / 0 |
| T2pub_27 | 5 | 0.709 | 0.734 | +0.025 | +0.000 | +0.025 | 0 | 0 / 0 |
| T2pub_27 | mean | 0.731 | 0.680 | -0.051 | +0.000 | -0.051 |  | |
| T2pub_33 | 3 | 0.500 | 0.653 | +0.153 | +0.000 | +0.153 | 0 | 0 / 0 |
| T2pub_33 | 4 | 0.614 | 0.682 | +0.068 | +0.000 | +0.068 | 0 | 0 / 0 |
| T2pub_33 | 5 | 0.588 | 0.697 | +0.108 | +0.000 | +0.108 | 0 | 0 / 0 |
| T2pub_33 | mean | 0.567 | 0.677 | +0.110 | +0.000 | +0.110 |  | |
| T2pub_39 | 3 | 0.772 | 0.578 | -0.194 | +0.000 | -0.194 | 0 | 0 / 0 |
| T2pub_39 | 4 | 0.611 | 0.653 | +0.042 | +0.000 | +0.042 | 0 | 0 / 0 |
| T2pub_39 | 5 | 0.686 | 0.742 | +0.056 | +0.000 | +0.056 | 0 | 0 / 0 |
| T2pub_39 | mean | 0.690 | 0.658 | -0.032 | +0.000 | -0.032 |  | |
| T2pub_45 | 3 | 0.601 | 0.773 | +0.172 | +0.000 | +0.172 | 0 | 0 / 0 |
| T2pub_45 | 4 | 0.586 | 0.694 | +0.108 | +0.000 | +0.108 | 0 | 0 / 0 |
| T2pub_45 | 5 | 0.578 | 0.689 | +0.112 | +0.000 | +0.112 | 0 | 0 / 0 |
| T2pub_45 | mean | 0.588 | 0.719 | +0.131 | +0.000 | +0.131 |  | |
| T2pub_51 | 3 | 0.663 | 0.758 | +0.095 | +0.000 | +0.095 | 0 | 0 / 0 |
| T2pub_51 | 4 | 0.780 | 0.753 | -0.027 | +0.000 | -0.027 | 0 | 0 / 0 |
| T2pub_51 | 5 | 0.797 | 0.726 | -0.071 | +0.000 | -0.071 | 0 | 0 / 0 |
| T2pub_51 | mean | 0.747 | 0.746 | -0.001 | +0.000 | -0.001 |  | |
| T2pub_57 | 3 | 0.706 | 0.710 | +0.004 | +0.000 | +0.004 | 0 | 0 / 0 |
| T2pub_57 | 4 | 0.764 | 0.500 | -0.264 | +0.000 | -0.264 | 0 | 0 / 0 |
| T2pub_57 | 5 | 0.734 | 0.663 | -0.071 | +0.000 | -0.071 | 0 | 0 / 0 |
| T2pub_57 | mean | 0.734 | 0.624 | -0.110 | +0.000 | -0.110 |  | |
