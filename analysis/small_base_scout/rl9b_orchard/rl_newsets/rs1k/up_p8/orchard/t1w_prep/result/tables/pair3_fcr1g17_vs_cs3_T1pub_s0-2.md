# fcr1g17 - cs3 on held-out T1pub, seeds 0-2 paired (seed k with seed k)

Problem file `/project/community/wxu2/dopt_b1_9b/rs1_prep/heldout/T1pub.jsonl` (4 problems); paired 4 (problems every arm and cs3 have at every seed); missing none; excluded files (failed or seed mismatch) 0; B [40].

- fcr1g17: `/project/community/wxu2/dopt_b1_9b/t1pubw_eval/meas_fcr1g17/runs/sft/episodes_T1pub/fcr1_qwen35_9b_g17/*__s{k}.jsonl`
- cs3: `/project/community/wxu2/dopt_b1_9b/t1pubw_eval/meas_cs3/runs/sft/episodes_T1pub/cs3_qwen35_9b/*__s{k}.jsonl`

Record scale (T1pub linear). (a) = calls before both episodes of the pair are feasible; (b) = calls from then on plus the .3 final term (to (a) when one is never feasible by B). d = a + b, arm - cs3. Definitions in t4pair.py.

## 1. Per seed (mean over problems, se over problems)

| cell (n) | arm | seed | arm S_B | cs3 S_B | d (se) W/L | (a) (se) | (b) (se) | both feasible at call 0 | one never feasible |
|---|---|---|---|---|---|---|---|---|---|
| all (4) | fcr1g17 | 0 | 0.472 | 0.349 | +0.123 (0.072) 3/1 | +0.105 (0.067) | +0.018 (0.034) | 0 | 1 |
| all (4) | fcr1g17 | 1 | 0.421 | 0.268 | +0.152 (0.130) 2/1 | +0.149 (0.128) | +0.003 (0.012) | 0 | 2 |
| all (4) | fcr1g17 | 2 | 0.338 | 0.380 | -0.042 (0.156) 1/2 | -0.058 (0.107) | +0.016 (0.051) | 0 | 1 |
| all (4) | fcr1g17 | mean over seeds (se_problems; se_seeds) | 0.410 | 0.333 | +0.078 (0.065; 0.061) 3/1 | +0.065 (0.047; 0.063) | +0.013 (0.031; 0.005) | | |

## 2. Per problem and seed

| problem | seed | cs3 S_B | fcr1g17 S_B | fcr1g17 d | fcr1g17 (a) | fcr1g17 (b) | fcr1g17 Fb | first feasible call fcr1g17 / cs3 |
|---|---|---|---|---|---|---|---|---|
| T1pub_Fan_SMC | 0 | 0.477 | 0.472 | -0.005 | +0.000 | -0.005 | 5 | 5 / 5 |
| T1pub_Fan_SMC | 1 | 0.427 | 0.369 | -0.058 | -0.036 | -0.022 | 16 | 16 / 12 |
| T1pub_Fan_SMC | 2 | 0.443 | 0.259 | -0.184 | -0.185 | +0.002 | 29 | 29 / 8 |
| T1pub_Fan_SMC | mean | 0.449 | 0.367 | -0.082 | -0.074 | -0.008 |  | |
| T1pub_Peng_ACBC | 0 | 0.354 | 0.371 | +0.018 | +0.056 | -0.038 | 25 | 19 / 25 |
| T1pub_Peng_ACBC | 1 | 0.000 | 0.520 | +0.520 | +0.520 | +0.000 | 41 | 13 / None |
| T1pub_Peng_ACBC | 2 | 0.571 | 0.213 | -0.357 | -0.265 | -0.092 | 35 | 35 / 13 |
| T1pub_Peng_ACBC | mean | 0.308 | 0.368 | +0.060 | +0.103 | -0.043 |  | |
| T1pub_Peng_IAC | 0 | 0.565 | 0.744 | +0.179 | +0.062 | +0.117 | 14 | 9 / 14 |
| T1pub_Peng_IAC | 1 | 0.647 | 0.794 | +0.147 | +0.113 | +0.035 | 16 | 7 / 16 |
| T1pub_Peng_IAC | 2 | 0.507 | 0.879 | +0.372 | +0.217 | +0.155 | 19 | 5 / 19 |
| T1pub_Peng_IAC | mean | 0.573 | 0.806 | +0.233 | +0.131 | +0.102 |  | |
| T1pub_Sau_CFCC | 0 | 0.000 | 0.301 | +0.301 | +0.301 | +0.000 | 41 | 38 / None |
| T1pub_Sau_CFCC | 1 | 0.000 | 0.000 | +0.000 | +0.000 | +0.000 | 41 | None / None |
| T1pub_Sau_CFCC | 2 | 0.000 | 0.000 | +0.000 | +0.000 | +0.000 | 41 | None / None |
| T1pub_Sau_CFCC | mean | 0.000 | 0.100 | +0.100 | +0.100 | +0.000 |  | |

## 3. Each line alone, seeds 0-2 (S_B recomputed from the stored episodes; form of the raw table of BASELINES_C2.md)

| line | family | n | S_B | SE problems | SE seeds | feasible at B | T1pub_Fan_SMC | T1pub_Peng_ACBC | T1pub_Peng_IAC | T1pub_Sau_CFCC |
|---|---|---|---|---|---|---|---|---|---|---|
| fcr1g17 | T1pub | 12 | 0.410 | 0.146 | 0.039 | 10/12 (0.83) | 3/3 | 3/3 | 3/3 | 1/3 |
| cs3 | T1pub | 12 | 0.333 | 0.123 | 0.033 | 8/12 (0.67) | 3/3 | 2/3 | 3/3 | 0/3 |
