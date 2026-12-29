# tlc17b - fcr1g17 on held-out T1pub, seeds 0-2 paired (seed k with seed k)

Problem file `/project/community/wxu2/dopt_b1_9b/rs1_prep/heldout/T1pub.jsonl` (4 problems); paired 4 (problems every arm and fcr1g17 have at every seed); missing none; excluded files (failed or seed mismatch) 0; B [40].

- tlc17b: `/project/community/wxu2/dopt_b1_9b/t1pubw_eval/meas_tlc17b/runs/sft/episodes_T1pub/tlc17b_qwen35_9b_g112/*__s{k}.jsonl`
- fcr1g17: `/project/community/wxu2/dopt_b1_9b/t1pubw_eval/meas_fcr1g17/runs/sft/episodes_T1pub/fcr1_qwen35_9b_g17/*__s{k}.jsonl`

Record scale (T1pub linear). (a) = calls before both episodes of the pair are feasible; (b) = calls from then on plus the .3 final term (to (a) when one is never feasible by B). d = a + b, arm - fcr1g17. Definitions in t4pair.py.

## 1. Per seed (mean over problems, se over problems)

| cell (n) | arm | seed | arm S_B | fcr1g17 S_B | d (se) W/L | (a) (se) | (b) (se) | both feasible at call 0 | one never feasible |
|---|---|---|---|---|---|---|---|---|---|
| all (4) | tlc17b | 0 | 0.403 | 0.472 | -0.069 (0.094) 1/3 | -0.096 (0.086) | +0.027 (0.013) | 0 | 1 |
| all (4) | tlc17b | 1 | 0.389 | 0.421 | -0.032 (0.055) 1/2 | +0.004 (0.047) | -0.036 (0.027) | 0 | 1 |
| all (4) | tlc17b | 2 | 0.408 | 0.338 | +0.070 (0.088) 2/1 | +0.062 (0.091) | +0.008 (0.004) | 0 | 1 |
| all (4) | tlc17b | mean over seeds (se_problems; se_seeds) | 0.400 | 0.410 | -0.010 (0.063; 0.042) 2/2 | -0.010 (0.067; 0.046) | -0.000 (0.006; 0.019) | | |

## 2. Per problem and seed

| problem | seed | fcr1g17 S_B | tlc17b S_B | tlc17b d | tlc17b (a) | tlc17b (b) | tlc17b Fb | first feasible call tlc17b / fcr1g17 |
|---|---|---|---|---|---|---|---|---|
| T1pub_Fan_SMC | 0 | 0.472 | 0.449 | -0.024 | -0.035 | +0.012 | 9 | 9 / 5 |
| T1pub_Fan_SMC | 1 | 0.369 | 0.465 | +0.096 | +0.088 | +0.008 | 16 | 6 / 16 |
| T1pub_Fan_SMC | 2 | 0.259 | 0.396 | +0.137 | +0.133 | +0.004 | 29 | 14 / 29 |
| T1pub_Fan_SMC | mean | 0.367 | 0.437 | +0.070 | +0.062 | +0.008 |  | |
| T1pub_Peng_ACBC | 0 | 0.371 | 0.524 | +0.152 | +0.102 | +0.050 | 19 | 9 / 19 |
| T1pub_Peng_ACBC | 1 | 0.520 | 0.465 | -0.056 | +0.054 | -0.109 | 13 | 7 / 13 |
| T1pub_Peng_ACBC | 2 | 0.213 | 0.489 | +0.275 | +0.270 | +0.005 | 35 | 6 / 35 |
| T1pub_Peng_ACBC | mean | 0.368 | 0.492 | +0.124 | +0.142 | -0.018 |  | |
| T1pub_Peng_IAC | 0 | 0.744 | 0.640 | -0.103 | -0.151 | +0.047 | 21 | 21 / 9 |
| T1pub_Peng_IAC | 1 | 0.794 | 0.626 | -0.168 | -0.125 | -0.043 | 17 | 17 / 7 |
| T1pub_Peng_IAC | 2 | 0.879 | 0.746 | -0.133 | -0.153 | +0.020 | 15 | 15 / 5 |
| T1pub_Peng_IAC | mean | 0.806 | 0.671 | -0.135 | -0.143 | +0.008 |  | |
| T1pub_Sau_CFCC | 0 | 0.301 | 0.000 | -0.301 | -0.301 | +0.000 | 41 | None / 38 |
| T1pub_Sau_CFCC | 1 | 0.000 | 0.000 | +0.000 | +0.000 | +0.000 | 41 | None / None |
| T1pub_Sau_CFCC | 2 | 0.000 | 0.000 | +0.000 | +0.000 | +0.000 | 41 | None / None |
| T1pub_Sau_CFCC | mean | 0.100 | 0.000 | -0.100 | -0.100 | +0.000 |  | |

## 3. Each line alone, seeds 0-2 (S_B recomputed from the stored episodes; form of the raw table of BASELINES_C2.md)

| line | family | n | S_B | SE problems | SE seeds | feasible at B | T1pub_Fan_SMC | T1pub_Peng_ACBC | T1pub_Peng_IAC | T1pub_Sau_CFCC |
|---|---|---|---|---|---|---|---|---|---|---|
| tlc17b | T1pub | 12 | 0.400 | 0.142 | 0.006 | 9/12 (0.75) | 3/3 | 3/3 | 3/3 | 0/3 |
| fcr1g17 | T1pub | 12 | 0.410 | 0.146 | 0.039 | 10/12 (0.83) | 3/3 | 3/3 | 3/3 | 1/3 |
