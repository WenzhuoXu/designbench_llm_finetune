# tlc17b - cs3 on held-out T1pub, seeds 0-2 paired (seed k with seed k)

Problem file `/project/community/wxu2/dopt_b1_9b/rs1_prep/heldout/T1pub.jsonl` (4 problems); paired 4 (problems every arm and cs3 have at every seed); missing none; excluded files (failed or seed mismatch) 0; B [40].

- tlc17b: `/project/community/wxu2/dopt_b1_9b/t1pubw_eval/meas_tlc17b/runs/sft/episodes_T1pub/tlc17b_qwen35_9b_g112/*__s{k}.jsonl`
- cs3: `/project/community/wxu2/dopt_b1_9b/t1pubw_eval/meas_cs3/runs/sft/episodes_T1pub/cs3_qwen35_9b/*__s{k}.jsonl`

Record scale (T1pub linear). (a) = calls before both episodes of the pair are feasible; (b) = calls from then on plus the .3 final term (to (a) when one is never feasible by B). d = a + b, arm - cs3. Definitions in t4pair.py.

## 1. Per seed (mean over problems, se over problems)

| cell (n) | arm | seed | arm S_B | cs3 S_B | d (se) W/L | (a) (se) | (b) (se) | both feasible at call 0 | one never feasible |
|---|---|---|---|---|---|---|---|---|---|
| all (4) | tlc17b | 0 | 0.403 | 0.349 | +0.054 (0.044) 2/1 | +0.012 (0.054) | +0.042 (0.039) | 0 | 1 |
| all (4) | tlc17b | 1 | 0.389 | 0.268 | +0.120 (0.115) 2/1 | +0.126 (0.114) | -0.006 (0.004) | 0 | 2 |
| all (4) | tlc17b | 2 | 0.408 | 0.380 | +0.028 (0.073) 1/2 | +0.018 (0.028) | +0.009 (0.066) | 0 | 1 |
| all (4) | tlc17b | mean over seeds (se_problems; se_seeds) | 0.400 | 0.333 | +0.067 (0.046; 0.028) 2/1 | +0.052 (0.060; 0.037) | +0.015 (0.033; 0.014) | | |

## 2. Per problem and seed

| problem | seed | cs3 S_B | tlc17b S_B | tlc17b d | tlc17b (a) | tlc17b (b) | tlc17b Fb | first feasible call tlc17b / cs3 |
|---|---|---|---|---|---|---|---|---|
| T1pub_Fan_SMC | 0 | 0.477 | 0.449 | -0.028 | -0.035 | +0.007 | 9 | 9 / 5 |
| T1pub_Fan_SMC | 1 | 0.427 | 0.465 | +0.038 | +0.053 | -0.015 | 12 | 6 / 12 |
| T1pub_Fan_SMC | 2 | 0.443 | 0.396 | -0.046 | -0.053 | +0.006 | 14 | 14 / 8 |
| T1pub_Fan_SMC | mean | 0.449 | 0.437 | -0.012 | -0.012 | -0.000 |  | |
| T1pub_Peng_ACBC | 0 | 0.354 | 0.524 | +0.170 | +0.166 | +0.004 | 25 | 9 / 25 |
| T1pub_Peng_ACBC | 1 | 0.000 | 0.465 | +0.465 | +0.465 | +0.000 | 41 | 7 / None |
| T1pub_Peng_ACBC | 2 | 0.571 | 0.489 | -0.082 | +0.064 | -0.146 | 13 | 6 / 13 |
| T1pub_Peng_ACBC | mean | 0.308 | 0.492 | +0.184 | +0.231 | -0.047 |  | |
| T1pub_Peng_IAC | 0 | 0.565 | 0.640 | +0.075 | -0.083 | +0.158 | 21 | 21 / 14 |
| T1pub_Peng_IAC | 1 | 0.647 | 0.626 | -0.021 | -0.012 | -0.009 | 17 | 17 / 16 |
| T1pub_Peng_IAC | 2 | 0.507 | 0.746 | +0.239 | +0.062 | +0.178 | 19 | 15 / 19 |
| T1pub_Peng_IAC | mean | 0.573 | 0.671 | +0.098 | -0.011 | +0.109 |  | |
| T1pub_Sau_CFCC | 0 | 0.000 | 0.000 | +0.000 | +0.000 | +0.000 | 41 | None / None |
| T1pub_Sau_CFCC | 1 | 0.000 | 0.000 | +0.000 | +0.000 | +0.000 | 41 | None / None |
| T1pub_Sau_CFCC | 2 | 0.000 | 0.000 | +0.000 | +0.000 | +0.000 | 41 | None / None |
| T1pub_Sau_CFCC | mean | 0.000 | 0.000 | +0.000 | +0.000 | +0.000 |  | |

## 3. Each line alone, seeds 0-2 (S_B recomputed from the stored episodes; form of the raw table of BASELINES_C2.md)

| line | family | n | S_B | SE problems | SE seeds | feasible at B | T1pub_Fan_SMC | T1pub_Peng_ACBC | T1pub_Peng_IAC | T1pub_Sau_CFCC |
|---|---|---|---|---|---|---|---|---|---|---|
| tlc17b | T1pub | 12 | 0.400 | 0.142 | 0.006 | 9/12 (0.75) | 3/3 | 3/3 | 3/3 | 0/3 |
| cs3 | T1pub | 12 | 0.333 | 0.123 | 0.033 | 8/12 (0.67) | 3/3 | 2/3 | 3/3 | 0/3 |
