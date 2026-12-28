# fcr1g17 - cs3 on held-out T1pub, seeds [0, 1, 2] paired (seed k with seed k)

Problem file `data/T1pub.jsonl` (4 problems); paired 4 (problems every arm and cs3 have at every seed); missing none; excluded files (failed or seed mismatch) 0; B [40].

Scored against `data/T1pub.jsonl` (sha256 1c4d2be308fccbf3f7b1822236a97417435df8fa6c94af4c7d948ce88afeeaf7): every episode rescored with this file's witnesses_private and objective (dopt.rescore score; T1pub linear), not the run-time footer score. No cell filled in.
- cs3: files 12, footers 12, failed 0, cells used 12
- fcr1g17: files 12, footers 12, failed 0, cells used 12
- pairs used: 12

- fcr1g17: `seeds_t1pub/meas_fcr1_qwen35_9b_g17/runs/episodes_T1pub/fcr1_qwen35_9b_g17/*__s{k}.jsonl`
- cs3: `seeds_t1pub/meas_cs3/runs/sft/episodes_T1pub/cs3_qwen35_9b/*__s{k}.jsonl`

Record scale (T1pub linear). (a) = calls before both episodes of the pair are feasible; (b) = calls from then on plus the .3 final term (to (a) when one is never feasible by B). d = a + b, arm - cs3. Definitions in t4pair.py.

## 1. Per seed (mean over problems, se over problems)

| cell (n) | arm | seed | arm S_B | cs3 S_B | d (se) W/L | (a) (se) | (b) (se) | both feasible at call 0 | one never feasible |
|---|---|---|---|---|---|---|---|---|---|
| all (4) | fcr1g17 | 0 | 0.336 | 0.349 | -0.013 (0.089) 1/2 | -0.055 (0.054) | +0.042 (0.045) | 0 | 1 |
| all (4) | fcr1g17 | 1 | 0.444 | 0.301 | +0.143 (0.107) 3/0 | +0.125 (0.113) | +0.018 (0.014) | 0 | 2 |
| all (4) | fcr1g17 | 2 | 0.351 | 0.464 | -0.113 (0.125) 2/2 | -0.135 (0.110) | +0.022 (0.027) | 0 | 1 |
| all (4) | fcr1g17 | mean over seeds (se_problems; se_seeds) | 0.377 | 0.371 | +0.006 (0.067; 0.074) 2/2 | -0.022 (0.055; 0.077) | +0.027 (0.028; 0.007) | | |

## 2. Per problem and seed

| problem | seed | cs3 S_B | fcr1g17 S_B | fcr1g17 d | fcr1g17 (a) | fcr1g17 (b) | fcr1g17 Fb | first feasible call fcr1g17 / cs3 |
|---|---|---|---|---|---|---|---|---|
| T1pub_Fan_SMC | 0 | 0.392 | 0.185 | -0.207 | -0.204 | -0.003 | 37 | 37 / 14 |
| T1pub_Fan_SMC | 1 | 0.000 | 0.463 | +0.463 | +0.463 | +0.000 | 41 | 6 / None |
| T1pub_Fan_SMC | 2 | 0.359 | 0.451 | +0.092 | +0.089 | +0.004 | 18 | 8 / 18 |
| T1pub_Fan_SMC | mean | 0.250 | 0.366 | +0.116 | +0.116 | +0.000 |  | |
| T1pub_Peng_ACBC | 0 | 0.384 | 0.321 | -0.064 | -0.057 | -0.006 | 25 | 25 / 19 |
| T1pub_Peng_ACBC | 1 | 0.441 | 0.490 | +0.049 | +0.037 | +0.012 | 13 | 9 / 13 |
| T1pub_Peng_ACBC | 2 | 0.488 | 0.238 | -0.249 | -0.232 | -0.017 | 32 | 32 / 8 |
| T1pub_Peng_ACBC | mean | 0.438 | 0.350 | -0.088 | -0.084 | -0.004 |  | |
| T1pub_Peng_IAC | 0 | 0.621 | 0.840 | +0.219 | +0.042 | +0.177 | 9 | 6 / 9 |
| T1pub_Peng_IAC | 1 | 0.763 | 0.822 | +0.059 | +0.000 | +0.059 | 11 | 11 / 11 |
| T1pub_Peng_IAC | 2 | 0.614 | 0.714 | +0.100 | +0.000 | +0.100 | 11 | 11 / 11 |
| T1pub_Peng_IAC | mean | 0.666 | 0.792 | +0.126 | +0.014 | +0.112 |  | |
| T1pub_Sau_CFCC | 0 | 0.000 | 0.000 | +0.000 | +0.000 | +0.000 | 41 | None / None |
| T1pub_Sau_CFCC | 1 | 0.000 | 0.000 | +0.000 | +0.000 | +0.000 | 41 | None / None |
| T1pub_Sau_CFCC | 2 | 0.396 | 0.000 | -0.396 | -0.396 | +0.000 | 41 | None / 35 |
| T1pub_Sau_CFCC | mean | 0.132 | 0.000 | -0.132 | -0.132 | +0.000 |  | |
