# fcr1g17 - pkb1g18 on held-out T1pub, seeds [0, 1, 2] paired (seed k with seed k)

Problem file `data/T1pub.jsonl` (4 problems); paired 4 (problems every arm and pkb1g18 have at every seed); missing none; excluded files (failed or seed mismatch) 0; B [40].

Scored against `data/T1pub.jsonl` (sha256 1c4d2be308fccbf3f7b1822236a97417435df8fa6c94af4c7d948ce88afeeaf7): every episode rescored with this file's witnesses_private and objective (dopt.rescore score; T1pub linear), not the run-time footer score. No cell filled in.
- pkb1g18: files 12, footers 12, failed 0, cells used 12
- fcr1g17: files 12, footers 12, failed 0, cells used 12
- pairs used: 12

- fcr1g17: `seeds_t1pub/meas_fcr1_qwen35_9b_g17/runs/episodes_T1pub/fcr1_qwen35_9b_g17/*__s{k}.jsonl`
- pkb1g18: `seeds_t1pub/meas_pkb1_qwen35_9b_g18/runs/episodes_T1pub/pkb1_qwen35_9b_g18/*__s{k}.jsonl`

Record scale (T1pub linear). (a) = calls before both episodes of the pair are feasible; (b) = calls from then on plus the .3 final term (to (a) when one is never feasible by B). d = a + b, arm - pkb1g18. Definitions in t4pair.py.

## 1. Per seed (mean over problems, se over problems)

| cell (n) | arm | seed | arm S_B | pkb1g18 S_B | d (se) W/L | (a) (se) | (b) (se) | both feasible at call 0 | one never feasible |
|---|---|---|---|---|---|---|---|---|---|
| all (4) | fcr1g17 | 0 | 0.336 | 0.580 | -0.243 (0.116) 0/4 | -0.226 (0.123) | -0.017 (0.018) | 0 | 1 |
| all (4) | fcr1g17 | 1 | 0.444 | 0.429 | +0.015 (0.031) 1/2 | +0.002 (0.019) | +0.013 (0.012) | 0 | 1 |
| all (4) | fcr1g17 | 2 | 0.351 | 0.363 | -0.012 (0.048) 2/1 | +0.006 (0.048) | -0.019 (0.012) | 0 | 1 |
| all (4) | fcr1g17 | mean over seeds (se_problems; se_seeds) | 0.377 | 0.457 | -0.080 (0.037; 0.082) 0/4 | -0.073 (0.042; 0.077) | -0.007 (0.011; 0.010) | | |

## 2. Per problem and seed

| problem | seed | pkb1g18 S_B | fcr1g17 S_B | fcr1g17 d | fcr1g17 (a) | fcr1g17 (b) | fcr1g17 Fb | first feasible call fcr1g17 / pkb1g18 |
|---|---|---|---|---|---|---|---|---|
| T1pub_Fan_SMC | 0 | 0.431 | 0.185 | -0.246 | -0.245 | -0.000 | 37 | 37 / 9 |
| T1pub_Fan_SMC | 1 | 0.476 | 0.463 | -0.013 | -0.017 | +0.004 | 6 | 6 / 4 |
| T1pub_Fan_SMC | 2 | 0.387 | 0.451 | +0.064 | +0.062 | +0.002 | 15 | 8 / 15 |
| T1pub_Fan_SMC | mean | 0.431 | 0.366 | -0.065 | -0.067 | +0.002 |  | |
| T1pub_Peng_ACBC | 0 | 0.373 | 0.321 | -0.052 | -0.056 | +0.004 | 25 | 25 / 19 |
| T1pub_Peng_ACBC | 1 | 0.384 | 0.490 | +0.107 | +0.057 | +0.050 | 15 | 9 / 15 |
| T1pub_Peng_ACBC | 2 | 0.390 | 0.238 | -0.152 | -0.127 | -0.025 | 32 | 32 / 19 |
| T1pub_Peng_ACBC | mean | 0.382 | 0.350 | -0.033 | -0.042 | +0.009 |  | |
| T1pub_Peng_IAC | 0 | 0.947 | 0.840 | -0.107 | -0.035 | -0.072 | 6 | 6 / 4 |
| T1pub_Peng_IAC | 1 | 0.855 | 0.822 | -0.033 | -0.032 | -0.001 | 11 | 11 / 9 |
| T1pub_Peng_IAC | 2 | 0.675 | 0.714 | +0.039 | +0.089 | -0.051 | 18 | 11 / 18 |
| T1pub_Peng_IAC | mean | 0.826 | 0.792 | -0.034 | +0.008 | -0.041 |  | |
| T1pub_Sau_CFCC | 0 | 0.568 | 0.000 | -0.568 | -0.568 | +0.000 | 41 | None / 25 |
| T1pub_Sau_CFCC | 1 | 0.000 | 0.000 | +0.000 | +0.000 | +0.000 | 41 | None / None |
| T1pub_Sau_CFCC | 2 | 0.000 | 0.000 | +0.000 | +0.000 | +0.000 | 41 | None / None |
| T1pub_Sau_CFCC | mean | 0.189 | 0.000 | -0.189 | -0.189 | +0.000 |  | |
