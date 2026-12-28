# pkb1g18 - cs3 on held-out T1pub, seeds [0, 1, 2] paired (seed k with seed k)

Problem file `data/T1pub.jsonl` (4 problems); paired 4 (problems every arm and cs3 have at every seed); missing none; excluded files (failed or seed mismatch) 0; B [40].

Scored against `data/T1pub.jsonl` (sha256 1c4d2be308fccbf3f7b1822236a97417435df8fa6c94af4c7d948ce88afeeaf7): every episode rescored with this file's witnesses_private and objective (dopt.rescore score; T1pub linear), not the run-time footer score. No cell filled in.
- cs3: files 12, footers 12, failed 0, cells used 12
- pkb1g18: files 12, footers 12, failed 0, cells used 12
- pairs used: 12

- pkb1g18: `seeds_t1pub/meas_pkb1_qwen35_9b_g18/runs/episodes_T1pub/pkb1_qwen35_9b_g18/*__s{k}.jsonl`
- cs3: `seeds_t1pub/meas_cs3/runs/sft/episodes_T1pub/cs3_qwen35_9b/*__s{k}.jsonl`

Record scale (T1pub linear). (a) = calls before both episodes of the pair are feasible; (b) = calls from then on plus the .3 final term (to (a) when one is never feasible by B). d = a + b, arm - cs3. Definitions in t4pair.py.

## 1. Per seed (mean over problems, se over problems)

| cell (n) | arm | seed | arm S_B | cs3 S_B | d (se) W/L | (a) (se) | (b) (se) | both feasible at call 0 | one never feasible |
|---|---|---|---|---|---|---|---|---|---|
| all (4) | pkb1g18 | 0 | 0.580 | 0.349 | +0.230 (0.135) 3/1 | +0.175 (0.132) | +0.056 (0.061) | 0 | 1 |
| all (4) | pkb1g18 | 1 | 0.429 | 0.301 | +0.128 (0.120) 2/1 | +0.122 (0.118) | +0.005 (0.020) | 0 | 2 |
| all (4) | pkb1g18 | 2 | 0.363 | 0.464 | -0.101 (0.104) 2/2 | -0.140 (0.090) | +0.040 (0.036) | 0 | 1 |
| all (4) | pkb1g18 | mean over seeds (se_problems; se_seeds) | 0.457 | 0.371 | +0.086 (0.054; 0.098) 3/1 | +0.052 (0.048; 0.097) | +0.034 (0.039; 0.015) | | |

## 2. Per problem and seed

| problem | seed | cs3 S_B | pkb1g18 S_B | pkb1g18 d | pkb1g18 (a) | pkb1g18 (b) | pkb1g18 Fb | first feasible call pkb1g18 / cs3 |
|---|---|---|---|---|---|---|---|---|
| T1pub_Fan_SMC | 0 | 0.392 | 0.431 | +0.039 | +0.044 | -0.005 | 14 | 9 / 14 |
| T1pub_Fan_SMC | 1 | 0.000 | 0.476 | +0.476 | +0.476 | +0.000 | 41 | 4 / None |
| T1pub_Fan_SMC | 2 | 0.359 | 0.387 | +0.029 | +0.027 | +0.002 | 18 | 15 / 18 |
| T1pub_Fan_SMC | mean | 0.250 | 0.431 | +0.181 | +0.182 | -0.001 |  | |
| T1pub_Peng_ACBC | 0 | 0.384 | 0.373 | -0.012 | +0.000 | -0.012 | 19 | 19 / 19 |
| T1pub_Peng_ACBC | 1 | 0.441 | 0.384 | -0.058 | -0.019 | -0.039 | 15 | 15 / 13 |
| T1pub_Peng_ACBC | 2 | 0.488 | 0.390 | -0.097 | -0.106 | +0.009 | 19 | 19 / 8 |
| T1pub_Peng_ACBC | mean | 0.438 | 0.382 | -0.056 | -0.042 | -0.014 |  | |
| T1pub_Peng_IAC | 0 | 0.621 | 0.947 | +0.326 | +0.087 | +0.239 | 9 | 4 / 9 |
| T1pub_Peng_IAC | 1 | 0.763 | 0.855 | +0.092 | +0.032 | +0.060 | 11 | 9 / 11 |
| T1pub_Peng_IAC | 2 | 0.614 | 0.675 | +0.061 | -0.086 | +0.148 | 18 | 18 / 11 |
| T1pub_Peng_IAC | mean | 0.666 | 0.826 | +0.160 | +0.011 | +0.149 |  | |
| T1pub_Sau_CFCC | 0 | 0.000 | 0.568 | +0.568 | +0.568 | +0.000 | 41 | 25 / None |
| T1pub_Sau_CFCC | 1 | 0.000 | 0.000 | +0.000 | +0.000 | +0.000 | 41 | None / None |
| T1pub_Sau_CFCC | 2 | 0.396 | 0.000 | -0.396 | -0.396 | +0.000 | 41 | None / 35 |
| T1pub_Sau_CFCC | mean | 0.132 | 0.189 | +0.057 | +0.057 | +0.000 |  | |
