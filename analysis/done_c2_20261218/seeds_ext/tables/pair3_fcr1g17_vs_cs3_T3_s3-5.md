# fcr1g17 - cs3 on held-out T3, seeds [3, 4, 5] paired (seed k with seed k)

Problem file `data/T3.jsonl` (10 problems); paired 10 (problems every arm and cs3 have at every seed); missing none; excluded files (failed or seed mismatch) 0; B [40].

Scored against `data/T3.jsonl` (sha256 102614683b2614c61d74351f8d69a47f289b18411446b7c5f2f0bab0a66e2a3f): every episode rescored with this file's witnesses_private and objective (dopt.rescore score; T1pub linear), not the run-time footer score. No cell filled in.
- cs3: files 30, footers 30, failed 0, cells used 30
- fcr1g17: files 30, footers 30, failed 0, cells used 30
- pairs used: 30

- fcr1g17: `seeds_ext/meas_fcr1g17_T3/runs/episodes_T3/fcr1_qwen35_9b_g17/*__s{k}.jsonl`
- cs3: `seeds_ext/meas_cs3_T3/runs/sft/episodes_T3/cs3_qwen35_9b/*__s{k}.jsonl`

Record scale (T3 linear). (a) = calls before both episodes of the pair are feasible; (b) = calls from then on plus the .3 final term (to (a) when one is never feasible by B). d = a + b, arm - cs3. Definitions in t4pair.py.

## 1. Per seed (mean over problems, se over problems)

| cell (n) | arm | seed | arm S_B | cs3 S_B | d (se) W/L | (a) (se) | (b) (se) | both feasible at call 0 | one never feasible |
|---|---|---|---|---|---|---|---|---|---|
| all (10) | fcr1g17 | 3 | 0.671 | 0.629 | +0.042 (0.026) 7/3 | +0.010 (0.006) | +0.032 (0.023) | 5 | 0 |
| all (10) | fcr1g17 | 4 | 0.650 | 0.654 | -0.004 (0.016) 5/5 | -0.001 (0.003) | -0.003 (0.016) | 5 | 0 |
| all (10) | fcr1g17 | 5 | 0.668 | 0.614 | +0.054 (0.020) 8/2 | +0.023 (0.012) | +0.031 (0.015) | 5 | 0 |
| all (10) | fcr1g17 | mean over seeds (se_problems; se_seeds) | 0.663 | 0.632 | +0.030 (0.008; 0.018) 9/1 | +0.011 (0.005; 0.007) | +0.020 (0.007; 0.012) | | |

## 2. Per problem and seed

| problem | seed | cs3 S_B | fcr1g17 S_B | fcr1g17 d | fcr1g17 (a) | fcr1g17 (b) | fcr1g17 Fb | first feasible call fcr1g17 / cs3 |
|---|---|---|---|---|---|---|---|---|
| T3_bridge_0011 | 3 | 0.678 | 0.640 | -0.038 | +0.000 | -0.038 | 0 | 0 / 0 |
| T3_bridge_0011 | 4 | 0.617 | 0.644 | +0.027 | +0.000 | +0.027 | 0 | 0 / 0 |
| T3_bridge_0011 | 5 | 0.639 | 0.734 | +0.095 | +0.000 | +0.095 | 0 | 0 / 0 |
| T3_bridge_0011 | mean | 0.645 | 0.673 | +0.028 | +0.000 | +0.028 |  | |
| T3_bridge_0086 | 3 | 0.582 | 0.546 | -0.036 | +0.000 | -0.036 | 0 | 0 / 0 |
| T3_bridge_0086 | 4 | 0.572 | 0.602 | +0.030 | +0.000 | +0.030 | 0 | 0 / 0 |
| T3_bridge_0086 | 5 | 0.568 | 0.596 | +0.029 | +0.000 | +0.029 | 0 | 0 / 0 |
| T3_bridge_0086 | mean | 0.574 | 0.581 | +0.007 | +0.000 | +0.007 |  | |
| T3_bridge_0155 | 3 | 0.509 | 0.528 | +0.019 | +0.035 | -0.017 | 11 | 7 / 11 |
| T3_bridge_0155 | 4 | 0.530 | 0.532 | +0.002 | +0.000 | +0.002 | 10 | 10 / 10 |
| T3_bridge_0155 | 5 | 0.369 | 0.538 | +0.169 | +0.126 | +0.043 | 17 | 4 / 17 |
| T3_bridge_0155 | mean | 0.470 | 0.533 | +0.063 | +0.054 | +0.009 |  | |
| T3_bridge_0227 | 3 | 0.646 | 0.605 | -0.041 | +0.009 | -0.050 | 5 | 4 / 5 |
| T3_bridge_0227 | 4 | 0.649 | 0.643 | -0.006 | +0.009 | -0.015 | 6 | 5 / 6 |
| T3_bridge_0227 | 5 | 0.627 | 0.671 | +0.045 | +0.026 | +0.018 | 5 | 2 / 5 |
| T3_bridge_0227 | mean | 0.640 | 0.640 | -0.001 | +0.015 | -0.015 |  | |
| T3_cantilever_0118 | 3 | 0.613 | 0.748 | +0.135 | +0.000 | +0.135 | 3 | 3 / 3 |
| T3_cantilever_0118 | 4 | 0.814 | 0.733 | -0.081 | +0.011 | -0.092 | 3 | 2 / 3 |
| T3_cantilever_0118 | 5 | 0.709 | 0.805 | +0.096 | +0.047 | +0.049 | 7 | 3 / 7 |
| T3_cantilever_0118 | mean | 0.712 | 0.762 | +0.050 | +0.019 | +0.031 |  | |
| T3_cantilever_0244 | 3 | 0.793 | 0.803 | +0.010 | +0.000 | +0.010 | 4 | 4 / 4 |
| T3_cantilever_0244 | 4 | 0.782 | 0.723 | -0.059 | -0.012 | -0.046 | 6 | 6 / 5 |
| T3_cantilever_0244 | 5 | 0.612 | 0.687 | +0.075 | +0.010 | +0.065 | 5 | 4 / 5 |
| T3_cantilever_0244 | mean | 0.729 | 0.738 | +0.009 | -0.001 | +0.009 |  | |
| T3_cantilever_0259 | 3 | 0.738 | 0.760 | +0.022 | +0.000 | +0.022 | 0 | 0 / 0 |
| T3_cantilever_0259 | 4 | 0.688 | 0.782 | +0.095 | +0.000 | +0.095 | 0 | 0 / 0 |
| T3_cantilever_0259 | 5 | 0.691 | 0.777 | +0.086 | +0.000 | +0.086 | 0 | 0 / 0 |
| T3_cantilever_0259 | mean | 0.706 | 0.773 | +0.068 | +0.000 | +0.068 |  | |
| T3_cantilever_0316 | 3 | 0.669 | 0.772 | +0.103 | +0.000 | +0.103 | 0 | 0 / 0 |
| T3_cantilever_0316 | 4 | 0.678 | 0.688 | +0.010 | +0.000 | +0.010 | 0 | 0 / 0 |
| T3_cantilever_0316 | 5 | 0.682 | 0.687 | +0.004 | +0.000 | +0.004 | 0 | 0 / 0 |
| T3_cantilever_0316 | mean | 0.677 | 0.716 | +0.039 | +0.000 | +0.039 |  | |
| T3_tower_0243 | 3 | 0.439 | 0.640 | +0.201 | +0.055 | +0.146 | 8 | 2 / 8 |
| T3_tower_0243 | 4 | 0.551 | 0.493 | -0.058 | -0.018 | -0.040 | 8 | 8 / 6 |
| T3_tower_0243 | 5 | 0.570 | 0.526 | -0.044 | +0.017 | -0.062 | 7 | 5 / 7 |
| T3_tower_0243 | mean | 0.520 | 0.553 | +0.033 | +0.018 | +0.015 |  | |
| T3_tower_0333 | 3 | 0.626 | 0.671 | +0.044 | +0.000 | +0.044 | 0 | 0 / 0 |
| T3_tower_0333 | 4 | 0.659 | 0.658 | -0.001 | +0.000 | -0.001 | 0 | 0 / 0 |
| T3_tower_0333 | 5 | 0.674 | 0.657 | -0.017 | +0.000 | -0.017 | 0 | 0 / 0 |
| T3_tower_0333 | mean | 0.653 | 0.662 | +0.009 | +0.000 | +0.009 |  | |
