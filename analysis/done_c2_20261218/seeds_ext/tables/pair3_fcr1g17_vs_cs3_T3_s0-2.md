# fcr1g17 - cs3 on held-out T3, seeds [0, 1, 2] paired (seed k with seed k)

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
| all (10) | fcr1g17 | 0 | 0.661 | 0.664 | -0.003 (0.024) 5/5 | +0.006 (0.005) | -0.009 (0.021) | 5 | 0 |
| all (10) | fcr1g17 | 1 | 0.660 | 0.633 | +0.028 (0.032) 6/4 | +0.004 (0.005) | +0.024 (0.028) | 5 | 0 |
| all (10) | fcr1g17 | 2 | 0.647 | 0.601 | +0.046 (0.066) 4/6 | +0.067 (0.063) | -0.021 (0.010) | 5 | 1 |
| all (10) | fcr1g17 | mean over seeds (se_problems; se_seeds) | 0.656 | 0.633 | +0.024 (0.032; 0.014) 6/4 | +0.025 (0.022; 0.021) | -0.002 (0.017; 0.013) | | |

## 2. Per problem and seed

| problem | seed | cs3 S_B | fcr1g17 S_B | fcr1g17 d | fcr1g17 (a) | fcr1g17 (b) | fcr1g17 Fb | first feasible call fcr1g17 / cs3 |
|---|---|---|---|---|---|---|---|---|
| T3_bridge_0011 | 0 | 0.647 | 0.641 | -0.006 | +0.000 | -0.006 | 0 | 0 / 0 |
| T3_bridge_0011 | 1 | 0.666 | 0.691 | +0.025 | +0.000 | +0.025 | 0 | 0 / 0 |
| T3_bridge_0011 | 2 | 0.622 | 0.656 | +0.035 | +0.000 | +0.035 | 0 | 0 / 0 |
| T3_bridge_0011 | mean | 0.645 | 0.663 | +0.018 | +0.000 | +0.018 |  | |
| T3_bridge_0086 | 0 | 0.571 | 0.631 | +0.059 | +0.000 | +0.059 | 0 | 0 / 0 |
| T3_bridge_0086 | 1 | 0.586 | 0.581 | -0.005 | +0.000 | -0.005 | 0 | 0 / 0 |
| T3_bridge_0086 | 2 | 0.574 | 0.583 | +0.009 | +0.000 | +0.009 | 0 | 0 / 0 |
| T3_bridge_0086 | mean | 0.577 | 0.598 | +0.021 | +0.000 | +0.021 |  | |
| T3_bridge_0155 | 0 | 0.585 | 0.531 | -0.053 | -0.009 | -0.044 | 6 | 6 / 5 |
| T3_bridge_0155 | 1 | 0.613 | 0.544 | -0.069 | +0.000 | -0.069 | 7 | 7 / 7 |
| T3_bridge_0155 | 2 | 0.538 | 0.488 | -0.050 | +0.000 | -0.050 | 9 | 9 / 9 |
| T3_bridge_0155 | mean | 0.579 | 0.521 | -0.057 | -0.003 | -0.054 |  | |
| T3_bridge_0227 | 0 | 0.679 | 0.684 | +0.005 | -0.010 | +0.015 | 3 | 3 / 2 |
| T3_bridge_0227 | 1 | 0.580 | 0.577 | -0.002 | +0.017 | -0.020 | 7 | 5 / 7 |
| T3_bridge_0227 | 2 | 0.632 | 0.615 | -0.017 | +0.037 | -0.054 | 6 | 2 / 6 |
| T3_bridge_0227 | mean | 0.630 | 0.625 | -0.005 | +0.015 | -0.020 |  | |
| T3_cantilever_0118 | 0 | 0.777 | 0.614 | -0.163 | +0.000 | -0.163 | 4 | 4 / 4 |
| T3_cantilever_0118 | 1 | 0.790 | 0.641 | -0.148 | -0.024 | -0.125 | 5 | 5 / 3 |
| T3_cantilever_0118 | 2 | 0.807 | 0.744 | -0.063 | +0.000 | -0.063 | 4 | 4 / 4 |
| T3_cantilever_0118 | mean | 0.791 | 0.666 | -0.125 | -0.008 | -0.117 |  | |
| T3_cantilever_0244 | 0 | 0.733 | 0.847 | +0.114 | +0.038 | +0.076 | 7 | 4 / 7 |
| T3_cantilever_0244 | 1 | 0.622 | 0.850 | +0.228 | +0.036 | +0.192 | 7 | 4 / 7 |
| T3_cantilever_0244 | 2 | 0.797 | 0.800 | +0.003 | +0.000 | +0.003 | 6 | 6 / 6 |
| T3_cantilever_0244 | mean | 0.717 | 0.832 | +0.115 | +0.025 | +0.091 |  | |
| T3_cantilever_0259 | 0 | 0.743 | 0.719 | -0.024 | +0.000 | -0.024 | 0 | 0 / 0 |
| T3_cantilever_0259 | 1 | 0.632 | 0.713 | +0.081 | +0.000 | +0.081 | 0 | 0 / 0 |
| T3_cantilever_0259 | 2 | 0.679 | 0.635 | -0.044 | +0.000 | -0.044 | 0 | 0 / 0 |
| T3_cantilever_0259 | mean | 0.684 | 0.689 | +0.005 | +0.000 | +0.005 |  | |
| T3_cantilever_0316 | 0 | 0.711 | 0.675 | -0.036 | +0.000 | -0.036 | 0 | 0 / 0 |
| T3_cantilever_0316 | 1 | 0.651 | 0.706 | +0.054 | +0.000 | +0.054 | 0 | 0 / 0 |
| T3_cantilever_0316 | 2 | 0.688 | 0.655 | -0.034 | +0.000 | -0.034 | 0 | 0 / 0 |
| T3_cantilever_0316 | mean | 0.684 | 0.678 | -0.005 | +0.000 | -0.005 |  | |
| T3_tower_0243 | 0 | 0.536 | 0.576 | +0.040 | +0.036 | +0.004 | 7 | 3 / 7 |
| T3_tower_0243 | 1 | 0.539 | 0.629 | +0.090 | +0.009 | +0.081 | 4 | 3 / 4 |
| T3_tower_0243 | 2 | 0.000 | 0.632 | +0.632 | +0.632 | +0.000 | 41 | 3 / None |
| T3_tower_0243 | mean | 0.359 | 0.612 | +0.254 | +0.225 | +0.028 |  | |
| T3_tower_0333 | 0 | 0.662 | 0.692 | +0.030 | +0.000 | +0.030 | 0 | 0 / 0 |
| T3_tower_0333 | 1 | 0.648 | 0.673 | +0.025 | +0.000 | +0.025 | 0 | 0 / 0 |
| T3_tower_0333 | 2 | 0.670 | 0.662 | -0.008 | +0.000 | -0.008 | 0 | 0 / 0 |
| T3_tower_0333 | mean | 0.660 | 0.675 | +0.015 | +0.000 | +0.015 |  | |
