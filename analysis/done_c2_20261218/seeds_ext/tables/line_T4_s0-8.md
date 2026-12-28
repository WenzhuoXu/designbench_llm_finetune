Scored against `data/T4.jsonl` (sha256 26ee7d1898394dc86fa6a2054cad927f76acef0d4d17774d97c0c2f0cfa0fb1f): every episode rescored with this file's witnesses_private and objective (dopt.rescore score; T1pub linear), not the run-time footer score. No cell filled in.
- cs3: files 90, footers 90, failed 0, cells used 90
- fcr1g17: files 90, footers 90, failed 0, cells used 90

| line | seeds | cells | S_40 (se problems / se seeds) | feasible | q_B | wall per episode, mean (max) |
|---|---|---|---|---|---|---|
| cs3 | 0-8 | 90/90 | 0.583 (0.043 / 0.014) | 86/90 | 0.684 | 3429 s (7202 s) |
| fcr1g17 | 0-8 | 90/90 | 0.677 (0.022 / 0.008) | 90/90 | 0.780 | 3054 s (5315 s) |

Per problem: S_40 (mean over seeds) and feasible at B (episodes / seeds)

| line | board_0018 | board_0024 | board_0025 | board_0031 | board_0044 | board_0051 | board_0057 | board_0084 | board_0091 | board_0108 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | 0.633, 9/9 | 0.655, 9/9 | 0.634, 9/9 | 0.588, 9/9 | 0.479, 8/9 | 0.579, 9/9 | 0.638, 9/9 | 0.756, 9/9 | 0.615, 9/9 | 0.255, 6/9 |
| fcr1g17 | 0.665, 9/9 | 0.653, 9/9 | 0.670, 9/9 | 0.654, 9/9 | 0.707, 9/9 | 0.620, 9/9 | 0.709, 9/9 | 0.845, 9/9 | 0.665, 9/9 | 0.586, 9/9 |
