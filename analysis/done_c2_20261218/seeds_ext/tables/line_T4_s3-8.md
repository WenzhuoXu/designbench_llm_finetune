Scored against `data/T4.jsonl` (sha256 26ee7d1898394dc86fa6a2054cad927f76acef0d4d17774d97c0c2f0cfa0fb1f): every episode rescored with this file's witnesses_private and objective (dopt.rescore score; T1pub linear), not the run-time footer score. No cell filled in.
- cs3: files 60, footers 60, failed 0, cells used 60
- fcr1g17: files 60, footers 60, failed 0, cells used 60

| line | seeds | cells | S_40 (se problems / se seeds) | feasible | q_B | wall per episode, mean (max) |
|---|---|---|---|---|---|---|
| cs3 | 3-8 | 60/60 | 0.576 (0.046 / 0.017) | 57/60 | 0.675 | 3130 s (5737 s) |
| fcr1g17 | 3-8 | 60/60 | 0.677 (0.022 / 0.011) | 60/60 | 0.779 | 3457 s (5315 s) |

Per problem: S_40 (mean over seeds) and feasible at B (episodes / seeds)

| line | board_0018 | board_0024 | board_0025 | board_0031 | board_0044 | board_0051 | board_0057 | board_0084 | board_0091 | board_0108 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | 0.620, 6/6 | 0.669, 6/6 | 0.642, 6/6 | 0.585, 6/6 | 0.452, 5/6 | 0.584, 6/6 | 0.629, 6/6 | 0.755, 6/6 | 0.611, 6/6 | 0.218, 4/6 |
| fcr1g17 | 0.667, 6/6 | 0.663, 6/6 | 0.658, 6/6 | 0.650, 6/6 | 0.704, 6/6 | 0.624, 6/6 | 0.710, 6/6 | 0.850, 6/6 | 0.649, 6/6 | 0.596, 6/6 |
