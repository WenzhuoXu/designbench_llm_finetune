Scored against `data/T4.jsonl` (sha256 26ee7d1898394dc86fa6a2054cad927f76acef0d4d17774d97c0c2f0cfa0fb1f): every episode rescored with this file's witnesses_private and objective (dopt.rescore score; T1pub linear), not the run-time footer score. No cell filled in.
- base27b: files 30, footers 30, failed 0, cells used 30
- fcr1g17: files 30, footers 30, failed 0, cells used 30
- cs3: files 30, footers 30, failed 0, cells used 30

| line | seeds | cells | S_40 (se problems / se seeds) | feasible | q_B | wall per episode, mean (max) |
|---|---|---|---|---|---|---|
| base27b | 0-2 | 30/30 | 0.782 (0.020 / 0.015) | 30/30 | 0.868 | 73445 s (167449 s) |
| fcr1g17 | 0-2 | 30/30 | 0.678 (0.023 / 0.015) | 30/30 | 0.782 | 2248 s (3054 s) |
| cs3 | 0-2 | 30/30 | 0.597 (0.035 / 0.023) | 29/30 | 0.700 | 4028 s (7202 s) |

Per problem: S_40 (mean over seeds) and feasible at B (episodes / seeds)

| line | board_0018 | board_0024 | board_0025 | board_0031 | board_0044 | board_0051 | board_0057 | board_0084 | board_0091 | board_0108 |
|---|---|---|---|---|---|---|---|---|---|---|
| base27b | 0.749, 3/3 | 0.733, 3/3 | 0.769, 3/3 | 0.782, 3/3 | 0.792, 3/3 | 0.822, 3/3 | 0.741, 3/3 | 0.922, 3/3 | 0.691, 3/3 | 0.818, 3/3 |
| fcr1g17 | 0.661, 3/3 | 0.635, 3/3 | 0.696, 3/3 | 0.663, 3/3 | 0.713, 3/3 | 0.611, 3/3 | 0.706, 3/3 | 0.836, 3/3 | 0.697, 3/3 | 0.565, 3/3 |
| cs3 | 0.659, 3/3 | 0.627, 3/3 | 0.618, 3/3 | 0.595, 3/3 | 0.532, 3/3 | 0.569, 3/3 | 0.658, 3/3 | 0.758, 3/3 | 0.622, 3/3 | 0.328, 2/3 |
