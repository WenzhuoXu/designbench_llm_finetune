Scored against `data/T1pub.jsonl` (sha256 1c4d2be308fccbf3f7b1822236a97417435df8fa6c94af4c7d948ce88afeeaf7): every episode rescored with this file's witnesses_private and objective (dopt.rescore score; T1pub linear), not the run-time footer score. No cell filled in.
- cs3: files 84, footers 84, failed 0, cells used 84
- fcr1g17: files 84, footers 84, failed 0, cells used 84
- pkb1g18: files 84, footers 84, failed 0, cells used 84

| line | seeds | cells | S_40 (se problems / se seeds) | feasible | q_B | wall per episode, mean (max) |
|---|---|---|---|---|---|---|
| cs3 | 0-20 | 84/84 | 0.319 (0.127 / 0.014) | 56/84 | 0.458 | 2583 s (4230 s) |
| fcr1g17 | 0-20 | 84/84 | 0.407 (0.147 / 0.017) | 63/84 | 0.517 | 3372 s (5715 s) |
| pkb1g18 | 0-20 | 84/84 | 0.408 (0.148 / 0.016) | 63/84 | 0.523 | 3206 s (4920 s) |

Per circuit: S_40 (mean over seeds) and feasible at B (episodes / seeds)

| line | Fan_SMC | Peng_ACBC | Peng_IAC | Sau_CFCC |
|---|---|---|---|---|
| cs3 | 0.320, 18/21 | 0.227, 14/21 | 0.663, 21/21 | 0.064, 3/21 |
| fcr1g17 | 0.420, 21/21 | 0.355, 18/21 | 0.782, 21/21 | 0.069, 3/21 |
| pkb1g18 | 0.385, 19/21 | 0.378, 19/21 | 0.795, 21/21 | 0.075, 4/21 |
