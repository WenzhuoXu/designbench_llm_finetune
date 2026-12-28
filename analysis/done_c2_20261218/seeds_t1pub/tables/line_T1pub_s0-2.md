Scored against `data/T1pub.jsonl` (sha256 1c4d2be308fccbf3f7b1822236a97417435df8fa6c94af4c7d948ce88afeeaf7): every episode rescored with this file's witnesses_private and objective (dopt.rescore score; T1pub linear), not the run-time footer score. No cell filled in.
- cs3: files 12, footers 12, failed 0, cells used 12
- fcr1g17: files 12, footers 12, failed 0, cells used 12
- pkb1g18: files 12, footers 12, failed 0, cells used 12

| line | seeds | cells | S_40 (se problems / se seeds) | feasible | q_B | wall per episode, mean (max) |
|---|---|---|---|---|---|---|
| cs3 | 0-2 | 12/12 | 0.371 (0.117 / 0.048) | 9/12 | 0.516 | 2876 s (4230 s) |
| fcr1g17 | 0-2 | 12/12 | 0.377 (0.162 / 0.034) | 9/12 | 0.505 | 2908 s (3662 s) |
| pkb1g18 | 0-2 | 12/12 | 0.457 (0.133 / 0.064) | 10/12 | 0.594 | 2791 s (3710 s) |

Per circuit: S_40 (mean over seeds) and feasible at B (episodes / seeds)

| line | Fan_SMC | Peng_ACBC | Peng_IAC | Sau_CFCC |
|---|---|---|---|---|
| cs3 | 0.250, 2/3 | 0.438, 3/3 | 0.666, 3/3 | 0.132, 1/3 |
| fcr1g17 | 0.366, 3/3 | 0.350, 3/3 | 0.792, 3/3 | 0.000, 0/3 |
| pkb1g18 | 0.431, 3/3 | 0.382, 3/3 | 0.826, 3/3 | 0.189, 1/3 |
