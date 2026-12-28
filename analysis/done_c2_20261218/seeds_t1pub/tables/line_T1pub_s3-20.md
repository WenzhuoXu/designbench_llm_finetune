Scored against `data/T1pub.jsonl` (sha256 1c4d2be308fccbf3f7b1822236a97417435df8fa6c94af4c7d948ce88afeeaf7): every episode rescored with this file's witnesses_private and objective (dopt.rescore score; T1pub linear), not the run-time footer score. No cell filled in.
- cs3: files 72, footers 72, failed 0, cells used 72
- fcr1g17: files 72, footers 72, failed 0, cells used 72
- pkb1g18: files 72, footers 72, failed 0, cells used 72

| line | seeds | cells | S_40 (se problems / se seeds) | feasible | q_B | wall per episode, mean (max) |
|---|---|---|---|---|---|---|
| cs3 | 3-20 | 72/72 | 0.310 (0.131 / 0.014) | 47/72 | 0.448 | 2534 s (4166 s) |
| fcr1g17 | 3-20 | 72/72 | 0.412 (0.144 / 0.019) | 54/72 | 0.519 | 3450 s (5715 s) |
| pkb1g18 | 3-20 | 72/72 | 0.400 (0.150 / 0.016) | 53/72 | 0.511 | 3275 s (4920 s) |

Per circuit: S_40 (mean over seeds) and feasible at B (episodes / seeds)

| line | Fan_SMC | Peng_ACBC | Peng_IAC | Sau_CFCC |
|---|---|---|---|---|
| cs3 | 0.332, 16/18 | 0.192, 11/18 | 0.663, 18/18 | 0.052, 2/18 |
| fcr1g17 | 0.429, 18/18 | 0.355, 15/18 | 0.781, 18/18 | 0.081, 3/18 |
| pkb1g18 | 0.377, 16/18 | 0.378, 16/18 | 0.790, 18/18 | 0.055, 3/18 |
