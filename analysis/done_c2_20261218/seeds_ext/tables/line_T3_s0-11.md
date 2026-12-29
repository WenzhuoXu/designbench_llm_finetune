Scored against `data/T3.jsonl` (sha256 102614683b2614c61d74351f8d69a47f289b18411446b7c5f2f0bab0a66e2a3f): every episode rescored with this file's witnesses_private and objective (dopt.rescore score; T1pub linear), not the run-time footer score. No cell filled in.
- cs3: files 120, footers 120, failed 0, cells used 120
- fcr1g17: files 120, footers 120, failed 0, cells used 120

| line | seeds | cells | S_40 (se problems / se seeds) | feasible | q_B | wall per episode, mean (max) |
|---|---|---|---|---|---|---|
| cs3 | 0-11 | 120/120 | 0.633 (0.026 / 0.006) | 119/120 | 0.699 | 6772 s (8884 s) |
| fcr1g17 | 0-11 | 120/120 | 0.658 (0.023 / 0.002) | 120/120 | 0.716 | 6153 s (8915 s) |

Per problem: S_40 (mean over seeds) and feasible at B (episodes / seeds)

| line | bridge_0011 | bridge_0086 | bridge_0155 | bridge_0227 | cantilever_0118 | cantilever_0244 | cantilever_0259 | cantilever_0316 | tower_0243 | tower_0333 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | 0.643, 12/12 | 0.571, 12/12 | 0.519, 12/12 | 0.624, 12/12 | 0.705, 12/12 | 0.744, 12/12 | 0.693, 12/12 | 0.679, 12/12 | 0.490, 11/12 | 0.657, 12/12 |
| fcr1g17 | 0.650, 12/12 | 0.584, 12/12 | 0.538, 12/12 | 0.650, 12/12 | 0.724, 12/12 | 0.773, 12/12 | 0.713, 12/12 | 0.697, 12/12 | 0.585, 12/12 | 0.668, 12/12 |
