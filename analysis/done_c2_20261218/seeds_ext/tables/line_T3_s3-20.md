Scored against `data/T3.jsonl` (sha256 102614683b2614c61d74351f8d69a47f289b18411446b7c5f2f0bab0a66e2a3f): every episode rescored with this file's witnesses_private and objective (dopt.rescore score; T1pub linear), not the run-time footer score. No cell filled in.
- cs3: files 180, footers 180, failed 0, cells used 180
- fcr1g17: files 180, footers 180, failed 0, cells used 180

| line | seeds | cells | S_40 (se problems / se seeds) | feasible | q_B | wall per episode, mean (max) |
|---|---|---|---|---|---|---|
| cs3 | 3-20 | 180/180 | 0.638 (0.023 / 0.004) | 180/180 | 0.706 | 7364 s (8884 s) |
| fcr1g17 | 3-20 | 180/180 | 0.651 (0.020 / 0.004) | 180/180 | 0.707 | 7182 s (8915 s) |

Per problem: S_40 (mean over seeds) and feasible at B (episodes / seeds)

| line | bridge_0011 | bridge_0086 | bridge_0155 | bridge_0227 | cantilever_0118 | cantilever_0244 | cantilever_0259 | cantilever_0316 | tower_0243 | tower_0333 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | 0.641, 18/18 | 0.575, 18/18 | 0.515, 18/18 | 0.632, 18/18 | 0.695, 18/18 | 0.744, 18/18 | 0.693, 18/18 | 0.679, 18/18 | 0.543, 18/18 | 0.660, 18/18 |
| fcr1g17 | 0.636, 18/18 | 0.582, 18/18 | 0.548, 18/18 | 0.647, 18/18 | 0.694, 18/18 | 0.726, 18/18 | 0.732, 18/18 | 0.700, 18/18 | 0.585, 18/18 | 0.665, 18/18 |
