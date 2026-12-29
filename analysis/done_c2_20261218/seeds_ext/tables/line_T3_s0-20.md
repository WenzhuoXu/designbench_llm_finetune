Scored against `data/T3.jsonl` (sha256 102614683b2614c61d74351f8d69a47f289b18411446b7c5f2f0bab0a66e2a3f): every episode rescored with this file's witnesses_private and objective (dopt.rescore score; T1pub linear), not the run-time footer score. No cell filled in.
- cs3: files 210, footers 210, failed 0, cells used 210
- fcr1g17: files 210, footers 210, failed 0, cells used 210

| line | seeds | cells | S_40 (se problems / se seeds) | feasible | q_B | wall per episode, mean (max) |
|---|---|---|---|---|---|---|
| cs3 | 0-20 | 210/210 | 0.637 (0.024 / 0.004) | 209/210 | 0.704 | 7089 s (8884 s) |
| fcr1g17 | 0-20 | 210/210 | 0.652 (0.020 / 0.004) | 210/210 | 0.708 | 6507 s (8915 s) |

Per problem: S_40 (mean over seeds) and feasible at B (episodes / seeds)

| line | bridge_0011 | bridge_0086 | bridge_0155 | bridge_0227 | cantilever_0118 | cantilever_0244 | cantilever_0259 | cantilever_0316 | tower_0243 | tower_0333 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | 0.641, 21/21 | 0.575, 21/21 | 0.524, 21/21 | 0.632, 21/21 | 0.709, 21/21 | 0.740, 21/21 | 0.692, 21/21 | 0.680, 21/21 | 0.517, 20/21 | 0.660, 21/21 |
| fcr1g17 | 0.640, 21/21 | 0.584, 21/21 | 0.544, 21/21 | 0.644, 21/21 | 0.690, 21/21 | 0.741, 21/21 | 0.726, 21/21 | 0.697, 21/21 | 0.589, 21/21 | 0.666, 21/21 |
