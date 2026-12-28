Scored against `data/T3.jsonl` (sha256 102614683b2614c61d74351f8d69a47f289b18411446b7c5f2f0bab0a66e2a3f): every episode rescored with this file's witnesses_private and objective (dopt.rescore score; T1pub linear), not the run-time footer score. No cell filled in.
- cs3: files 60, footers 60, failed 0, cells used 60
- fcr1g17: files 60, footers 60, failed 0, cells used 60

| line | seeds | cells | S_40 (se problems / se seeds) | feasible | q_B | wall per episode, mean (max) |
|---|---|---|---|---|---|---|
| cs3 | 0-5 | 60/60 | 0.633 (0.030 / 0.010) | 59/60 | 0.699 | 6303 s (8645 s) |
| fcr1g17 | 0-5 | 60/60 | 0.660 (0.025 / 0.004) | 60/60 | 0.721 | 4706 s (8225 s) |

Per problem: S_40 (mean over seeds) and feasible at B (episodes / seeds)

| line | bridge_0011 | bridge_0086 | bridge_0155 | bridge_0227 | cantilever_0118 | cantilever_0244 | cantilever_0259 | cantilever_0316 | tower_0243 | tower_0333 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | 0.645, 6/6 | 0.576, 6/6 | 0.524, 6/6 | 0.635, 6/6 | 0.752, 6/6 | 0.723, 6/6 | 0.695, 6/6 | 0.680, 6/6 | 0.439, 5/6 | 0.657, 6/6 |
| fcr1g17 | 0.668, 6/6 | 0.590, 6/6 | 0.527, 6/6 | 0.633, 6/6 | 0.714, 6/6 | 0.785, 6/6 | 0.731, 6/6 | 0.697, 6/6 | 0.583, 6/6 | 0.669, 6/6 |
