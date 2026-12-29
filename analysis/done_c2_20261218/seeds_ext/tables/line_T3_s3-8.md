Scored against `data/T3.jsonl` (sha256 102614683b2614c61d74351f8d69a47f289b18411446b7c5f2f0bab0a66e2a3f): every episode rescored with this file's witnesses_private and objective (dopt.rescore score; T1pub linear), not the run-time footer score. No cell filled in.
- cs3: files 60, footers 60, failed 0, cells used 60
- fcr1g17: files 60, footers 60, failed 0, cells used 60

| line | seeds | cells | S_40 (se problems / se seeds) | feasible | q_B | wall per episode, mean (max) |
|---|---|---|---|---|---|---|
| cs3 | 3-8 | 60/60 | 0.627 (0.025 / 0.006) | 60/60 | 0.691 | 7249 s (8884 s) |
| fcr1g17 | 3-8 | 60/60 | 0.658 (0.022 / 0.004) | 60/60 | 0.714 | 7368 s (8915 s) |

Per problem: S_40 (mean over seeds) and feasible at B (episodes / seeds)

| line | bridge_0011 | bridge_0086 | bridge_0155 | bridge_0227 | cantilever_0118 | cantilever_0244 | cantilever_0259 | cantilever_0316 | tower_0243 | tower_0333 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | 0.636, 6/6 | 0.568, 6/6 | 0.491, 6/6 | 0.614, 6/6 | 0.649, 6/6 | 0.746, 6/6 | 0.702, 6/6 | 0.682, 6/6 | 0.525, 6/6 | 0.657, 6/6 |
| fcr1g17 | 0.640, 6/6 | 0.580, 6/6 | 0.544, 6/6 | 0.661, 6/6 | 0.732, 6/6 | 0.726, 6/6 | 0.746, 6/6 | 0.704, 6/6 | 0.590, 6/6 | 0.657, 6/6 |
