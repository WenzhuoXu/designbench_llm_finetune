# cap4 value model V: fit report

Fitted 2026-12-09 15:39 by scripts/fit_value.py (impl_cap4). Rows = (transition, window) pairs kept by the censoring rule; targets R^(k,d) / S_fit,cell (gamma .5). Held-out numbers: out-of-fold predictions, 5 folds by problem (361 problems). Deployed model: the same settings fitted on all rows.

Files: rollouts 24576 (cap1,cap2,cap3; updates cap1 1-20, cap2 21-44, cap3 45-48), cs3 episodes 200; errors 0; skipped {}.
Settings: {"n_trees": 400, "lr": 0.05, "depth": 4, "min_leaf": 200, "l2": 1.0, "subsample": 0.8, "n_bins": 64, "seed": 0}; row weights: none (cell = each cell's rows weigh equally in total).

| cell | rows | rows rollout-own | rows cs3 | transitions | S_fit | share R > 0 | EV overall | EV within problem | own j = 1 windows: rows | EV overall | EV within problem |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T1|improve | 5668 | 0 | 5668 | 1417 | 0.2902 | 0.476 | -0.503 | -0.108 | 2834 | -0.509 | -0.136 |
| T2|improve | 162392 | 154848 | 7544 | 49420 | 0.1373 | 0.644 | 0.222 | 0.179 | 72348 | 0.243 | 0.193 |
| T3|improve | 17607 | 10459 | 7148 | 5016 | 0.07593 | 0.275 | -0.051 | -0.044 | 9422 | -0.069 | -0.062 |
| T4|improve | 41218 | 33702 | 7516 | 14693 | 0.5818 | 0.489 | 0.133 | 0.104 | 25134 | 0.111 | 0.081 |
| all | 226885 | 199009 | 27876 | 70546 | - | 0.583 | 0.186 | 0.151 | - | - | - |

Mean over the four improve cells of held-out EV within problem on their own j = 1 windows: 0.0193.

transitions = rows with window (k, d) = (1, 2) (one per kept transition with that window observed).

| window (k, d) | rows | mean y | EV overall | EV within problem |
|---|---|---|---|---|
| (1, 2) | 70546 | 0.1216 | 0.116 | 0.089 |
| (2, 2) | 56888 | 0.1770 | 0.192 | 0.153 |
| (2, 4) | 56618 | 0.1781 | 0.191 | 0.152 |
| (3, 4) | 42833 | 0.1989 | 0.237 | 0.191 |

Rows by source: rollout own decisions 199009, cs3 27876.

