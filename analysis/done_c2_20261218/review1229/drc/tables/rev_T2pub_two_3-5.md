| line | episodes | S_40 (se problems / se seeds) | feasible at 40 | ever feasible | median first feasible call | think at budget / decision | decisions |
|---|---|---|---|---|---|---|---|
| cs3 | 30 | 0.705 (0.023 / 0.004) | 30/30 | 30/30 | 0.0 | 0.004 | 1211 |
| fcr1g17 | 30 | 0.709 (0.018 / 0.024) | 30/30 | 30/30 | 0.0 | 0.008 | 1206 |

S_40 per problem (mean over 3 seeds):

| line | 03 | 09 | 15 | 21 | 27 | 33 | 39 | 45 | 51 | 57 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | 0.781 | 0.771 | 0.710 | 0.733 | 0.731 | 0.567 | 0.690 | 0.588 | 0.747 | 0.734 |
| fcr1g17 | 0.817 | 0.769 | 0.732 | 0.670 | 0.680 | 0.677 | 0.658 | 0.719 | 0.746 | 0.624 |

Feasible at call 40 (episodes / 3):

| line | 03 | 09 | 15 | 21 | 27 | 33 | 39 | 45 | 51 | 57 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| fcr1g17 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |

Median first feasible call over episodes that reach one (all seeds' values in brackets; None = never):

| line | 03 | 09 | 15 | 21 | 27 | 33 | 39 | 45 | 51 | 57 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | 0 (0,0,0) | 0 (0,0,0) | 1 (1,1,1) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) |
| fcr1g17 | 0 (0,0,0) | 0 (0,0,0) | 1 (1,1,1) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) |

Think budget reached per decision (forced close / decisions):

| line | 03 | 09 | 15 | 21 | 27 | 33 | 39 | 45 | 51 | 57 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | 0.008 | 0.017 | 0.008 | 0.000 | 0.000 | 0.000 | 0.008 | 0.000 | 0.000 | 0.000 |
| fcr1g17 | 0.025 | 0.000 | 0.008 | 0.008 | 0.000 | 0.008 | 0.008 | 0.000 | 0.000 | 0.025 |

| pair | d (se problems; se seeds) | (a) | (b) | W/L over problems |
|---|---|---|---|---|
| fcr1g17-cs3 | +0.004 (0.024; 0.023) | +0.000 (0.000; 0.000) | +0.004 (0.024; 0.023) | 4/6 |

Per problem pair split, d = (a) + (b), mean over seeds:

| pair | 03 | 09 | 15 | 21 | 27 | 33 | 39 | 45 | 51 | 57 |
|---|---|---|---|---|---|---|---|---|---|---|
| fcr1g17-cs3 | +0.036 = +0.000 + +0.036 | -0.001 = +0.000 + -0.001 | +0.022 = +0.000 + +0.022 | -0.063 = +0.000 + -0.063 | -0.051 = +0.000 + -0.051 | +0.110 = +0.000 + +0.110 | -0.032 = +0.000 + -0.032 | +0.131 = +0.000 + +0.131 | -0.001 = +0.000 + -0.001 | -0.110 = +0.000 + -0.110 |

Decision outcome kinds summed over seeds (refused = the environment refused the written action; malformed / unfinished = no action parsed):

| line | 03 | 09 | 15 | 21 | 27 | 33 | 39 | 45 | 51 | 57 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | solve 107, divergence 10, refused 3 | solve 106, refused 7, divergence 7 | solve 102, divergence 12, refused 6, revisit 1 | solve 108, divergence 7, refused 5, revisit 3 | solve 97, refused 22, divergence 1 | solve 82, refused 29, divergence 9 | solve 99, refused 13, divergence 8, revisit 1 | solve 87, refused 17, divergence 16, revisit 5 | solve 112, divergence 7, refused 1, revisit 1 | solve 109, refused 9, divergence 2 |
| fcr1g17 | solve 116, divergence 4 | solve 111, divergence 8, refused 1 | solve 107, divergence 10, refused 3, revisit 2 | solve 104, divergence 16, revisit 1 | solve 108, divergence 11, revisit 2, refused 1 | solve 109, divergence 10, refused 1 | solve 101, refused 10, divergence 9 | solve 118, divergence 2 | solve 111, divergence 6, refused 3, revisit 1 | solve 109, divergence 6, refused 5 |

Actions written on charged calls before the first feasible call (all charged calls if never feasible), summed over seeds:

| line | 03 | 09 | 15 | 21 | 27 | 33 | 39 | 45 | 51 | 57 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | none (feasible at call 0) | none (feasible at call 0) | SET_LE_RADIUS 2, SET_CAMBER 1 | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) |
| fcr1g17 | none (feasible at call 0) | none (feasible at call 0) | SET_CAMBER 2, MOVE_CP 2, SET_LE_RADIUS 1 | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) |

