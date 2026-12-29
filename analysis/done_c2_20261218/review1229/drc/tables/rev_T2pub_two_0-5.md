| line | episodes | S_40 (se problems / se seeds) | feasible at 40 | ever feasible | median first feasible call | think at budget / decision | decisions |
|---|---|---|---|---|---|---|---|
| cs3 | 60 | 0.700 (0.014 / 0.004) | 60/60 | 60/60 | 0.0 | 0.005 | 2418 |
| fcr1g17 | 60 | 0.731 (0.017 / 0.015) | 60/60 | 60/60 | 0.0 | 0.007 | 2407 |

S_40 per problem (mean over 6 seeds):

| line | 03 | 09 | 15 | 21 | 27 | 33 | 39 | 45 | 51 | 57 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | 0.703 | 0.719 | 0.694 | 0.747 | 0.726 | 0.608 | 0.700 | 0.641 | 0.731 | 0.728 |
| fcr1g17 | 0.793 | 0.811 | 0.783 | 0.768 | 0.709 | 0.686 | 0.679 | 0.725 | 0.689 | 0.666 |

Feasible at call 40 (episodes / 6):

| line | 03 | 09 | 15 | 21 | 27 | 33 | 39 | 45 | 51 | 57 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | 6 | 6 | 6 | 6 | 6 | 6 | 6 | 6 | 6 | 6 |
| fcr1g17 | 6 | 6 | 6 | 6 | 6 | 6 | 6 | 6 | 6 | 6 |

Median first feasible call over episodes that reach one (all seeds' values in brackets; None = never):

| line | 03 | 09 | 15 | 21 | 27 | 33 | 39 | 45 | 51 | 57 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | 0.0 (0,0,0,0,0,0) | 0.0 (0,0,0,0,0,0) | 1.0 (2,1,2,1,1,1) | 0.0 (0,0,0,0,0,0) | 0.0 (0,0,0,0,0,0) | 0.0 (0,0,0,0,0,0) | 0.0 (0,0,0,0,0,0) | 0.0 (0,0,0,0,0,0) | 0.0 (0,0,0,0,0,0) | 0.0 (0,0,0,0,0,0) |
| fcr1g17 | 0.0 (0,0,0,0,0,0) | 0.0 (0,0,0,0,0,0) | 1.0 (1,1,1,1,1,1) | 0.0 (0,0,0,0,0,0) | 0.0 (0,0,0,0,0,0) | 0.0 (0,0,0,0,0,0) | 0.0 (0,0,0,0,0,0) | 0.0 (0,0,0,0,0,0) | 0.0 (0,0,0,0,0,0) | 0.0 (0,0,0,0,0,0) |

Think budget reached per decision (forced close / decisions):

| line | 03 | 09 | 15 | 21 | 27 | 33 | 39 | 45 | 51 | 57 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | 0.004 | 0.013 | 0.004 | 0.004 | 0.004 | 0.000 | 0.004 | 0.000 | 0.004 | 0.008 |
| fcr1g17 | 0.017 | 0.000 | 0.008 | 0.004 | 0.000 | 0.004 | 0.008 | 0.004 | 0.000 | 0.021 |

| pair | d (se problems; se seeds) | (a) | (b) | W/L over problems |
|---|---|---|---|---|
| fcr1g17-cs3 | +0.031 (0.020; 0.016) | +0.000 (0.000; 0.000) | +0.031 (0.020; 0.016) | 6/4 |

Per problem pair split, d = (a) + (b), mean over seeds:

| pair | 03 | 09 | 15 | 21 | 27 | 33 | 39 | 45 | 51 | 57 |
|---|---|---|---|---|---|---|---|---|---|---|
| fcr1g17-cs3 | +0.089 = +0.000 + +0.089 | +0.092 = +0.000 + +0.092 | +0.089 = +0.003 + +0.086 | +0.021 = +0.000 + +0.021 | -0.018 = +0.000 + -0.018 | +0.078 = +0.000 + +0.078 | -0.021 = +0.000 + -0.021 | +0.084 = +0.000 + +0.084 | -0.042 = +0.000 + -0.042 | -0.062 = +0.000 + -0.062 |

Decision outcome kinds summed over seeds (refused = the environment refused the written action; malformed / unfinished = no action parsed):

| line | 03 | 09 | 15 | 21 | 27 | 33 | 39 | 45 | 51 | 57 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | solve 219, divergence 17, refused 4 | solve 213, refused 13, divergence 13, malformed 1 | solve 205, divergence 22, refused 13, revisit 1 | solve 217, divergence 13, refused 10, revisit 5 | solve 199, refused 35, divergence 6 | solve 168, refused 53, divergence 19, revisit 1 | solve 187, refused 40, divergence 13, revisit 1 | solve 180, refused 41, divergence 19, revisit 8 | solve 200, refused 20, divergence 20, revisit 1 | solve 198, refused 36, divergence 6, revisit 1 |
| fcr1g17 | solve 222, divergence 15, refused 3 | solve 223, divergence 14, refused 2, malformed 1 | solve 219, divergence 16, refused 5, revisit 2 | solve 210, divergence 29, refused 1, revisit 1 | solve 217, divergence 20, refused 3, revisit 3 | solve 221, divergence 16, refused 3 | solve 208, divergence 20, refused 12 | solve 224, divergence 15, refused 1 | solve 216, refused 12, divergence 12, revisit 1 | solve 223, divergence 10, refused 7 |

Actions written on charged calls before the first feasible call (all charged calls if never feasible), summed over seeds:

| line | 03 | 09 | 15 | 21 | 27 | 33 | 39 | 45 | 51 | 57 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | none (feasible at call 0) | none (feasible at call 0) | SET_LE_RADIUS 4, SET_CAMBER 3, MOVE_CP 2 | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) |
| fcr1g17 | none (feasible at call 0) | none (feasible at call 0) | SET_CAMBER 4, MOVE_CP 2, SCALE_THICKNESS 1, SET_LE_RADIUS 1 | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) |

