| line | episodes | S_40 (se problems / se seeds) | feasible at 40 | ever feasible | median first feasible call | think at budget / decision | decisions |
|---|---|---|---|---|---|---|---|
| cs3 | 210 | 0.637 (0.024 / 0.004) | 209/210 | 209/210 | 0 | 0.069 | 8424 |
| fcr1g17 | 210 | 0.652 (0.020 / 0.004) | 210/210 | 210/210 | 0.5 | 0.077 | 8422 |

S_40 per problem (mean over 21 seeds):

| line | bridge_0011 | bridge_0086 | bridge_0155 | bridge_0227 | cantilever_0118 | cantilever_0244 | cantilever_0259 | cantilever_0316 | tower_0243 | tower_0333 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | 0.641 | 0.575 | 0.524 | 0.632 | 0.709 | 0.740 | 0.692 | 0.680 | 0.517 | 0.660 |
| fcr1g17 | 0.640 | 0.584 | 0.544 | 0.644 | 0.690 | 0.741 | 0.726 | 0.697 | 0.589 | 0.666 |

Feasible at call 40 (episodes / 21):

| line | bridge_0011 | bridge_0086 | bridge_0155 | bridge_0227 | cantilever_0118 | cantilever_0244 | cantilever_0259 | cantilever_0316 | tower_0243 | tower_0333 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | 21 | 21 | 21 | 21 | 21 | 21 | 21 | 21 | 20 | 21 |
| fcr1g17 | 21 | 21 | 21 | 21 | 21 | 21 | 21 | 21 | 21 | 21 |

Median first feasible call over episodes that reach one (all seeds' values in brackets; None = never):

| line | bridge_0011 | bridge_0086 | bridge_0155 | bridge_0227 | cantilever_0118 | cantilever_0244 | cantilever_0259 | cantilever_0316 | tower_0243 | tower_0333 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | 0 (0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0) | 0 (0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0) | 8 (5,7,9,11,10,17,7,9,7,12,6,9,7,8,4,10,9,11,7,8,8) | 4 (2,7,6,5,6,5,3,4,3,4,7,4,3,2,2,7,8,5,4,7,2) | 5 (4,3,4,3,3,7,12,5,3,5,5,6,3,5,4,8,6,6,10,4,3) | 5 (7,7,6,4,5,5,4,6,3,5,4,5,4,5,7,6,8,4,4,4,5) | 0 (0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0) | 0 (0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0) | 6.0 (7,4,None,8,6,7,12,6,7,5,5,12,6,12,4,3,6,5,5,6,6) | 0 (0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0) |
| fcr1g17 | 0 (0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0) | 0 (0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0) | 7 (6,7,9,7,10,4,7,7,5,6,6,9,7,2,9,6,3,7,3,6,8) | 4 (3,5,2,4,5,2,3,4,3,5,3,3,4,3,3,3,4,5,5,4,5) | 3 (4,5,4,3,2,3,3,2,2,3,5,3,6,3,4,2,3,6,5,2,3) | 4 (4,4,6,4,6,4,4,5,5,5,4,3,4,4,1,5,5,12,2,7,4) | 0 (0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0) | 0 (0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0) | 3 (3,3,3,2,8,5,3,4,2,5,6,7,3,2,7,4,3,3,5,3,4) | 0 (0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0) |

Think budget reached per decision (forced close / decisions):

| line | bridge_0011 | bridge_0086 | bridge_0155 | bridge_0227 | cantilever_0118 | cantilever_0244 | cantilever_0259 | cantilever_0316 | tower_0243 | tower_0333 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | 0.071 | 0.073 | 0.063 | 0.062 | 0.049 | 0.071 | 0.080 | 0.078 | 0.064 | 0.076 |
| fcr1g17 | 0.087 | 0.097 | 0.052 | 0.060 | 0.076 | 0.076 | 0.097 | 0.078 | 0.077 | 0.064 |

| pair | d (se problems; se seeds) | (a) | (b) | W/L over problems |
|---|---|---|---|---|
| fcr1g17-cs3 | +0.015 (0.008; 0.005) | +0.010 (0.005; 0.003) | +0.005 (0.006; 0.004) | 8/2 |

Per problem pair split, d = (a) + (b), mean over seeds:

| pair | bridge_0011 | bridge_0086 | bridge_0155 | bridge_0227 | cantilever_0118 | cantilever_0244 | cantilever_0259 | cantilever_0316 | tower_0243 | tower_0333 |
|---|---|---|---|---|---|---|---|---|---|---|
| fcr1g17-cs3 | -0.002 = +0.000 + -0.002 | +0.009 = +0.000 + +0.009 | +0.020 = +0.022 + -0.002 | +0.013 = +0.007 + +0.005 | -0.019 = +0.019 + -0.038 | +0.001 = +0.005 + -0.004 | +0.034 = +0.000 + +0.034 | +0.016 = +0.000 + +0.016 | +0.071 = +0.052 + +0.019 | +0.007 = +0.000 + +0.007 |

Decision outcome kinds summed over seeds (refused = the environment refused the written action; malformed / unfinished = no action parsed):

| line | bridge_0011 | bridge_0086 | bridge_0155 | bridge_0227 | cantilever_0118 | cantilever_0244 | cantilever_0259 | cantilever_0316 | tower_0243 | tower_0333 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | solve 799, malformed 23, refused 18, revisit 3 | solve 819, refused 9, malformed 9, divergence 3, revisit 1 | solve 814, refused 24, revisit 3, malformed 2 | solve 827, refused 13, revisit 2 | solve 815, refused 18, malformed 7, revisit 3 | solve 813, refused 14, malformed 11, divergence 2 | solve 784, divergence 22, refused 21, malformed 13, revisit 1 | solve 802, malformed 21, refused 9, divergence 8, revisit 4 | solve 761, malformed 63, refused 13, revisit 6, divergence 3 | solve 804, malformed 25, refused 11, revisit 1 |
| fcr1g17 | solve 824, refused 12, malformed 4, revisit 2 | solve 820, malformed 14, refused 6, revisit 2 | solve 819, refused 16, malformed 5, revisit 1 | solve 833, revisit 4, refused 4, malformed 3 | solve 834, refused 6 | solve 795, malformed 30, refused 15, revisit 2 | solve 819, malformed 8, divergence 7, refused 6, revisit 3 | solve 823, malformed 11, refused 5, revisit 5, divergence 1 | solve 831, refused 5, malformed 3, revisit 2, divergence 1 | solve 827, malformed 11, refused 2, revisit 1 |

Actions written on charged calls before the first feasible call (all charged calls if never feasible), summed over seeds:

| line | bridge_0011 | bridge_0086 | bridge_0155 | bridge_0227 | cantilever_0118 | cantilever_0244 | cantilever_0259 | cantilever_0316 | tower_0243 | tower_0333 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | none (feasible at call 0) | none (feasible at call 0) | SET_RADIUS 780, MOVE_JOINT 225, SET_MATERIAL 88, INSTALL_MEMBER 4 | SET_RADIUS 427, SET_MATERIAL 129, MOVE_JOINT 88 | MOVE_JOINT 836, SET_RADIUS 308, SET_MATERIAL 28, INSTALL_MEMBER 25 | SET_RADIUS 585, MOVE_JOINT 542, INSTALL_MEMBER 32, SET_MATERIAL 16 | none (feasible at call 0) | none (feasible at call 0) | SET_RADIUS 805, SET_MATERIAL 311, MOVE_JOINT 160, INSTALL_MEMBER 96, REMOVE_MEMBER 4 | none (feasible at call 0) |
| fcr1g17 | none (feasible at call 0) | none (feasible at call 0) | SET_RADIUS 570, MOVE_JOINT 148, SET_MATERIAL 56, INSTALL_MEMBER 8 | SET_RADIUS 224, MOVE_JOINT 120, SET_MATERIAL 72, INSTALL_MEMBER 6 | MOVE_JOINT 362, SET_RADIUS 262, SET_MATERIAL 54, INSTALL_MEMBER 25 | MOVE_JOINT 564, SET_RADIUS 546, SET_MATERIAL 33, INSTALL_MEMBER 28 | none (feasible at call 0) | none (feasible at call 0) | SET_RADIUS 451, SET_MATERIAL 128, MOVE_JOINT 124, INSTALL_MEMBER 73 | none (feasible at call 0) |

