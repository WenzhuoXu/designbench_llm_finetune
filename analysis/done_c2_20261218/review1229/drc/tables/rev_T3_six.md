| line | episodes | S_40 (se problems / se seeds) | feasible at 40 | ever feasible | median first feasible call | think at budget / decision | decisions |
|---|---|---|---|---|---|---|---|
| base9b | 30 | 0.425 (0.036 / 0.032) | 28/30 | 28/30 | 0.0 | 0.012 | 1247 |
| base27b | 30 | 0.647 (0.034 / 0.018) | 29/30 | 29/30 | 0 | 0.604 | 1380 |
| cs3 | 30 | 0.633 (0.036 / 0.018) | 29/30 | 29/30 | 0 | 0.068 | 1202 |
| fcr1g17 | 30 | 0.656 (0.025 / 0.005) | 30/30 | 30/30 | 1.0 | 0.074 | 1201 |
| cs4 | 30 | 0.625 (0.022 / 0.008) | 30/30 | 30/30 | 1.5 | 0.033 | 1293 |
| teacher | 30 | 0.696 (0.018 / 0.011) | 30/30 | 30/30 | 1.0 | 0.000 | 1211 |

S_40 per problem (mean over 3 seeds):

| line | bridge_0011 | bridge_0086 | bridge_0155 | bridge_0227 | cantilever_0118 | cantilever_0244 | cantilever_0259 | cantilever_0316 | tower_0243 | tower_0333 |
|---|---|---|---|---|---|---|---|---|---|---|
| base9b | 0.500 | 0.512 | 0.354 | 0.392 | 0.466 | 0.238 | 0.502 | 0.542 | 0.240 | 0.508 |
| base27b | 0.652 | 0.584 | 0.596 | 0.715 | 0.699 | 0.761 | 0.714 | 0.677 | 0.378 | 0.694 |
| cs3 | 0.645 | 0.577 | 0.579 | 0.630 | 0.791 | 0.717 | 0.684 | 0.684 | 0.359 | 0.660 |
| fcr1g17 | 0.663 | 0.598 | 0.521 | 0.625 | 0.666 | 0.832 | 0.689 | 0.678 | 0.612 | 0.675 |
| cs4 | 0.574 | 0.598 | 0.493 | 0.582 | 0.726 | 0.689 | 0.653 | 0.678 | 0.607 | 0.653 |
| teacher | 0.710 | 0.615 | 0.604 | 0.650 | 0.748 | 0.758 | 0.759 | 0.731 | 0.678 | 0.705 |

Feasible at call 40 (episodes / 3):

| line | bridge_0011 | bridge_0086 | bridge_0155 | bridge_0227 | cantilever_0118 | cantilever_0244 | cantilever_0259 | cantilever_0316 | tower_0243 | tower_0333 |
|---|---|---|---|---|---|---|---|---|---|---|
| base9b | 3 | 3 | 3 | 3 | 3 | 2 | 3 | 3 | 2 | 3 |
| base27b | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 | 3 |
| cs3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 | 3 |
| fcr1g17 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| cs4 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| teacher | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |

Median first feasible call over episodes that reach one (all seeds' values in brackets; None = never):

| line | bridge_0011 | bridge_0086 | bridge_0155 | bridge_0227 | cantilever_0118 | cantilever_0244 | cantilever_0259 | cantilever_0316 | tower_0243 | tower_0333 |
|---|---|---|---|---|---|---|---|---|---|---|
| base9b | 0 (0,0,0) | 0 (0,0,0) | 19 (21,19,13) | 7 (7,5,28) | 10 (10,9,17) | 18.5 (14,23,None) | 0 (0,0,0) | 0 (0,0,0) | 17.0 (18,16,None) | 0 (0,0,0) |
| base27b | 0 (0,0,0) | 0 (0,0,0) | 7 (7,6,7) | 2 (2,4,2) | 5 (5,16,5) | 7 (8,7,6) | 0 (0,0,0) | 0 (0,0,0) | 17.5 (10,25,None) | 0 (0,0,0) |
| cs3 | 0 (0,0,0) | 0 (0,0,0) | 7 (5,7,9) | 6 (2,7,6) | 4 (4,3,4) | 7 (7,7,6) | 0 (0,0,0) | 0 (0,0,0) | 5.5 (7,4,None) | 0 (0,0,0) |
| fcr1g17 | 0 (0,0,0) | 0 (0,0,0) | 7 (6,7,9) | 3 (3,5,2) | 4 (4,5,4) | 4 (4,4,6) | 0 (0,0,0) | 0 (0,0,0) | 3 (3,3,3) | 0 (0,0,0) |
| cs4 | 0 (0,0,0) | 0 (0,0,0) | 9 (8,9,13) | 4 (4,7,3) | 4 (4,4,4) | 4 (5,3,4) | 0 (0,0,0) | 0 (0,0,0) | 5 (4,5,5) | 0 (0,0,0) |
| teacher | 0 (0,0,0) | 0 (0,0,0) | 5 (5,6,3) | 4 (2,5,4) | 3 (3,4,3) | 3 (3,5,3) | 0 (0,0,0) | 0 (0,0,0) | 4 (4,2,4) | 0 (0,0,0) |

Think budget reached per decision (forced close / decisions):

| line | bridge_0011 | bridge_0086 | bridge_0155 | bridge_0227 | cantilever_0118 | cantilever_0244 | cantilever_0259 | cantilever_0316 | tower_0243 | tower_0333 |
|---|---|---|---|---|---|---|---|---|---|---|
| base9b | 0.024 | 0.000 | 0.000 | 0.000 | 0.008 | 0.008 | 0.016 | 0.025 | 0.016 | 0.024 |
| base27b | 0.514 | 0.689 | 0.500 | 0.525 | 0.769 | 0.570 | 0.627 | 0.504 | 0.858 | 0.579 |
| cs3 | 0.058 | 0.067 | 0.075 | 0.042 | 0.033 | 0.083 | 0.075 | 0.099 | 0.033 | 0.117 |
| fcr1g17 | 0.058 | 0.091 | 0.058 | 0.025 | 0.058 | 0.075 | 0.150 | 0.083 | 0.083 | 0.058 |
| cs4 | 0.008 | 0.032 | 0.008 | 0.008 | 0.025 | 0.040 | 0.075 | 0.033 | 0.030 | 0.075 |
| teacher | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

| pair | d (se problems; se seeds) | (a) | (b) | W/L over problems |
|---|---|---|---|---|
| fcr1g17-cs3 | +0.024 (0.032; 0.014) | +0.025 (0.022; 0.021) | -0.002 (0.017; 0.013) | 6/4 |
| fcr1g17-base9b | +0.231 (0.047; 0.027) | +0.098 (0.045; 0.044) | +0.132 (0.014; 0.017) | 10/0 |
| base27b-fcr1g17 | -0.009 (0.029; 0.014) | -0.037 (0.031; 0.014) | +0.027 (0.014; 0.002) | 5/5 |
| teacher-fcr1g17 | +0.040 (0.015; 0.008) | +0.004 (0.003; 0.002) | +0.036 (0.015; 0.009) | 9/1 |
| cs4-cs3 | -0.007 (0.030; 0.025) | +0.022 (0.022; 0.022) | -0.029 (0.011; 0.017) | 2/8 |
| cs4-fcr1g17 | -0.031 (0.017; 0.010) | -0.004 (0.003; 0.000) | -0.027 (0.018; 0.010) | 2/8 |

Per problem pair split, d = (a) + (b), mean over seeds:

| pair | bridge_0011 | bridge_0086 | bridge_0155 | bridge_0227 | cantilever_0118 | cantilever_0244 | cantilever_0259 | cantilever_0316 | tower_0243 | tower_0333 |
|---|---|---|---|---|---|---|---|---|---|---|
| fcr1g17-cs3 | +0.018 = +0.000 + +0.018 | +0.021 = +0.000 + +0.021 | -0.057 = -0.003 + -0.054 | -0.005 = +0.015 + -0.020 | -0.125 = -0.008 + -0.117 | +0.115 = +0.025 + +0.091 | +0.005 = +0.000 + +0.005 | -0.005 = +0.000 + -0.005 | +0.254 = +0.225 + +0.028 | +0.015 = +0.000 + +0.015 |
| fcr1g17-base9b | +0.163 = +0.000 + +0.163 | +0.086 = +0.000 + +0.086 | +0.167 = +0.097 + +0.070 | +0.233 = +0.104 + +0.129 | +0.200 = +0.073 + +0.127 | +0.594 = +0.407 + +0.187 | +0.187 = +0.000 + +0.187 | +0.137 = +0.000 + +0.137 | +0.372 = +0.302 + +0.070 | +0.167 = +0.000 + +0.167 |
| base27b-fcr1g17 | -0.010 = +0.000 + -0.010 | -0.015 = +0.000 + -0.015 | +0.075 = +0.007 + +0.068 | +0.089 = +0.008 + +0.082 | +0.033 = -0.040 + +0.073 | -0.071 = -0.029 + -0.042 | +0.025 = +0.000 + +0.025 | -0.002 = +0.000 + -0.002 | -0.234 = -0.311 + +0.076 | +0.018 = +0.000 + +0.018 |
| teacher-fcr1g17 | +0.047 = +0.000 + +0.047 | +0.017 = +0.000 + +0.017 | +0.083 = +0.025 + +0.058 | +0.025 = -0.003 + +0.028 | +0.081 = +0.011 + +0.070 | -0.075 = +0.010 + -0.084 | +0.070 = +0.000 + +0.070 | +0.052 = +0.000 + +0.052 | +0.066 = -0.002 + +0.068 | +0.029 = +0.000 + +0.029 |
| cs4-cs3 | -0.071 = +0.000 + -0.071 | +0.021 = +0.000 + +0.021 | -0.086 = -0.029 + -0.057 | -0.048 = +0.003 + -0.051 | -0.065 = -0.004 + -0.061 | -0.028 = +0.027 + -0.055 | -0.031 = +0.000 + -0.031 | -0.006 = +0.000 + -0.006 | +0.249 = +0.219 + +0.029 | -0.008 = +0.000 + -0.008 |
| cs4-fcr1g17 | -0.089 = +0.000 + -0.089 | +0.000 = +0.000 + +0.000 | -0.029 = -0.024 + -0.004 | -0.043 = -0.013 + -0.031 | +0.060 = +0.004 + +0.056 | -0.143 = +0.005 + -0.148 | -0.036 = +0.000 + -0.036 | -0.000 = +0.000 + -0.000 | -0.005 = -0.015 + +0.010 | -0.023 = +0.000 + -0.023 |

Decision outcome kinds summed over seeds (refused = the environment refused the written action; malformed / unfinished = no action parsed):

| line | bridge_0011 | bridge_0086 | bridge_0155 | bridge_0227 | cantilever_0118 | cantilever_0244 | cantilever_0259 | cantilever_0316 | tower_0243 | tower_0333 |
|---|---|---|---|---|---|---|---|---|---|---|
| base9b | solve 110, malformed 6, refused 4, revisit 4 | solve 114, revisit 9, refused 5, malformed 1 | solve 115, refused 5, revisit 1 | solve 98, refused 19, revisit 8, malformed 3 | solve 115, revisit 9, refused 4, malformed 1 | solve 85, refused 33, malformed 2, revisit 2 | solve 92, refused 23, malformed 5, revisit 3 | solve 101, malformed 13, refused 6, revisit 1 | solve 88, malformed 27, revisit 6, refused 5 | solve 70, malformed 45, refused 5, revisit 4 |
| base27b | solve 98, revisit 22, malformed 18, refused 4 | solve 90, malformed 28, revisit 2, refused 2 | solve 111, revisit 32, malformed 5, refused 4 | solve 113, revisit 42, malformed 4, refused 3 | solve 85, malformed 30, refused 5, revisit 1 | solve 106, revisit 45, malformed 11, refused 3 | solve 100, revisit 22, malformed 17, refused 3 | solve 97, malformed 21, revisit 13, refused 1, divergence 1 | malformed 62, solve 56, refused 2 | solve 114, malformed 6, revisit 1 |
| cs3 | solve 112, malformed 6, refused 2, revisit 1 | solve 119, refused 1 | solve 115, refused 5 | solve 118, refused 2 | solve 114, refused 6 | solve 118, malformed 1, refused 1 | solve 107, divergence 8, refused 5 | solve 115, refused 3, divergence 2, revisit 1 | solve 86, malformed 34 | solve 111, malformed 7, refused 2 |
| fcr1g17 | solve 118, refused 2 | solve 118, refused 1, revisit 1, malformed 1 | solve 117, refused 3 | solve 119, malformed 1 | solve 120 | solve 117, refused 3 | solve 117, refused 2, malformed 1 | solve 111, malformed 8, refused 1 | solve 120 | solve 116, malformed 4 |
| cs4 | solve 119, refused 1 | solve 119, revisit 4, refused 1 | solve 116, refused 4 | solve 120, revisit 1 | solve 115, divergence 3, revisit 2, malformed 1, refused 1 | solve 117, revisit 4, refused 2, divergence 1 | solve 116, divergence 2, malformed 1, refused 1 | solve 118, divergence 2, revisit 2 | solve 118, revisit 81, divergence 1 | solve 118, malformed 1, refused 1 |
| teacher | solve 120 | solve 120 | solve 120 | solve 120 | solve 120, revisit 1 | solve 120 | solve 120, revisit 9 | solve 120, revisit 1 | solve 120 | solve 120 |

Actions written on charged calls before the first feasible call (all charged calls if never feasible), summed over seeds:

| line | bridge_0011 | bridge_0086 | bridge_0155 | bridge_0227 | cantilever_0118 | cantilever_0244 | cantilever_0259 | cantilever_0316 | tower_0243 | tower_0333 |
|---|---|---|---|---|---|---|---|---|---|---|
| base9b | none (feasible at call 0) | none (feasible at call 0) | SET_RADIUS 102, INSTALL_MEMBER 55, SET_MATERIAL 32, REMOVE_MEMBER 20, MOVE_JOINT 2 | INSTALL_MEMBER 74, SET_RADIUS 37, SET_MATERIAL 29, REMOVE_MEMBER 11 | INSTALL_MEMBER 65, SET_RADIUS 58, MOVE_JOINT 20, REMOVE_MEMBER 8, SET_MATERIAL 2 | INSTALL_MEMBER 187, SET_RADIUS 100, MOVE_JOINT 4, REMOVE_MEMBER 4, SET_MATERIAL 2 | none (feasible at call 0) | none (feasible at call 0) | INSTALL_MEMBER 67, SET_MATERIAL 50, SET_RADIUS 37, REMOVE_MEMBER 24 | none (feasible at call 0) |
| base27b | none (feasible at call 0) | none (feasible at call 0) | SET_RADIUS 129, MOVE_JOINT 52, SET_MATERIAL 10 | SET_RADIUS 67, SET_MATERIAL 35, MOVE_JOINT 16, REMOVE_MEMBER 1 | MOVE_JOINT 156, SET_RADIUS 96, SET_MATERIAL 23 | SET_RADIUS 168, MOVE_JOINT 116, SET_MATERIAL 26, INSTALL_MEMBER 4 | none (feasible at call 0) | none (feasible at call 0) | SET_RADIUS 206, SET_MATERIAL 81, MOVE_JOINT 80 | none (feasible at call 0) |
| cs3 | none (feasible at call 0) | none (feasible at call 0) | SET_RADIUS 71, MOVE_JOINT 25, SET_MATERIAL 7 | SET_RADIUS 14, MOVE_JOINT 12, SET_MATERIAL 11 | MOVE_JOINT 100, SET_RADIUS 33 | SET_RADIUS 105, MOVE_JOINT 40, INSTALL_MEMBER 12, SET_MATERIAL 2 | none (feasible at call 0) | none (feasible at call 0) | MOVE_JOINT 104, SET_RADIUS 80, SET_MATERIAL 36, INSTALL_MEMBER 20 | none (feasible at call 0) |
| fcr1g17 | none (feasible at call 0) | none (feasible at call 0) | SET_RADIUS 108, MOVE_JOINT 48, SET_MATERIAL 12 | SET_RADIUS 43, MOVE_JOINT 16, SET_MATERIAL 11 | SET_RADIUS 78, MOVE_JOINT 40, SET_MATERIAL 6, INSTALL_MEMBER 5 | MOVE_JOINT 80, SET_RADIUS 52, SET_MATERIAL 1 | none (feasible at call 0) | none (feasible at call 0) | SET_RADIUS 44, SET_MATERIAL 17, INSTALL_MEMBER 4 | none (feasible at call 0) |
| cs4 | none (feasible at call 0) | none (feasible at call 0) | SET_RADIUS 121, MOVE_JOINT 50, SET_MATERIAL 7 | SET_RADIUS 39, MOVE_JOINT 24, SET_MATERIAL 9 | MOVE_JOINT 100, SET_RADIUS 38, SET_MATERIAL 2 | SET_RADIUS 94, MOVE_JOINT 80, INSTALL_MEMBER 5, SET_MATERIAL 3 | none (feasible at call 0) | none (feasible at call 0) | SET_RADIUS 51, MOVE_JOINT 40, SET_MATERIAL 15 | none (feasible at call 0) |
| teacher | none (feasible at call 0) | none (feasible at call 0) | SET_RADIUS 63, MOVE_JOINT 28, SET_MATERIAL 6 | SET_RADIUS 38, MOVE_JOINT 12, SET_MATERIAL 9 | MOVE_JOINT 60, SET_RADIUS 39, SET_MATERIAL 3 | SET_RADIUS 112, MOVE_JOINT 20, INSTALL_MEMBER 13, SET_MATERIAL 3 | none (feasible at call 0) | none (feasible at call 0) | MOVE_JOINT 44, SET_RADIUS 35, SET_MATERIAL 14 | none (feasible at call 0) |

