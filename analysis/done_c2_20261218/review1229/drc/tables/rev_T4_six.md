| line | episodes | S_40 (se problems / se seeds) | feasible at 40 | ever feasible | median first feasible call | think at budget / decision | decisions |
|---|---|---|---|---|---|---|---|
| base9b | 30 | 0.348 (0.072 / 0.025) | 21/30 | 21/30 | 0 | 0.007 | 1369 |
| base27b | 30 | 0.782 (0.020 / 0.015) | 30/30 | 30/30 | 1.5 | 0.521 | 1562 |
| cs3 | 30 | 0.597 (0.035 / 0.023) | 29/30 | 29/30 | 0 | 0.077 | 1226 |
| fcr1g17 | 30 | 0.678 (0.023 / 0.015) | 30/30 | 30/30 | 0.5 | 0.086 | 1260 |
| cs4 | 30 | 0.656 (0.036 / 0.015) | 30/30 | 30/30 | 1.0 | 0.038 | 1517 |
| teacher | 30 | 0.792 (0.021 / 0.004) | 30/30 | 30/30 | 0.5 | 0.000 | 1284 |

S_40 per problem (mean over 3 seeds):

| line | 0018 | 0024 | 0025 | 0031 | 0044 | 0051 | 0057 | 0084 | 0091 | 0108 |
|---|---|---|---|---|---|---|---|---|---|---|
| base9b | 0.129 | 0.258 | 0.506 | 0.504 | 0.000 | 0.521 | 0.524 | 0.520 | 0.521 | 0.000 |
| base27b | 0.749 | 0.733 | 0.769 | 0.782 | 0.792 | 0.822 | 0.741 | 0.922 | 0.691 | 0.818 |
| cs3 | 0.659 | 0.627 | 0.618 | 0.595 | 0.533 | 0.569 | 0.658 | 0.758 | 0.622 | 0.328 |
| fcr1g17 | 0.661 | 0.635 | 0.696 | 0.663 | 0.713 | 0.611 | 0.705 | 0.836 | 0.697 | 0.565 |
| cs4 | 0.730 | 0.663 | 0.687 | 0.620 | 0.652 | 0.585 | 0.693 | 0.877 | 0.624 | 0.426 |
| teacher | 0.766 | 0.756 | 0.738 | 0.763 | 0.825 | 0.763 | 0.804 | 0.920 | 0.708 | 0.880 |

Feasible at call 40 (episodes / 3):

| line | 0018 | 0024 | 0025 | 0031 | 0044 | 0051 | 0057 | 0084 | 0091 | 0108 |
|---|---|---|---|---|---|---|---|---|---|---|
| base9b | 1 | 2 | 3 | 3 | 0 | 3 | 3 | 3 | 3 | 0 |
| base27b | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| cs3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 |
| fcr1g17 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| cs4 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| teacher | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |

Median first feasible call over episodes that reach one (all seeds' values in brackets; None = never):

| line | 0018 | 0024 | 0025 | 0031 | 0044 | 0051 | 0057 | 0084 | 0091 | 0108 |
|---|---|---|---|---|---|---|---|---|---|---|
| base9b | 14 (None,None,14) | 15.5 (10,None,21) | 0 (0,0,0) | 0 (0,0,0) | None (None,None,None) | 0 (0,0,0) | 0 (0,0,0) | 15 (25,12,15) | 0 (0,0,0) | None (None,None,None) |
| base27b | 3 (3,3,6) | 3 (3,3,4) | 0 (0,0,0) | 0 (0,0,0) | 10 (5,10,10) | 0 (0,0,0) | 0 (0,0,0) | 3 (4,3,3) | 0 (0,0,0) | 8 (12,5,8) |
| cs3 | 2 (4,2,2) | 6 (6,3,8) | 0 (0,0,0) | 0 (0,0,0) | 11 (11,8,34) | 0 (0,0,0) | 0 (0,0,0) | 11 (11,2,13) | 0 (0,0,0) | 16.5 (None,19,14) |
| fcr1g17 | 13 (3,13,14) | 3 (1,3,3) | 0 (0,0,0) | 0 (0,0,0) | 5 (5,5,14) | 0 (0,0,0) | 0 (0,0,0) | 4 (6,4,4) | 0 (0,0,0) | 13 (13,1,18) |
| cs4 | 3 (8,3,2) | 5 (5,6,2) | 0 (0,0,0) | 0 (0,0,0) | 10 (7,10,21) | 0 (0,0,0) | 0 (0,0,0) | 3 (2,4,3) | 0 (0,0,0) | 18 (18,14,22) |
| teacher | 1 (3,1,1) | 2 (3,1,2) | 0 (0,0,0) | 0 (0,0,0) | 3 (3,3,5) | 0 (0,0,0) | 0 (0,0,0) | 2 (2,3,2) | 0 (0,0,0) | 3 (4,3,2) |

Think budget reached per decision (forced close / decisions):

| line | 0018 | 0024 | 0025 | 0031 | 0044 | 0051 | 0057 | 0084 | 0091 | 0108 |
|---|---|---|---|---|---|---|---|---|---|---|
| base9b | 0.008 | 0.008 | 0.014 | 0.007 | 0.000 | 0.007 | 0.015 | 0.000 | 0.007 | 0.008 |
| base27b | 0.689 | 0.453 | 0.560 | 0.575 | 0.568 | 0.591 | 0.601 | 0.580 | 0.551 | 0.273 |
| cs3 | 0.042 | 0.000 | 0.008 | 0.039 | 0.185 | 0.065 | 0.000 | 0.050 | 0.016 | 0.375 |
| fcr1g17 | 0.033 | 0.033 | 0.065 | 0.025 | 0.154 | 0.157 | 0.058 | 0.018 | 0.033 | 0.296 |
| cs4 | 0.017 | 0.008 | 0.000 | 0.041 | 0.055 | 0.030 | 0.050 | 0.008 | 0.025 | 0.180 |
| teacher | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

| pair | d (se problems; se seeds) | (a) | (b) | W/L over problems |
|---|---|---|---|---|
| fcr1g17-cs3 | +0.081 (0.023; 0.031) | +0.038 (0.029; 0.024) | +0.043 (0.012; 0.020) | 10/0 |
| fcr1g17-base9b | +0.330 (0.066; 0.039) | +0.223 (0.087; 0.040) | +0.106 (0.023; 0.009) | 10/0 |
| base27b-fcr1g17 | +0.104 (0.024; 0.001) | +0.013 (0.008; 0.009) | +0.091 (0.023; 0.010) | 9/1 |
| teacher-fcr1g17 | +0.114 (0.026; 0.011) | +0.030 (0.014; 0.012) | +0.084 (0.020; 0.002) | 10/0 |
| cs4-cs3 | +0.059 (0.014; 0.011) | +0.026 (0.014; 0.017) | +0.033 (0.009; 0.007) | 10/0 |
| cs4-fcr1g17 | -0.022 (0.019; 0.026) | -0.005 (0.012; 0.006) | -0.017 (0.012; 0.021) | 3/7 |

Per problem pair split, d = (a) + (b), mean over seeds:

| pair | 0018 | 0024 | 0025 | 0031 | 0044 | 0051 | 0057 | 0084 | 0091 | 0108 |
|---|---|---|---|---|---|---|---|---|---|---|
| fcr1g17-cs3 | +0.002 = -0.081 + +0.083 | +0.008 = +0.031 + -0.024 | +0.077 = +0.000 + +0.077 | +0.068 = +0.000 + +0.068 | +0.180 = +0.122 + +0.058 | +0.042 = +0.000 + +0.042 | +0.047 = +0.000 + +0.047 | +0.077 = +0.051 + +0.027 | +0.076 = +0.000 + +0.076 | +0.237 = +0.260 + -0.023 |
| fcr1g17-base9b | +0.532 = +0.465 + +0.067 | +0.376 = +0.310 + +0.066 | +0.190 = +0.000 + +0.190 | +0.159 = +0.000 + +0.159 | +0.713 = +0.713 + +0.000 | +0.090 = +0.000 + +0.090 | +0.181 = +0.000 + +0.181 | +0.316 = +0.181 + +0.134 | +0.176 = +0.000 + +0.176 | +0.565 = +0.565 + +0.000 |
| base27b-fcr1g17 | +0.088 = +0.072 + +0.016 | +0.099 = -0.009 + +0.108 | +0.073 = +0.000 + +0.073 | +0.119 = +0.000 + +0.119 | +0.079 = +0.002 + +0.076 | +0.211 = +0.000 + +0.211 | +0.035 = +0.000 + +0.035 | +0.086 = +0.019 + +0.067 | -0.007 = +0.000 + -0.007 | +0.253 = +0.043 + +0.210 |
| teacher-fcr1g17 | +0.105 = +0.103 + +0.003 | +0.121 = +0.004 + +0.117 | +0.042 = +0.000 + +0.042 | +0.099 = +0.000 + +0.099 | +0.112 = +0.053 + +0.058 | +0.152 = +0.000 + +0.152 | +0.099 = +0.000 + +0.099 | +0.084 = +0.030 + +0.054 | +0.010 = +0.000 + +0.010 | +0.315 = +0.112 + +0.203 |
| cs4-cs3 | +0.071 = -0.015 + +0.086 | +0.036 = +0.018 + +0.018 | +0.069 = +0.000 + +0.069 | +0.025 = +0.000 + +0.025 | +0.120 = +0.066 + +0.054 | +0.016 = +0.000 + +0.016 | +0.035 = +0.000 + +0.035 | +0.119 = +0.085 + +0.034 | +0.002 = +0.000 + +0.002 | +0.098 = +0.108 + -0.010 |
| cs4-fcr1g17 | +0.070 = +0.071 + -0.001 | +0.029 = -0.018 + +0.047 | -0.008 = +0.000 + -0.008 | -0.043 = +0.000 + -0.043 | -0.061 = -0.050 + -0.010 | -0.026 = +0.000 + -0.026 | -0.012 = +0.000 + -0.012 | +0.041 = +0.022 + +0.019 | -0.074 = +0.000 + -0.074 | -0.138 = -0.073 + -0.065 |

Decision outcome kinds summed over seeds (refused = the environment refused the written action; malformed / unfinished = no action parsed):

| line | 0018 | 0024 | 0025 | 0031 | 0044 | 0051 | 0057 | 0084 | 0091 | 0108 |
|---|---|---|---|---|---|---|---|---|---|---|
| base9b | solve 61, refused 59, revisit 10 | solve 76, malformed 37, refused 7, revisit 7 | solve 105, revisit 18, refused 13, malformed 2 | solve 91, revisit 27, malformed 17, refused 12 | solve 72, refused 32, malformed 16, revisit 2 | solve 71, revisit 33, refused 28, malformed 21 | solve 68, refused 50, revisit 14, malformed 2 | solve 80, refused 34, revisit 21, malformed 6 | solve 93, revisit 31, refused 20, malformed 7 | refused 71, solve 32, malformed 17, revisit 6 |
| base27b | solve 93, refused 25, revisit 15, malformed 2 | solve 105, revisit 41, refused 13, malformed 2 | solve 97, refused 12, malformed 11, revisit 5 | solve 105, refused 8, revisit 7, malformed 7 | solve 94, revisit 26, refused 14, malformed 12 | solve 98, revisit 61, malformed 12, refused 10 | solve 99, revisit 38, refused 12, malformed 9 | solve 109, revisit 11, refused 9, malformed 2 | solve 104, refused 13, revisit 7, malformed 3 | revisit 158, solve 92, refused 14, malformed 7 |
| cs3 | solve 95, refused 25 | solve 94, refused 26, revisit 2 | solve 105, refused 15, revisit 3 | solve 94, refused 26, revisit 7 | solve 71, refused 49, revisit 4 | solve 92, refused 28, revisit 4 | solve 104, refused 16, revisit 2 | solve 93, refused 26, malformed 1 | solve 107, refused 11, revisit 4, malformed 2 | refused 72, solve 46, malformed 2 |
| fcr1g17 | solve 89, refused 31, revisit 2 | solve 108, refused 12, revisit 1 | solve 98, refused 21, revisit 3, malformed 1 | solve 87, refused 32, malformed 1 | solve 91, refused 26, malformed 3, revisit 3 | solve 92, refused 27, malformed 1, revisit 1 | solve 104, refused 16 | solve 106, revisit 44, refused 14 | solve 106, refused 14, revisit 1 | solve 73, refused 41, malformed 6, revisit 5 |
| cs4 | solve 91, refused 28, malformed 1, revisit 1 | solve 103, refused 17, revisit 1 | solve 99, refused 20, revisit 19, malformed 1 | solve 82, refused 38, revisit 26 | solve 94, revisit 45, refused 26 | solve 99, revisit 83, refused 16, malformed 4 | solve 93, refused 27, revisit 1 | revisit 147, solve 101, refused 12 | solve 100, refused 20 | solve 76, refused 42, revisit 2, malformed 2 |
| teacher | solve 115, refused 5 | solve 107, refused 12, malformed 1 | solve 109, refused 11, revisit 1 | solve 105, refused 15 | solve 102, refused 18 | solve 114, refused 6, revisit 1 | solve 113, refused 7, revisit 1 | solve 117, revisit 77, refused 3 | solve 112, refused 7, revisit 2, malformed 1 | solve 116, refused 4, revisit 2 |

Actions written on charged calls before the first feasible call (all charged calls if never feasible), summed over seeds:

| line | 0018 | 0024 | 0025 | 0031 | 0044 | 0051 | 0057 | 0084 | 0091 | 0108 |
|---|---|---|---|---|---|---|---|---|---|---|
| base9b | PLACE 173, REMOVE_SPREADER 78, ADD_SPREADER 71, SET_REGION_K 52, MOVE_SINK 36, ROTATE 2 | SET_REGION_K 90, ADD_SPREADER 57, REMOVE_SPREADER 27, MOVE_SINK 9 | none (feasible at call 0) | none (feasible at call 0) | ADD_SPREADER 178, REMOVE_SPREADER 142, SET_REGION_K 53, MOVE_SINK 12, PLACE 1 | none (feasible at call 0) | none (feasible at call 0) | ADD_SPREADER 41, REMOVE_SPREADER 20, PLACE 16, SET_REGION_K 13, MOVE_SINK 10 | none (feasible at call 0) | REMOVE_SPREADER 114, SET_REGION_K 90, PLACE 71, ADD_SPREADER 62, MOVE_SINK 2 |
| base27b | PLACE 78, ADD_SPREADER 29, MOVE_SINK 20, SET_REGION_K 16, ROTATE 10 | PLACE 35, ADD_SPREADER 26, SET_REGION_K 22, MOVE_SINK 2, REMOVE_SPREADER 2, ROTATE 1 | none (feasible at call 0) | none (feasible at call 0) | PLACE 85, ADD_SPREADER 35, ROTATE 17, SET_REGION_K 15, REMOVE_SPREADER 12, MOVE_SINK 10 | none (feasible at call 0) | none (feasible at call 0) | PLACE 49, MOVE_SINK 15, ROTATE 12, SET_REGION_K 6 | none (feasible at call 0) | PLACE 114, MOVE_SINK 32, ROTATE 13, SET_REGION_K 13, ADD_SPREADER 7, REMOVE_SPREADER 4 |
| cs3 | PLACE 48, ADD_SPREADER 46, SET_REGION_K 20, MOVE_SINK 16, ROTATE 2 | PLACE 45, SET_REGION_K 21, ADD_SPREADER 12, MOVE_SINK 7 | none (feasible at call 0) | none (feasible at call 0) | PLACE 231, ROTATE 97, ADD_SPREADER 50, SET_REGION_K 45, MOVE_SINK 7, REMOVE_SPREADER 6 | none (feasible at call 0) | none (feasible at call 0) | PLACE 132, ADD_SPREADER 32, MOVE_SINK 24, SET_REGION_K 16, ROTATE 7, REMOVE_SPREADER 7 | none (feasible at call 0) | PLACE 448, ADD_SPREADER 240, ROTATE 114, MOVE_SINK 102, REMOVE_SPREADER 17 |
| fcr1g17 | PLACE 196, SET_REGION_K 138, MOVE_SINK 50, ROTATE 12, ADD_SPREADER 12 | SET_REGION_K 21, PLACE 14, ADD_SPREADER 7, MOVE_SINK 1 | none (feasible at call 0) | none (feasible at call 0) | PLACE 96, ADD_SPREADER 44, MOVE_SINK 9, ROTATE 5 | none (feasible at call 0) | none (feasible at call 0) | PLACE 85, MOVE_SINK 22, ADD_SPREADER 15, SET_REGION_K 7 | none (feasible at call 0) | PLACE 188, ADD_SPREADER 123, SET_REGION_K 72, ROTATE 59, MOVE_SINK 36 |
| cs4 | PLACE 63, ROTATE 16, ADD_SPREADER 16, MOVE_SINK 12, SET_REGION_K 4 | ADD_SPREADER 47, SET_REGION_K 38, PLACE 36, MOVE_SINK 5, ROTATE 1 | none (feasible at call 0) | none (feasible at call 0) | PLACE 137, ADD_SPREADER 26, SET_REGION_K 25, ROTATE 8 | none (feasible at call 0) | none (feasible at call 0) | PLACE 49, MOVE_SINK 14, ADD_SPREADER 10, ROTATE 9, SET_REGION_K 2 | none (feasible at call 0) | PLACE 218, ADD_SPREADER 212, ROTATE 83, MOVE_SINK 40, SET_REGION_K 20, REMOVE_SPREADER 17 |
| teacher | PLACE 35, ADD_SPREADER 22, SET_REGION_K 16, MOVE_SINK 10, ROTATE 2 | SET_REGION_K 22, PLACE 15, MOVE_SINK 1 | none (feasible at call 0) | none (feasible at call 0) | PLACE 37, ADD_SPREADER 36, REMOVE_SPREADER 6, ROTATE 4, MOVE_SINK 1 | none (feasible at call 0) | none (feasible at call 0) | PLACE 37, MOVE_SINK 12, ADD_SPREADER 7, ROTATE 3, SET_REGION_K 1 | none (feasible at call 0) | PLACE 28, ADD_SPREADER 21, ROTATE 10, MOVE_SINK 8, REMOVE_SPREADER 2 |

