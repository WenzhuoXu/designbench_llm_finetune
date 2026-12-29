| line | episodes | S_40 (se problems / se seeds) | feasible at 40 | ever feasible | median first feasible call | think at budget / decision | decisions |
|---|---|---|---|---|---|---|---|
| cs3 | 90 | 0.583 (0.043 / 0.014) | 86/90 | 86/90 | 0.0 | 0.063 | 3666 |
| fcr1g17 | 90 | 0.677 (0.022 / 0.008) | 90/90 | 90/90 | 0.5 | 0.082 | 3798 |

S_40 per problem (mean over 9 seeds):

| line | 0018 | 0024 | 0025 | 0031 | 0044 | 0051 | 0057 | 0084 | 0091 | 0108 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | 0.633 | 0.655 | 0.634 | 0.588 | 0.479 | 0.579 | 0.638 | 0.756 | 0.614 | 0.255 |
| fcr1g17 | 0.665 | 0.653 | 0.671 | 0.654 | 0.707 | 0.620 | 0.709 | 0.845 | 0.665 | 0.586 |

Feasible at call 40 (episodes / 9):

| line | 0018 | 0024 | 0025 | 0031 | 0044 | 0051 | 0057 | 0084 | 0091 | 0108 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | 9 | 9 | 9 | 9 | 8 | 9 | 9 | 9 | 9 | 6 |
| fcr1g17 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 |

Median first feasible call over episodes that reach one (all seeds' values in brackets; None = never):

| line | 0018 | 0024 | 0025 | 0031 | 0044 | 0051 | 0057 | 0084 | 0091 | 0108 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | 4 (4,2,2,4,2,6,10,5,16) | 6 (6,3,8,6,4,4,15,6,2) | 0 (0,0,0,0,0,0,0,0,0) | 0 (0,0,0,0,0,0,0,0,0) | 10.5 (11,8,34,31,21,7,10,9,None) | 0 (0,0,0,0,0,0,0,0,0) | 0 (0,0,0,0,0,0,0,0,0) | 6 (11,2,13,10,29,6,4,6,4) | 0 (0,0,0,0,0,0,0,0,0) | 24.5 (None,19,14,30,40,None,36,9,None) |
| fcr1g17 | 10 (3,13,14,2,10,13,1,3,10) | 3 (1,3,3,6,2,2,6,12,7) | 0 (0,0,0,0,0,0,0,0,0) | 0 (0,0,0,0,0,0,0,0,0) | 6 (5,5,14,6,6,17,5,13,10) | 0 (0,0,0,0,0,0,0,0,0) | 0 (0,0,0,0,0,0,0,0,0) | 5 (6,4,4,5,1,7,5,3,5) | 0 (0,0,0,0,0,0,0,0,0) | 13 (13,1,18,4,37,17,11,15,5) |

Think budget reached per decision (forced close / decisions):

| line | 0018 | 0024 | 0025 | 0031 | 0044 | 0051 | 0057 | 0084 | 0091 | 0108 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | 0.027 | 0.000 | 0.019 | 0.027 | 0.150 | 0.057 | 0.016 | 0.033 | 0.014 | 0.288 |
| fcr1g17 | 0.049 | 0.022 | 0.032 | 0.019 | 0.185 | 0.124 | 0.066 | 0.028 | 0.045 | 0.233 |

| pair | d (se problems; se seeds) | (a) | (b) | W/L over problems |
|---|---|---|---|---|
| fcr1g17-cs3 | +0.094 (0.033; 0.017) | +0.053 (0.033; 0.017) | +0.041 (0.008; 0.009) | 9/1 |

Per problem pair split, d = (a) + (b), mean over seeds:

| pair | 0018 | 0024 | 0025 | 0031 | 0044 | 0051 | 0057 | 0084 | 0091 | 0108 |
|---|---|---|---|---|---|---|---|---|---|---|
| fcr1g17-cs3 | +0.032 = -0.022 + +0.054 | -0.001 = +0.014 + -0.016 | +0.036 = +0.000 + +0.036 | +0.066 = +0.000 + +0.066 | +0.228 = +0.167 + +0.061 | +0.041 = +0.000 + +0.041 | +0.070 = +0.000 + +0.070 | +0.089 = +0.070 + +0.019 | +0.051 = +0.000 + +0.051 | +0.331 = +0.302 + +0.028 |

Decision outcome kinds summed over seeds (refused = the environment refused the written action; malformed / unfinished = no action parsed):

| line | 0018 | 0024 | 0025 | 0031 | 0044 | 0051 | 0057 | 0084 | 0091 | 0108 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | solve 256, refused 104, revisit 4 | solve 294, refused 54, malformed 12, revisit 4 | solve 302, refused 57, revisit 10, malformed 1 | solve 238, refused 121, revisit 12, malformed 1 | solve 201, refused 156, revisit 6, malformed 3 | solve 267, refused 91, revisit 8, malformed 2 | solve 248, refused 111, revisit 7, malformed 1 | solve 264, refused 73, malformed 23, revisit 2 | solve 306, refused 51, revisit 8, malformed 3 | refused 212, solve 143, malformed 5, revisit 5 |
| fcr1g17 | solve 268, refused 92, revisit 10 | solve 329, refused 31, revisit 1 | solve 315, refused 44, revisit 11, malformed 1 | solve 284, refused 75, revisit 4, malformed 1 | solve 268, refused 84, malformed 8, revisit 7 | solve 300, refused 57, malformed 3, revisit 2 | solve 303, refused 56, revisit 3, malformed 1 | solve 325, revisit 71, refused 34, malformed 1 | solve 312, refused 48, revisit 16 | solve 209, refused 136, revisit 73, malformed 15 |

Actions written on charged calls before the first feasible call (all charged calls if never feasible), summed over seeds:

| line | 0018 | 0024 | 0025 | 0031 | 0044 | 0051 | 0057 | 0084 | 0091 | 0108 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | PLACE 323, ADD_SPREADER 145, MOVE_SINK 68, SET_REGION_K 49, ROTATE 14 | PLACE 121, SET_REGION_K 53, ADD_SPREADER 31, MOVE_SINK 17, ROTATE 5 | none (feasible at call 0) | none (feasible at call 0) | PLACE 726, ADD_SPREADER 245, ROTATE 100, SET_REGION_K 76, MOVE_SINK 19, REMOVE_SPREADER 19 | none (feasible at call 0) | none (feasible at call 0) | PLACE 410, ADD_SPREADER 60, MOVE_SINK 48, SET_REGION_K 39, ROTATE 27, REMOVE_SPREADER 8 | none (feasible at call 0) | PLACE 1430, ADD_SPREADER 632, ROTATE 313, MOVE_SINK 233, REMOVE_SPREADER 43, SET_REGION_K 14 |
| fcr1g17 | PLACE 449, SET_REGION_K 283, MOVE_SINK 104, ADD_SPREADER 60, ROTATE 24 | PLACE 85, SET_REGION_K 56, ADD_SPREADER 20, MOVE_SINK 14, ROTATE 2 | none (feasible at call 0) | none (feasible at call 0) | PLACE 328, ADD_SPREADER 96, MOVE_SINK 29, SET_REGION_K 19, ROTATE 13, REMOVE_SPREADER 1 | none (feasible at call 0) | none (feasible at call 0) | PLACE 179, MOVE_SINK 44, SET_REGION_K 35, ADD_SPREADER 30, ROTATE 4 | none (feasible at call 0) | PLACE 622, ADD_SPREADER 277, SET_REGION_K 137, MOVE_SINK 106, ROTATE 79, REMOVE_SPREADER 44 |

