| line | episodes | S_40 (se problems / se seeds) | feasible at 40 | ever feasible | median first feasible call | think at budget / decision | decisions |
|---|---|---|---|---|---|---|---|
| base9b | 30 | 0.612 (0.018 / 0.018) | 30/30 | 30/30 | 0.0 | 0.002 | 1229 |
| base27b | 30 | 0.671 (0.021 / 0.010) | 30/30 | 30/30 | 0.0 | 0.422 | 1208 |
| cs3 | 30 | 0.694 (0.013 / 0.007) | 30/30 | 30/30 | 0.0 | 0.005 | 1207 |
| fcr1g17 | 30 | 0.752 (0.024 / 0.011) | 30/30 | 30/30 | 0.0 | 0.005 | 1201 |
| cs4 | 30 | 0.743 (0.014 / 0.018) | 30/30 | 30/30 | 0.0 | 0.000 | 1213 |
| teacher | 30 | 0.770 (0.015 / 0.009) | 30/30 | 30/30 | 0.0 | 0.000 | 1201 |

S_40 per problem (mean over 3 seeds):

| line | 03 | 09 | 15 | 21 | 27 | 33 | 39 | 45 | 51 | 57 |
|---|---|---|---|---|---|---|---|---|---|---|
| base9b | 0.583 | 0.568 | 0.542 | 0.588 | 0.569 | 0.655 | 0.642 | 0.614 | 0.738 | 0.620 |
| base27b | 0.829 | 0.687 | 0.639 | 0.666 | 0.654 | 0.656 | 0.654 | 0.580 | 0.617 | 0.726 |
| cs3 | 0.626 | 0.668 | 0.679 | 0.761 | 0.722 | 0.648 | 0.711 | 0.694 | 0.715 | 0.722 |
| fcr1g17 | 0.768 | 0.852 | 0.835 | 0.866 | 0.737 | 0.694 | 0.701 | 0.731 | 0.631 | 0.709 |
| cs4 | 0.743 | 0.810 | 0.793 | 0.797 | 0.717 | 0.692 | 0.723 | 0.742 | 0.679 | 0.736 |
| teacher | 0.848 | 0.800 | 0.808 | 0.759 | 0.727 | 0.807 | 0.719 | 0.771 | 0.695 | 0.767 |

Feasible at call 40 (episodes / 3):

| line | 03 | 09 | 15 | 21 | 27 | 33 | 39 | 45 | 51 | 57 |
|---|---|---|---|---|---|---|---|---|---|---|
| base9b | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| base27b | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| cs3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| fcr1g17 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| cs4 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| teacher | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |

Median first feasible call over episodes that reach one (all seeds' values in brackets; None = never):

| line | 03 | 09 | 15 | 21 | 27 | 33 | 39 | 45 | 51 | 57 |
|---|---|---|---|---|---|---|---|---|---|---|
| base9b | 0 (0,0,0) | 0 (0,0,0) | 1 (1,1,2) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) |
| base27b | 0 (0,0,0) | 0 (0,0,0) | 1 (1,1,1) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) |
| cs3 | 0 (0,0,0) | 0 (0,0,0) | 2 (2,1,2) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) |
| fcr1g17 | 0 (0,0,0) | 0 (0,0,0) | 1 (1,1,1) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) |
| cs4 | 0 (0,0,0) | 0 (0,0,0) | 1 (1,1,1) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) |
| teacher | 0 (0,0,0) | 0 (0,0,0) | 1 (1,1,1) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) | 0 (0,0,0) |

Think budget reached per decision (forced close / decisions):

| line | 03 | 09 | 15 | 21 | 27 | 33 | 39 | 45 | 51 | 57 |
|---|---|---|---|---|---|---|---|---|---|---|
| base9b | 0.000 | 0.008 | 0.000 | 0.008 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.008 |
| base27b | 0.366 | 0.339 | 0.554 | 0.392 | 0.600 | 0.295 | 0.275 | 0.442 | 0.408 | 0.554 |
| cs3 | 0.000 | 0.008 | 0.000 | 0.008 | 0.008 | 0.000 | 0.000 | 0.000 | 0.008 | 0.017 |
| fcr1g17 | 0.008 | 0.000 | 0.008 | 0.000 | 0.000 | 0.000 | 0.008 | 0.008 | 0.000 | 0.017 |
| cs4 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| teacher | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

| pair | d (se problems; se seeds) | (a) | (b) | W/L over problems |
|---|---|---|---|---|
| fcr1g17-cs3 | +0.058 (0.027; 0.007) | +0.001 (0.001; 0.000) | +0.057 (0.027; 0.007) | 7/3 |
| fcr1g17-base9b | +0.140 (0.040; 0.015) | +0.000 (0.000; 0.000) | +0.140 (0.040; 0.015) | 9/1 |
| base27b-fcr1g17 | -0.082 (0.029; 0.020) | +0.000 (0.000; 0.000) | -0.082 (0.029; 0.020) | 2/8 |
| teacher-fcr1g17 | +0.018 (0.021; 0.009) | +0.000 (0.000; 0.000) | +0.018 (0.021; 0.009) | 6/4 |
| cs4-cs3 | +0.049 (0.018; 0.024) | +0.001 (0.001; 0.000) | +0.048 (0.018; 0.024) | 8/2 |
| cs4-fcr1g17 | -0.009 (0.012; 0.028) | +0.000 (0.000; 0.000) | -0.009 (0.012; 0.028) | 4/6 |

Per problem pair split, d = (a) + (b), mean over seeds:

| pair | 03 | 09 | 15 | 21 | 27 | 33 | 39 | 45 | 51 | 57 |
|---|---|---|---|---|---|---|---|---|---|---|
| fcr1g17-cs3 | +0.142 = +0.000 + +0.142 | +0.185 = +0.000 + +0.185 | +0.156 = +0.006 + +0.150 | +0.105 = +0.000 + +0.105 | +0.015 = +0.000 + +0.015 | +0.045 = +0.000 + +0.045 | -0.010 = +0.000 + -0.010 | +0.037 = +0.000 + +0.037 | -0.083 = +0.000 + -0.083 | -0.013 = +0.000 + -0.013 |
| fcr1g17-base9b | +0.185 = +0.000 + +0.185 | +0.285 = +0.000 + +0.285 | +0.293 = +0.003 + +0.290 | +0.278 = +0.000 + +0.278 | +0.168 = +0.000 + +0.168 | +0.039 = +0.000 + +0.039 | +0.059 = +0.000 + +0.059 | +0.116 = +0.000 + +0.116 | -0.107 = +0.000 + -0.107 | +0.088 = +0.000 + +0.088 |
| base27b-fcr1g17 | +0.061 = +0.000 + +0.061 | -0.165 = +0.000 + -0.165 | -0.195 = +0.000 + -0.195 | -0.200 = +0.000 + -0.200 | -0.083 = +0.000 + -0.083 | -0.038 = +0.000 + -0.038 | -0.047 = +0.000 + -0.047 | -0.151 = +0.000 + -0.151 | -0.015 = +0.000 + -0.015 | +0.018 = +0.000 + +0.018 |
| teacher-fcr1g17 | +0.079 = +0.000 + +0.079 | -0.052 = +0.000 + -0.052 | -0.027 = +0.000 + -0.027 | -0.107 = +0.000 + -0.107 | -0.010 = +0.000 + -0.010 | +0.113 = +0.000 + +0.113 | +0.019 = +0.000 + +0.019 | +0.040 = +0.000 + +0.040 | +0.064 = +0.000 + +0.064 | +0.058 = +0.000 + +0.058 |
| cs4-cs3 | +0.117 = +0.000 + +0.117 | +0.142 = +0.000 + +0.142 | +0.114 = +0.006 + +0.108 | +0.037 = +0.000 + +0.037 | -0.005 = +0.000 + -0.005 | +0.044 = +0.000 + +0.044 | +0.012 = +0.000 + +0.012 | +0.048 = +0.000 + +0.048 | -0.036 = +0.000 + -0.036 | +0.014 = +0.000 + +0.014 |
| cs4-fcr1g17 | -0.025 = +0.000 + -0.025 | -0.043 = +0.000 + -0.043 | -0.042 = +0.000 + -0.042 | -0.068 = +0.000 + -0.068 | -0.020 = +0.000 + -0.020 | -0.002 = +0.000 + -0.002 | +0.022 = +0.000 + +0.022 | +0.011 = +0.000 + +0.011 | +0.047 = +0.000 + +0.047 | +0.027 = +0.000 + +0.027 |

Decision outcome kinds summed over seeds (refused = the environment refused the written action; malformed / unfinished = no action parsed):

| line | 03 | 09 | 15 | 21 | 27 | 33 | 39 | 45 | 51 | 57 |
|---|---|---|---|---|---|---|---|---|---|---|
| base9b | solve 104, divergence 8, refused 5, malformed 3, revisit 2 | solve 96, divergence 15, malformed 5, refused 4, revisit 1 | solve 87, malformed 20, divergence 8, refused 5, revisit 2 | solve 106, divergence 7, refused 6, revisit 1, malformed 1 | solve 99, malformed 16, revisit 4, refused 3, divergence 2 | solve 100, refused 8, divergence 8, malformed 4, revisit 3 | solve 108, divergence 10, malformed 1, revisit 1, refused 1 | solve 98, divergence 8, malformed 8, refused 6, revisit 5 | solve 103, refused 14, revisit 5, divergence 3 | solve 105, refused 10, revisit 5, divergence 4, malformed 1 |
| base27b | solve 114, divergence 6, revisit 3 | solve 101, divergence 18, refused 1, revisit 1 | solve 105, divergence 13, malformed 1, refused 1, revisit 1 | solve 112, divergence 6, refused 1, malformed 1 | solve 97, divergence 12, refused 9, malformed 2 | solve 108, divergence 11, revisit 2, refused 1 | solve 95, divergence 13, refused 11, malformed 1 | solve 108, divergence 7, refused 5 | solve 102, divergence 10, refused 8 | solve 105, refused 8, divergence 5, malformed 2, revisit 1 |
| cs3 | solve 112, divergence 7, refused 1 | solve 107, refused 6, divergence 6, malformed 1 | solve 103, divergence 10, refused 7 | solve 109, divergence 6, refused 5, revisit 2 | solve 102, refused 13, divergence 5 | solve 86, refused 24, divergence 10, revisit 1 | solve 88, refused 27, divergence 5 | solve 93, refused 24, divergence 3, revisit 3 | solve 88, refused 19, divergence 13 | solve 89, refused 27, divergence 4, revisit 1 |
| fcr1g17 | solve 106, divergence 11, refused 3 | solve 112, divergence 6, refused 1, malformed 1 | solve 112, divergence 6, refused 2 | solve 106, divergence 13, refused 1 | solve 109, divergence 9, refused 2, revisit 1 | solve 112, divergence 6, refused 2 | solve 107, divergence 11, refused 2 | solve 106, divergence 13, refused 1 | solve 105, refused 9, divergence 6 | solve 114, divergence 4, refused 2 |
| cs4 | solve 104, divergence 14, revisit 4, refused 2 | solve 109, divergence 9, revisit 4, refused 2 | solve 104, divergence 8, refused 8 | solve 111, divergence 8, refused 1 | solve 103, divergence 13, refused 4, revisit 1 | solve 102, divergence 10, refused 8 | solve 106, refused 7, divergence 7, revisit 2 | solve 104, refused 9, divergence 5, revisit 2, malformed 2 | solve 95, refused 21, divergence 4 | solve 109, refused 7, divergence 4 |
| teacher | solve 114, divergence 6 | solve 109, divergence 9, refused 2 | solve 112, divergence 8 | solve 110, divergence 7, refused 3 | solve 109, divergence 11, revisit 1 | solve 104, refused 11, divergence 5 | solve 111, divergence 5, refused 4 | solve 113, divergence 7 | solve 109, divergence 9, refused 2 | solve 99, refused 14, divergence 7 |

Actions written on charged calls before the first feasible call (all charged calls if never feasible), summed over seeds:

| line | 03 | 09 | 15 | 21 | 27 | 33 | 39 | 45 | 51 | 57 |
|---|---|---|---|---|---|---|---|---|---|---|
| base9b | none (feasible at call 0) | none (feasible at call 0) | SCALE_THICKNESS 4, SET_CAMBER 1 | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) |
| base27b | none (feasible at call 0) | none (feasible at call 0) | SET_CAMBER 3, SCALE_THICKNESS 1 | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) |
| cs3 | none (feasible at call 0) | none (feasible at call 0) | SET_CAMBER 2, MOVE_CP 2, SET_LE_RADIUS 2 | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) |
| fcr1g17 | none (feasible at call 0) | none (feasible at call 0) | SET_CAMBER 2, SCALE_THICKNESS 1 | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) |
| cs4 | none (feasible at call 0) | none (feasible at call 0) | SET_CAMBER 2, SCALE_THICKNESS 1 | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) |
| teacher | none (feasible at call 0) | none (feasible at call 0) | SET_CAMBER 3 | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) | none (feasible at call 0) |

