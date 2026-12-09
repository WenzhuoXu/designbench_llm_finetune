# Readout F8

## 3. Feasible-phase PLACEMENT and T3 class change after a miss

Feasible phase = incumbent feasible (f < 1 or f >= 1). PLACEMENT = T3 MOVE_JOINT, T4 PLACE / MOVE_SINK / ROTATE; 'any' counts bundles that contain a placement sub-action. Per episode = mean over the policy's episodes of the family.

| fam | set | policy | episodes | feas. calls | PLACEMENT share | any-PLA share | PLA hit | PLA calls/ep | any-PLA calls/ep | PLA calls/ep f<1 | PLA calls/ep f>=1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T3 | train | teacher | 50 | 1861 | 0.140 | 0.150 | 0.008 | 5.20 | 5.60 | 1.16 | 4.04 |
| T3 | train | cs3 | 50 | 1776 | 0.093 | 0.107 | 0.012 | 3.32 | 3.80 | 1.28 | 2.04 |
| T3 | heldout | cs3 | 10 | 375 | 0.053 | 0.064 | 0.000 | 2.00 | 2.40 | 0.90 | 1.10 |
| T3 | heldout | run2_g40 | 10 | 378 | 0.085 | 0.090 | 0.094 | 3.20 | 3.40 | 1.80 | 1.40 |
| T3 | heldout | run2k_g32 | 10 | 370 | 0.070 | 0.073 | 0.000 | 2.60 | 2.70 | 0.80 | 1.80 |
| T3 | heldout | rl27b_g24 | 10 | 377 | 0.021 | 0.024 | 0.000 | 0.80 | 0.90 | 0.30 | 0.50 |
| T4 | train | teacher | 50 | 1906 | 0.169 | 0.311 | 0.012 | 6.44 | 11.86 | 0.72 | 5.72 |
| T4 | train | cs3 | 50 | 1752 | 0.162 | 0.261 | 0.018 | 5.66 | 9.16 | 1.90 | 3.76 |
| T4 | heldout | cs3 | 10 | 325 | 0.203 | 0.314 | 0.061 | 6.60 | 10.20 | 4.10 | 2.50 |
| T4 | heldout | run2_g40 | 10 | 372 | 0.215 | 0.312 | 0.037 | 8.00 | 11.60 | 3.70 | 4.30 |
| T4 | heldout | run2k_g32 | 10 | 365 | 0.181 | 0.304 | 0.015 | 6.60 | 11.10 | 2.20 | 4.40 |
| T4 | heldout | rl27b_g24 | 10 | 374 | 0.155 | 0.259 | 0.052 | 5.80 | 9.70 | 2.30 | 3.50 |

T3: after a charged miss, the next charged call's class differs from the missed call's (MULTI counts as its own class).

| set | policy | phase of the miss | misses followed | class change share | change hit | same-class hit | change calls/ep |
|---|---|---|---|---|---|---|---|
| train | teacher | all | 1234 | 0.321 | 0.235 | 0.451 | 7.92 |
| train | teacher | infeasible | 31 | 0.710 | 0.727 | 0.556 | 0.44 |
| train | teacher | feasible | 1203 | 0.311 | 0.206 | 0.450 | 7.48 |
| train | cs3 | all | 1309 | 0.343 | 0.241 | 0.401 | 8.98 |
| train | cs3 | infeasible | 82 | 0.634 | 0.673 | 0.433 | 1.04 |
| train | cs3 | feasible | 1227 | 0.324 | 0.184 | 0.400 | 7.94 |
| heldout | cs3 | all | 257 | 0.261 | 0.179 | 0.447 | 6.70 |
| heldout | cs3 | infeasible | 4 | 0.750 | 0.667 | 1.000 | 0.30 |
| heldout | cs3 | feasible | 253 | 0.253 | 0.156 | 0.444 | 6.40 |
| heldout | run2_g40 | all | 209 | 0.459 | 0.417 | 0.584 | 9.60 |
| heldout | run2_g40 | infeasible | 2 | 1.000 | 1.000 | - | 0.20 |
| heldout | run2_g40 | feasible | 207 | 0.454 | 0.404 | 0.584 | 9.40 |
| heldout | run2k_g32 | all | 273 | 0.337 | 0.196 | 0.365 | 9.20 |
| heldout | run2k_g32 | infeasible | 8 | 0.875 | 0.429 | 1.000 | 0.70 |
| heldout | run2k_g32 | feasible | 265 | 0.321 | 0.176 | 0.361 | 8.50 |
| heldout | rl27b_g24 | all | 243 | 0.198 | 0.167 | 0.446 | 4.80 |
| heldout | rl27b_g24 | infeasible | 7 | 0.143 | 1.000 | 0.000 | 0.10 |
| heldout | rl27b_g24 | feasible | 236 | 0.199 | 0.149 | 0.460 | 4.70 |

cs3 charged calls per episode by family (all phases; feasible-phase PLACEMENT; T3 class changes after a miss):

| set | fam | episodes | charged/ep | feasible charged/ep | PLACEMENT (feasible)/ep | any-PLA (feasible)/ep | T3 class change after miss/ep |
|---|---|---|---|---|---|---|---|
| train | T1 | 50 | 40.0 | 28.1 | 0.00 | 0.00 | - |
| train | T2 | 50 | 40.0 | 37.6 | 0.00 | 0.00 | - |
| train | T3 | 50 | 40.0 | 35.5 | 3.32 | 3.80 | 8.98 |
| train | T4 | 50 | 40.0 | 35.0 | 5.66 | 9.16 | - |
| heldout | T1 | 10 | 40.0 | 35.6 | 0.00 | 0.00 | - |
| heldout | T2 | 10 | 40.0 | 38.3 | 0.00 | 0.00 | - |
| heldout | T3 | 10 | 40.0 | 37.5 | 2.00 | 2.40 | 6.70 |
| heldout | T4 | 10 | 40.0 | 32.5 | 6.60 | 10.20 | - |

## A. T1 / T2: which element, step, global vs single, what follows a hit / miss

T2 coefficient count per surface (max index + 1 seen): {'lower': 6, 'upper': 6} 

### T1 by element kind (charged calls; improve = feasible phase)

| set | policy | group | kind | share | hit | median step | df/hit |
|---|---|---|---|---|---|---|---|
| train | teacher | repair | SET_CC | 0.246 | 0.385 | 1.228 | - |
| train | teacher | repair | SET_W | 0.218 | 0.196 | 0.803 | - |
| train | teacher | repair | SET_BIAS | 0.111 | 0.213 | 0.591 | - |
| train | teacher | repair | SET_M | 0.095 | 0.300 | 1.099 | - |
| train | teacher | repair | SET_L | 0.071 | 0.233 | 0.848 | - |
| train | teacher | repair | SET_L+SET_W | 0.055 | 0.174 | 1.386 | - |
| train | teacher | repair | SET_RZ | 0.043 | 0.000 | 0.693 | - |
| train | teacher | repair | SET_CC+SET_W | 0.028 | 0.167 | 1.060 | - |
| train | teacher | improve | SET_CC | 0.228 | 0.223 | 0.194 | 0.456 |
| train | teacher | improve | SET_W | 0.189 | 0.197 | 0.455 | 0.844 |
| train | teacher | improve | SET_BIAS+SET_CC | 0.155 | 0.422 | 0.102 | 0.304 |
| train | teacher | improve | SET_BIAS | 0.124 | 0.546 | 0.171 | 1.644 |
| train | teacher | improve | SET_M | 0.089 | 0.421 | 0.693 | 0.223 |
| train | teacher | improve | SET_L | 0.049 | 0.256 | 0.398 | 0.153 |
| train | teacher | improve | SET_CC+SET_W | 0.024 | 0.158 | 0.325 | 0.028 |
| train | teacher | improve | SET_BIAS+SET_W | 0.023 | 0.270 | 0.205 | 0.595 |
| train | cs3 | repair | SET_CC | 0.198 | 0.364 | 0.916 | - |
| train | cs3 | repair | SET_W | 0.171 | 0.196 | 0.916 | - |
| train | cs3 | repair | SET_L | 0.163 | 0.113 | 0.762 | - |
| train | cs3 | repair | SET_BIAS | 0.134 | 0.275 | 0.418 | - |
| train | cs3 | repair | SET_M | 0.106 | 0.254 | 0.916 | - |
| train | cs3 | repair | SET_RZ | 0.052 | 0.097 | 1.317 | - |
| train | cs3 | repair | SET_L+SET_W | 0.042 | 0.120 | 0.831 | - |
| train | cs3 | repair | none | 0.030 | 0.000 | - | - |
| train | cs3 | improve | SET_CC | 0.267 | 0.240 | 0.134 | 0.565 |
| train | cs3 | improve | SET_BIAS | 0.225 | 0.500 | 0.104 | 1.076 |
| train | cs3 | improve | SET_W | 0.157 | 0.176 | 0.490 | 0.770 |
| train | cs3 | improve | SET_BIAS+SET_CC | 0.146 | 0.298 | 0.079 | 0.343 |
| train | cs3 | improve | SET_M | 0.070 | 0.265 | 0.538 | 0.253 |
| train | cs3 | improve | SET_L | 0.055 | 0.299 | 0.455 | 0.500 |
| train | cs3 | improve | SET_RZ | 0.027 | 0.237 | 0.478 | 0.670 |
| train | cs3 | improve | SET_BIAS+SET_W | 0.011 | 0.375 | 0.319 | 0.117 |
| heldout | cs3 | repair | SET_L | 0.250 | 0.273 | 0.614 | - |
| heldout | cs3 | repair | SET_M | 0.227 | 0.500 | 0.898 | - |
| heldout | cs3 | repair | SET_CC | 0.205 | 0.667 | 1.050 | - |
| heldout | cs3 | repair | SET_BIAS | 0.114 | 0.400 | 0.081 | - |
| heldout | cs3 | repair | SET_W | 0.114 | 0.400 | 0.918 | - |
| heldout | cs3 | repair | SET_RZ | 0.068 | 0.000 | 1.099 | - |
| heldout | cs3 | repair | none | 0.023 | 0.000 | - | - |
| heldout | cs3 | improve | SET_CC | 0.247 | 0.193 | 0.177 | 0.273 |
| heldout | cs3 | improve | SET_W | 0.191 | 0.235 | 0.631 | 0.005 |
| heldout | cs3 | improve | SET_BIAS | 0.138 | 0.551 | 0.059 | 0.136 |
| heldout | cs3 | improve | SET_L | 0.132 | 0.362 | 0.502 | 0.030 |
| heldout | cs3 | improve | SET_BIAS+SET_CC | 0.093 | 0.303 | 0.067 | 0.189 |
| heldout | cs3 | improve | SET_M | 0.070 | 0.600 | 0.693 | 0.007 |
| heldout | cs3 | improve | SET_RZ | 0.042 | 0.000 | 0.785 | - |
| heldout | cs3 | improve | SET_BIAS+SET_M | 0.020 | 0.429 | 0.041 | 0.069 |
| heldout | run2_g40 | repair | SET_CC | 0.260 | 0.692 | 1.022 | - |
| heldout | run2_g40 | repair | SET_M | 0.220 | 0.455 | 0.959 | - |
| heldout | run2_g40 | repair | SET_L+SET_W | 0.140 | 0.286 | 1.061 | - |
| heldout | run2_g40 | repair | SET_W | 0.120 | 0.167 | 1.347 | - |
| heldout | run2_g40 | repair | SET_L | 0.100 | 0.200 | 0.916 | - |
| heldout | run2_g40 | repair | SET_RZ | 0.040 | 0.000 | 3.869 | - |
| heldout | run2_g40 | repair | SET_M+SET_W | 0.040 | 0.000 | 1.465 | - |
| heldout | run2_g40 | repair | SET_CC+SET_L+SET_W | 0.020 | 1.000 | 0.095 | - |
| heldout | run2_g40 | improve | SET_W | 0.243 | 0.235 | 0.329 | 0.015 |
| heldout | run2_g40 | improve | SET_CC | 0.220 | 0.143 | 0.192 | 0.261 |
| heldout | run2_g40 | improve | SET_L | 0.174 | 0.426 | 0.288 | 0.028 |
| heldout | run2_g40 | improve | SET_BIAS | 0.129 | 0.511 | 0.096 | 0.299 |
| heldout | run2_g40 | improve | SET_RZ | 0.080 | 0.107 | 0.283 | 0.302 |
| heldout | run2_g40 | improve | SET_BIAS+SET_CC | 0.051 | 0.056 | 0.092 | 0.547 |
| heldout | run2_g40 | improve | SET_M | 0.049 | 0.647 | 0.711 | 0.005 |
| heldout | run2_g40 | improve | SET_CC+SET_RZ | 0.014 | 0.200 | 0.484 | 0.183 |
| heldout | run2k_g32 | repair | SET_L+SET_W | 0.190 | 0.364 | 0.626 | - |
| heldout | run2k_g32 | repair | SET_CC | 0.172 | 0.700 | 1.386 | - |
| heldout | run2k_g32 | repair | SET_W | 0.172 | 0.300 | 0.490 | - |
| heldout | run2k_g32 | repair | none | 0.121 | 0.000 | - | - |
| heldout | run2k_g32 | repair | SET_M | 0.103 | 0.167 | 0.549 | - |
| heldout | run2k_g32 | repair | SET_L | 0.086 | 0.400 | 0.693 | - |
| heldout | run2k_g32 | repair | SET_RZ | 0.086 | 0.200 | 1.235 | - |
| heldout | run2k_g32 | repair | SET_BIAS | 0.034 | 0.500 | 1.068 | - |
| heldout | run2k_g32 | improve | SET_W | 0.254 | 0.356 | 0.270 | 0.021 |
| heldout | run2k_g32 | improve | SET_CC | 0.199 | 0.221 | 0.178 | 0.278 |
| heldout | run2k_g32 | improve | SET_BIAS | 0.152 | 0.404 | 0.068 | 0.296 |
| heldout | run2k_g32 | improve | SET_BIAS+SET_CC | 0.099 | 0.088 | 0.130 | 0.160 |
| heldout | run2k_g32 | improve | SET_M | 0.064 | 0.727 | 0.693 | 0.004 |
| heldout | run2k_g32 | improve | SET_RZ | 0.061 | 0.381 | 0.476 | 0.061 |
| heldout | run2k_g32 | improve | SET_L | 0.056 | 0.368 | 0.836 | 0.017 |
| heldout | run2k_g32 | improve | SET_CC+SET_W | 0.035 | 0.167 | 0.603 | 0.115 |
| heldout | rl27b_g24 | repair | SET_CC | 0.191 | 0.222 | 0.784 | - |
| heldout | rl27b_g24 | repair | SET_M | 0.170 | 0.625 | 0.525 | - |
| heldout | rl27b_g24 | repair | SET_L | 0.128 | 0.500 | 0.658 | - |
| heldout | rl27b_g24 | repair | SET_W | 0.128 | 0.167 | 0.549 | - |
| heldout | rl27b_g24 | repair | SET_L+SET_M | 0.085 | 0.250 | 0.540 | - |
| heldout | rl27b_g24 | repair | SET_BIAS | 0.064 | 0.667 | 0.071 | - |
| heldout | rl27b_g24 | repair | SET_BIAS+SET_M | 0.043 | 1.000 | 1.249 | - |
| heldout | rl27b_g24 | repair | SET_BIAS+SET_CC | 0.043 | 1.000 | 0.755 | - |
| heldout | rl27b_g24 | improve | SET_W | 0.204 | 0.361 | 0.270 | 0.025 |
| heldout | rl27b_g24 | improve | SET_BIAS+SET_CC | 0.193 | 0.441 | 0.040 | 0.118 |
| heldout | rl27b_g24 | improve | SET_L | 0.178 | 0.571 | 0.288 | 0.016 |
| heldout | rl27b_g24 | improve | SET_BIAS | 0.125 | 0.636 | 0.011 | 0.069 |
| heldout | rl27b_g24 | improve | SET_CC | 0.102 | 0.167 | 0.129 | 0.396 |
| heldout | rl27b_g24 | improve | SET_RZ | 0.065 | 0.043 | 0.693 | 1.086 |
| heldout | rl27b_g24 | improve | SET_M | 0.045 | 0.375 | 0.693 | 0.007 |
| heldout | rl27b_g24 | improve | none | 0.023 | 0.000 | - | - |

### T2 by element kind (charged calls; improve = feasible phase)

| set | policy | group | kind | share | hit | median step | df/hit |
|---|---|---|---|---|---|---|---|
| train | teacher | repair | global:SET_CAMBER | 0.544 | 0.776 | 0.189 | - |
| train | teacher | repair | global:SCALE_THICKNESS+SET_CAMBER | 0.189 | 1.000 | 0.238 | - |
| train | teacher | repair | MOVE_CP upper | 0.122 | 0.636 | 0.098 | - |
| train | teacher | repair | global:SCALE_THICKNESS | 0.044 | 1.000 | 0.083 | - |
| train | teacher | repair | MOVE_CP lower+upper | 0.033 | 0.667 | 0.378 | - |
| train | teacher | repair | MOVE_CP lower | 0.022 | 0.000 | 1.265 | - |
| train | teacher | repair | global:SCALE_THICKNESS+SET_LE_RADIUS | 0.022 | 0.000 | 0.070 | - |
| train | teacher | repair | none | 0.011 | 0.000 | - | - |
| train | teacher | improve | MOVE_CP upper | 0.421 | 0.596 | 0.116 | 0.074 |
| train | teacher | improve | global:SET_CAMBER | 0.136 | 0.415 | 0.066 | 0.129 |
| train | teacher | improve | MOVE_CP lower+upper | 0.121 | 0.483 | 0.131 | 0.051 |
| train | teacher | improve | global:SCALE_THICKNESS | 0.111 | 0.703 | 0.030 | 0.040 |
| train | teacher | improve | MOVE_CP lower | 0.075 | 0.399 | 0.401 | 0.045 |
| train | teacher | improve | SET_LE_RADIUS | 0.074 | 0.206 | 0.097 | 0.048 |
| train | teacher | improve | global:SCALE_THICKNESS+SET_LE_RADIUS | 0.016 | 0.600 | 0.014 | 0.029 |
| train | teacher | improve | MOVE_CP+SET_LE_RADIUS | 0.013 | 0.560 | 0.072 | 0.034 |
| train | cs3 | repair | global:SET_CAMBER | 0.664 | 0.722 | 0.169 | - |
| train | cs3 | repair | global:SCALE_THICKNESS+SET_CAMBER | 0.118 | 0.929 | 0.212 | - |
| train | cs3 | repair | global:SCALE_THICKNESS | 0.092 | 0.818 | 0.065 | - |
| train | cs3 | repair | MOVE_CP upper | 0.092 | 0.909 | 0.098 | - |
| train | cs3 | repair | MOVE_CP lower+upper | 0.017 | 1.000 | 0.220 | - |
| train | cs3 | repair | MOVE_CP+SCALE_THICKNESS | 0.008 | 1.000 | 0.106 | - |
| train | cs3 | repair | MOVE_CP lower | 0.008 | 0.000 | 0.559 | - |
| train | cs3 | improve | MOVE_CP upper | 0.419 | 0.516 | 0.117 | 0.075 |
| train | cs3 | improve | global:SET_CAMBER | 0.113 | 0.392 | 0.053 | 0.149 |
| train | cs3 | improve | SET_LE_RADIUS | 0.108 | 0.235 | 0.088 | 0.046 |
| train | cs3 | improve | global:SCALE_THICKNESS | 0.106 | 0.675 | 0.030 | 0.052 |
| train | cs3 | improve | MOVE_CP lower | 0.097 | 0.306 | 0.553 | 0.051 |
| train | cs3 | improve | MOVE_CP lower+upper | 0.094 | 0.356 | 0.178 | 0.069 |
| train | cs3 | improve | MOVE_CP ? | 0.017 | 0.000 | - | - |
| train | cs3 | improve | MOVE_CP+SET_LE_RADIUS | 0.015 | 0.464 | 0.086 | 0.066 |
| heldout | cs3 | repair | global:SET_CAMBER | 0.824 | 0.714 | 0.171 | - |
| heldout | cs3 | repair | global:SCALE_THICKNESS+SET_CAMBER | 0.118 | 0.500 | 0.526 | - |
| heldout | cs3 | repair | global:SCALE_THICKNESS | 0.059 | 1.000 | 0.050 | - |
| heldout | cs3 | improve | MOVE_CP upper | 0.402 | 0.396 | 0.143 | 0.175 |
| heldout | cs3 | improve | MOVE_CP lower+upper | 0.133 | 0.196 | 0.209 | 0.095 |
| heldout | cs3 | improve | MOVE_CP lower | 0.131 | 0.300 | 0.573 | 0.084 |
| heldout | cs3 | improve | global:SCALE_THICKNESS | 0.123 | 0.766 | 0.030 | 0.048 |
| heldout | cs3 | improve | SET_LE_RADIUS | 0.107 | 0.366 | 0.080 | 0.054 |
| heldout | cs3 | improve | global:SET_CAMBER | 0.063 | 0.250 | 0.064 | 0.301 |
| heldout | cs3 | improve | MOVE_CP+SCALE_THICKNESS | 0.013 | 0.200 | 0.025 | 0.044 |
| heldout | cs3 | improve | MOVE_CP+SET_LE_RADIUS | 0.013 | 0.000 | 0.129 | - |
| heldout | run2_g40 | repair | global:SET_CAMBER | 0.615 | 0.750 | 0.118 | - |
| heldout | run2_g40 | repair | global:SCALE_THICKNESS+SET_CAMBER | 0.231 | 1.000 | 0.296 | - |
| heldout | run2_g40 | repair | MOVE_CP upper | 0.077 | 1.000 | 0.205 | - |
| heldout | run2_g40 | repair | MOVE_CP lower+upper | 0.077 | 1.000 | 0.750 | - |
| heldout | run2_g40 | improve | MOVE_CP upper | 0.326 | 0.397 | 0.109 | 0.124 |
| heldout | run2_g40 | improve | MOVE_CP lower | 0.152 | 0.542 | 0.300 | 0.082 |
| heldout | run2_g40 | improve | MOVE_CP lower+upper | 0.127 | 0.286 | 0.178 | 0.101 |
| heldout | run2_g40 | improve | global:SCALE_THICKNESS | 0.116 | 0.756 | 0.020 | 0.047 |
| heldout | run2_g40 | improve | global:SET_CAMBER | 0.116 | 0.400 | 0.040 | 0.081 |
| heldout | run2_g40 | improve | SET_LE_RADIUS | 0.116 | 0.200 | 0.124 | 0.026 |
| heldout | run2_g40 | improve | global:SCALE_THICKNESS+SET_LE_RADIUS | 0.016 | 0.833 | 0.016 | 0.038 |
| heldout | run2_g40 | improve | MOVE_CP ? | 0.008 | 0.000 | - | - |
| heldout | run2k_g32 | repair | global:SET_CAMBER | 0.615 | 1.000 | 0.044 | - |
| heldout | run2k_g32 | repair | global:SCALE_THICKNESS+SET_CAMBER | 0.231 | 1.000 | 0.191 | - |
| heldout | run2k_g32 | repair | MOVE_CP+SCALE_THICKNESS | 0.077 | 0.000 | 0.401 | - |
| heldout | run2k_g32 | repair | MOVE_CP lower+upper | 0.077 | 1.000 | 0.292 | - |
| heldout | run2k_g32 | improve | MOVE_CP upper | 0.432 | 0.491 | 0.102 | 0.091 |
| heldout | run2k_g32 | improve | global:SCALE_THICKNESS | 0.145 | 0.661 | 0.028 | 0.047 |
| heldout | run2k_g32 | improve | MOVE_CP lower+upper | 0.140 | 0.315 | 0.200 | 0.077 |
| heldout | run2k_g32 | improve | global:SET_CAMBER | 0.129 | 0.220 | 0.054 | 0.217 |
| heldout | run2k_g32 | improve | SET_LE_RADIUS | 0.106 | 0.293 | 0.085 | 0.084 |
| heldout | run2k_g32 | improve | MOVE_CP ? | 0.021 | 0.000 | - | - |
| heldout | run2k_g32 | improve | MOVE_CP lower | 0.013 | 0.200 | 0.679 | 0.015 |
| heldout | run2k_g32 | improve | MOVE_CP+SET_LE_RADIUS | 0.013 | 0.600 | 0.041 | 0.028 |
| heldout | rl27b_g24 | repair | global:SET_CAMBER | 0.600 | 1.000 | 0.115 | - |
| heldout | rl27b_g24 | repair | none | 0.133 | 0.000 | - | - |
| heldout | rl27b_g24 | repair | global:SCALE_THICKNESS+SET_CAMBER | 0.133 | 0.500 | 0.342 | - |
| heldout | rl27b_g24 | repair | global:SCALE_THICKNESS | 0.067 | 1.000 | 0.001 | - |
| heldout | rl27b_g24 | repair | global:SCALE_THICKNESS+SET_CAMBER+SET_LE_RADIUS | 0.067 | 1.000 | 0.531 | - |
| heldout | rl27b_g24 | improve | MOVE_CP upper | 0.395 | 0.651 | 0.049 | 0.070 |
| heldout | rl27b_g24 | improve | global:SET_CAMBER | 0.247 | 0.474 | 0.015 | 0.052 |
| heldout | rl27b_g24 | improve | MOVE_CP lower | 0.125 | 0.562 | 0.121 | 0.025 |
| heldout | rl27b_g24 | improve | global:SCALE_THICKNESS | 0.068 | 0.500 | 0.015 | 0.044 |
| heldout | rl27b_g24 | improve | MOVE_CP lower+upper | 0.057 | 0.227 | 0.093 | 0.035 |
| heldout | rl27b_g24 | improve | SET_LE_RADIUS | 0.049 | 0.000 | 0.106 | - |
| heldout | rl27b_g24 | improve | global:SCALE_THICKNESS+SET_CAMBER | 0.018 | 0.429 | 0.035 | 0.117 |
| heldout | rl27b_g24 | improve | MOVE_CP+SCALE_THICKNESS | 0.018 | 0.714 | 0.005 | 0.028 |

### T2 MOVE_CP by coefficient-index third (single-surface or both; charged, improve phase)

| set | policy | third | share of MOVE_CP | hit | median step |
|---|---|---|---|---|---|
| train | teacher | TE | 0.392 | 0.563 | 0.188 |
| train | teacher | mid | 0.249 | 0.547 | 0.106 |
| train | teacher | TE+mid | 0.222 | 0.662 | 0.132 |
| train | teacher | LE | 0.082 | 0.268 | 0.121 |
| train | teacher | LE+mid | 0.033 | 0.385 | 0.087 |
| train | teacher | LE+TE | 0.011 | 0.615 | 0.077 |
| train | teacher | None | 0.007 | 0.000 | - |
| train | cs3 | TE | 0.378 | 0.417 | 0.248 |
| train | cs3 | mid | 0.252 | 0.492 | 0.092 |
| train | cs3 | TE+mid | 0.208 | 0.602 | 0.158 |
| train | cs3 | LE | 0.075 | 0.337 | 0.094 |
| train | cs3 | LE+mid | 0.044 | 0.231 | 0.090 |
| train | cs3 | None | 0.027 | 0.000 | - |
| train | cs3 | LE+TE | 0.009 | 0.273 | 0.365 |
| heldout | cs3 | TE | 0.432 | 0.357 | 0.327 |
| heldout | cs3 | TE+mid | 0.212 | 0.400 | 0.134 |
| heldout | cs3 | mid | 0.143 | 0.297 | 0.111 |
| heldout | cs3 | LE | 0.085 | 0.273 | 0.181 |
| heldout | cs3 | LE+mid | 0.077 | 0.300 | 0.127 |
| heldout | cs3 | LE+TE+mid | 0.019 | 0.200 | 0.172 |
| heldout | cs3 | LE+TE | 0.015 | 0.000 | 0.170 |
| heldout | run2_g40 | TE | 0.532 | 0.500 | 0.150 |
| heldout | run2_g40 | mid | 0.219 | 0.423 | 0.123 |
| heldout | run2_g40 | LE | 0.110 | 0.269 | 0.143 |
| heldout | run2_g40 | TE+mid | 0.080 | 0.211 | 0.091 |
| heldout | run2_g40 | LE+mid | 0.025 | 0.000 | 0.120 |
| heldout | run2_g40 | LE+TE | 0.021 | 0.000 | 0.296 |
| heldout | run2_g40 | None | 0.013 | 0.000 | - |
| heldout | run2k_g32 | mid | 0.372 | 0.552 | 0.080 |
| heldout | run2k_g32 | TE | 0.256 | 0.400 | 0.203 |
| heldout | run2k_g32 | TE+mid | 0.197 | 0.457 | 0.134 |
| heldout | run2k_g32 | LE | 0.077 | 0.222 | 0.158 |
| heldout | run2k_g32 | LE+mid | 0.047 | 0.273 | 0.155 |
| heldout | run2k_g32 | None | 0.034 | 0.000 | - |
| heldout | run2k_g32 | LE+TE+mid | 0.017 | 0.000 | 0.221 |
| heldout | rl27b_g24 | mid | 0.329 | 0.616 | 0.044 |
| heldout | rl27b_g24 | TE | 0.221 | 0.571 | 0.115 |
| heldout | rl27b_g24 | LE+mid | 0.158 | 0.571 | 0.071 |
| heldout | rl27b_g24 | LE | 0.149 | 0.545 | 0.037 |
| heldout | rl27b_g24 | TE+mid | 0.140 | 0.645 | 0.059 |
| heldout | rl27b_g24 | LE+TE+mid | 0.005 | 0.000 | 0.168 |

### T2 global (SCALE_THICKNESS / SET_CAMBER in the call) vs single-coefficient calls (charged)

| set | policy | group | global share | global hit | single hit | global df/hit | single df/hit |
|---|---|---|---|---|---|---|---|
| train | teacher | repair | 0.811 | 0.822 | 0.529 | - | - |
| train | teacher | improve | 0.291 | 0.548 | 0.510 | 0.071 | 0.066 |
| train | cs3 | repair | 0.882 | 0.762 | 0.857 | - | - |
| train | cs3 | improve | 0.246 | 0.513 | 0.414 | 0.086 | 0.070 |
| heldout | cs3 | repair | 1.000 | 0.706 | - | - | - |
| heldout | cs3 | improve | 0.201 | 0.571 | 0.330 | 0.083 | 0.136 |
| heldout | run2_g40 | repair | 0.846 | 0.818 | 1.000 | - | - |
| heldout | run2_g40 | improve | 0.266 | 0.573 | 0.370 | 0.055 | 0.100 |
| heldout | run2k_g32 | repair | 0.923 | 0.917 | 1.000 | - | - |
| heldout | run2k_g32 | improve | 0.276 | 0.449 | 0.411 | 0.086 | 0.086 |
| heldout | rl27b_g24 | repair | 0.867 | 0.923 | 0.000 | - | - |
| heldout | rl27b_g24 | improve | 0.364 | 0.493 | 0.535 | 0.070 | 0.059 |

### T1 / T2: next charged call after a hit / a miss (same element continued, reversed, switched element)

| fam | set | policy | after | n | continued | reversed | switched | hit if continued | hit if reversed | hit if switched |
|---|---|---|---|---|---|---|---|---|---|---|
| T1 | train | teacher | hit | 567 | 0.411 | 0.072 | 0.517 | 0.532 | 0.488 | 0.246 |
| T1 | train | teacher | miss | 1370 | 0.253 | 0.151 | 0.596 | 0.249 | 0.348 | 0.236 |
| T1 | train | cs3 | hit | 543 | 0.418 | 0.052 | 0.530 | 0.498 | 0.357 | 0.226 |
| T1 | train | cs3 | miss | 1379 | 0.262 | 0.120 | 0.618 | 0.338 | 0.265 | 0.217 |
| T1 | heldout | cs3 | hit | 123 | 0.407 | 0.041 | 0.553 | 0.560 | 0.200 | 0.294 |
| T1 | heldout | cs3 | miss | 260 | 0.250 | 0.119 | 0.631 | 0.369 | 0.419 | 0.201 |
| T1 | heldout | run2_g40 | hit | 114 | 0.368 | 0.044 | 0.588 | 0.548 | 0.400 | 0.418 |
| T1 | heldout | run2_g40 | miss | 273 | 0.209 | 0.183 | 0.608 | 0.281 | 0.240 | 0.181 |
| T1 | heldout | run2k_g32 | hit | 124 | 0.444 | 0.056 | 0.500 | 0.564 | 0.000 | 0.387 |
| T1 | heldout | run2k_g32 | miss | 254 | 0.315 | 0.134 | 0.551 | 0.250 | 0.324 | 0.264 |
| T1 | heldout | rl27b_g24 | hit | 152 | 0.533 | 0.053 | 0.414 | 0.704 | 0.250 | 0.381 |
| T1 | heldout | rl27b_g24 | miss | 230 | 0.339 | 0.135 | 0.526 | 0.410 | 0.194 | 0.248 |
| T2 | train | teacher | hit | 1037 | 0.572 | 0.282 | 0.147 | 0.680 | 0.459 | 0.342 |
| T2 | train | teacher | miss | 902 | 0.245 | 0.398 | 0.357 | 0.543 | 0.479 | 0.447 |
| T2 | train | cs3 | hit | 897 | 0.591 | 0.237 | 0.172 | 0.653 | 0.441 | 0.305 |
| T2 | train | cs3 | miss | 1014 | 0.252 | 0.370 | 0.378 | 0.395 | 0.403 | 0.366 |
| T2 | heldout | cs3 | hit | 152 | 0.592 | 0.224 | 0.184 | 0.533 | 0.382 | 0.214 |
| T2 | heldout | cs3 | miss | 233 | 0.232 | 0.300 | 0.468 | 0.463 | 0.486 | 0.229 |
| T2 | heldout | run2_g40 | hit | 171 | 0.520 | 0.298 | 0.181 | 0.584 | 0.353 | 0.226 |
| T2 | heldout | run2_g40 | miss | 216 | 0.255 | 0.366 | 0.380 | 0.509 | 0.392 | 0.390 |
| T2 | heldout | run2k_g32 | hit | 170 | 0.553 | 0.300 | 0.147 | 0.617 | 0.490 | 0.240 |
| T2 | heldout | run2k_g32 | miss | 212 | 0.259 | 0.382 | 0.358 | 0.364 | 0.346 | 0.395 |
| T2 | heldout | rl27b_g24 | hit | 209 | 0.435 | 0.278 | 0.287 | 0.736 | 0.328 | 0.517 |
| T2 | heldout | rl27b_g24 | miss | 175 | 0.189 | 0.497 | 0.314 | 0.576 | 0.460 | 0.527 |

## C. f >= 1, T3 / T4 classes and the two main mixed bundles kept apart (charged calls)

| fam | set | policy | row | calls | share of calls | hit | df/hit | df share |
|---|---|---|---|---|---|---|---|---|
| T3 | train | teacher | SIZING | 1082 | 0.776 | 0.430 | 0.117 | 0.977 |
| T3 | train | teacher | STRUCTURE | 18 | 0.013 | 0.222 | 0.059 | 0.004 |
| T3 | train | teacher | PLACEMENT | 202 | 0.145 | 0.010 | 0.044 | 0.002 |
| T3 | train | teacher | MULTI SELECTION+SIZING | 54 | 0.039 | 0.074 | 0.089 | 0.006 |
| T3 | train | teacher | MULTI SIZING+STRUCTURE | 21 | 0.015 | 0.048 | 0.090 | 0.002 |
| T3 | train | teacher | other MULTI | 12 | 0.009 | 0.083 | 0.027 | 0.000 |
| T3 | train | cs3 | SIZING | 854 | 0.783 | 0.337 | 0.100 | 0.977 |
| T3 | train | cs3 | STRUCTURE | 31 | 0.028 | 0.226 | 0.068 | 0.016 |
| T3 | train | cs3 | PLACEMENT | 102 | 0.093 | 0.000 | - | 0.000 |
| T3 | train | cs3 | MULTI SELECTION+SIZING | 59 | 0.054 | 0.119 | 0.013 | 0.003 |
| T3 | train | cs3 | MULTI PLACEMENT+SIZING | 18 | 0.016 | 0.000 | - | 0.000 |
| T3 | train | cs3 | other MULTI | 11 | 0.010 | 0.364 | 0.031 | 0.004 |
| T3 | heldout | cs3 | SIZING | 221 | 0.850 | 0.376 | 0.033 | 0.996 |
| T3 | heldout | cs3 | STRUCTURE | 8 | 0.031 | 0.125 | 0.011 | 0.004 |
| T3 | heldout | cs3 | PLACEMENT | 11 | 0.042 | 0.000 | - | 0.000 |
| T3 | heldout | cs3 | MULTI SELECTION+SIZING | 11 | 0.042 | 0.000 | - | 0.000 |
| T3 | heldout | cs3 | MULTI PLACEMENT+SIZING | 3 | 0.012 | 0.000 | - | 0.000 |
| T3 | heldout | run2_g40 | SIZING | 163 | 0.751 | 0.528 | 0.025 | 0.907 |
| T3 | heldout | run2_g40 | STRUCTURE | 21 | 0.097 | 0.190 | 0.018 | 0.030 |
| T3 | heldout | run2_g40 | PLACEMENT | 14 | 0.065 | 0.214 | 0.025 | 0.032 |
| T3 | heldout | run2_g40 | MULTI SELECTION+SIZING | 14 | 0.065 | 0.286 | 0.018 | 0.031 |
| T3 | heldout | run2_g40 | MULTI PLACEMENT+SIZING | 2 | 0.009 | 0.000 | - | 0.000 |
| T3 | heldout | run2k_g32 | SIZING | 212 | 0.812 | 0.311 | 0.033 | 0.973 |
| T3 | heldout | run2k_g32 | STRUCTURE | 7 | 0.027 | 0.000 | - | 0.000 |
| T3 | heldout | run2k_g32 | PLACEMENT | 18 | 0.069 | 0.000 | - | 0.000 |
| T3 | heldout | run2k_g32 | MULTI SELECTION+SIZING | 18 | 0.069 | 0.000 | - | 0.000 |
| T3 | heldout | run2k_g32 | MULTI SIZING+STRUCTURE | 3 | 0.011 | 0.667 | 0.030 | 0.027 |
| T3 | heldout | rl27b_g24 | SIZING | 225 | 0.915 | 0.431 | 0.015 | 1.000 |
| T3 | heldout | rl27b_g24 | PLACEMENT | 5 | 0.020 | 0.000 | - | 0.000 |
| T3 | heldout | rl27b_g24 | MULTI SELECTION+SIZING | 5 | 0.020 | 0.000 | - | 0.000 |
| T3 | heldout | rl27b_g24 | MULTI SIZING+STRUCTURE | 1 | 0.004 | 0.000 | - | 0.000 |
| T4 | train | teacher | SIZING | 1007 | 0.608 | 0.556 | 0.103 | 0.634 |
| T4 | train | teacher | STRUCTURE | 70 | 0.042 | 0.700 | 0.346 | 0.187 |
| T4 | train | teacher | PLACEMENT | 286 | 0.173 | 0.014 | 0.060 | 0.003 |
| T4 | train | teacher | MULTI PLACEMENT+SIZING | 235 | 0.142 | 0.268 | 0.046 | 0.032 |
| T4 | train | teacher | MULTI SIZING+STRUCTURE | 37 | 0.022 | 0.757 | 0.341 | 0.105 |
| T4 | train | teacher | other MULTI | 9 | 0.005 | 0.333 | 1.116 | 0.037 |
| T4 | train | cs3 | SIZING | 812 | 0.645 | 0.485 | 0.110 | 0.763 |
| T4 | train | cs3 | STRUCTURE | 78 | 0.062 | 0.397 | 0.256 | 0.140 |
| T4 | train | cs3 | PLACEMENT | 188 | 0.149 | 0.016 | 1.346 | 0.071 |
| T4 | train | cs3 | MULTI PLACEMENT+SIZING | 98 | 0.078 | 0.235 | -0.046 | -0.018 |
| T4 | train | cs3 | MULTI SIZING+STRUCTURE | 31 | 0.025 | 0.355 | 0.196 | 0.038 |
| T4 | train | cs3 | other MULTI | 33 | 0.026 | 0.061 | 0.133 | 0.005 |
| T4 | heldout | cs3 | SIZING | 85 | 0.541 | 0.424 | 0.025 | 0.724 |
| T4 | heldout | cs3 | STRUCTURE | 20 | 0.127 | 0.250 | 0.047 | 0.194 |
| T4 | heldout | cs3 | PLACEMENT | 25 | 0.159 | 0.000 | - | 0.000 |
| T4 | heldout | cs3 | MULTI PLACEMENT+STRUCTURE | 11 | 0.070 | 0.091 | 0.076 | 0.062 |
| T4 | heldout | cs3 | MULTI PLACEMENT+SIZING | 9 | 0.057 | 0.111 | 0.001 | 0.001 |
| T4 | heldout | cs3 | other MULTI | 3 | 0.019 | 0.333 | 0.024 | 0.020 |
| T4 | heldout | run2_g40 | SIZING | 116 | 0.518 | 0.483 | 0.028 | 0.586 |
| T4 | heldout | run2_g40 | STRUCTURE | 31 | 0.138 | 0.323 | 0.056 | 0.214 |
| T4 | heldout | run2_g40 | PLACEMENT | 43 | 0.192 | 0.023 | 0.043 | 0.016 |
| T4 | heldout | run2_g40 | MULTI PLACEMENT+SIZING | 24 | 0.107 | 0.042 | 0.032 | 0.012 |
| T4 | heldout | run2_g40 | MULTI SIZING+STRUCTURE | 3 | 0.013 | 0.667 | 0.034 | 0.026 |
| T4 | heldout | run2_g40 | other MULTI | 3 | 0.013 | 0.000 | - | 0.000 |
| T4 | heldout | run2k_g32 | SIZING | 120 | 0.569 | 0.450 | 0.026 | 0.480 |
| T4 | heldout | run2k_g32 | STRUCTURE | 22 | 0.104 | 0.409 | 0.070 | 0.214 |
| T4 | heldout | run2k_g32 | PLACEMENT | 44 | 0.209 | 0.023 | 0.014 | 0.005 |
| T4 | heldout | run2k_g32 | MULTI PLACEMENT+SIZING | 14 | 0.066 | 0.000 | - | 0.000 |
| T4 | heldout | run2k_g32 | MULTI PLACEMENT+STRUCTURE | 4 | 0.019 | 0.250 | 0.047 | 0.016 |
| T4 | heldout | run2k_g32 | other MULTI | 3 | 0.014 | 1.000 | 0.148 | 0.151 |
| T4 | heldout | rl27b_g24 | SIZING | 167 | 0.584 | 0.557 | 0.020 | 0.529 |
| T4 | heldout | rl27b_g24 | STRUCTURE | 15 | 0.052 | 0.333 | 0.085 | 0.122 |
| T4 | heldout | rl27b_g24 | PLACEMENT | 35 | 0.122 | 0.029 | 0.032 | 0.009 |
| T4 | heldout | rl27b_g24 | MULTI PLACEMENT+SIZING | 31 | 0.108 | 0.194 | 0.021 | 0.035 |
| T4 | heldout | rl27b_g24 | MULTI SIZING+STRUCTURE | 11 | 0.038 | 0.909 | 0.101 | 0.292 |
| T4 | heldout | rl27b_g24 | other MULTI | 7 | 0.024 | 0.143 | 0.042 | 0.012 |

## D. Feasible-phase PLACEMENT calls per episode and the S_B they would be worth at the other classes' mean per-call df

Mean per-call df of the other classes = summed df_tr over the family's feasible-phase non-PLACEMENT charged calls (hits and misses) / their number, per phase (f < 1, f >= 1), same policy. S_B worth per episode = sum over the episode's PLACEMENT calls at f < 1 of 0.5 min(g, 1 - f_before)(0.7 (B - c + 1)/B + 0.3), B = 40; at f >= 1 the S_B worth is 0 (q saturated) and the f worth is calls x g. Pure PLACEMENT calls.

| fam | policy | episodes | PLA calls/ep f<1 | PLA calls/ep f>=1 | g f<1 (other classes) | g f>=1 | S_B worth/ep (f<1) | f worth/ep (f>=1) | actual PLA df/ep |
|---|---|---|---|---|---|---|---|---|---|
| T3 | teacher | 50 | 1.16 | 4.04 | 0.1347 | 0.0464 | 0.0578 | 0.188 | 0.0018 |
| T3 | cs3 | 50 | 1.28 | 2.04 | 0.0945 | 0.0300 | 0.0451 | 0.061 | 0.0026 |
| T4 | teacher | 50 | 0.72 | 5.72 | 0.1823 | 0.0679 | 0.0456 | 0.389 | 0.0048 |
| T4 | cs3 | 50 | 1.90 | 3.76 | 0.0763 | 0.0512 | 0.0522 | 0.192 | 0.0856 |
