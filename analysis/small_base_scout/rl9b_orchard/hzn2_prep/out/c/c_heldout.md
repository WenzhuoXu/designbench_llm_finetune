# Readout C, mode episodes

arms ['cs3']; problems 40; T4 forced log: False

## all (n 40; q_scale {'linear': 30, 'log': 10})

### cs3

- f at call 10: n 36: mean +0.293, median +0.187, p90 +0.901, min -0.672, max +1.472
- f at call 20: n 38: mean +0.577, median +0.514, p90 +1.304, min +0.002, max +2.033
- f at call 30: n 39: mean +0.690, median +0.670, p90 +1.588, min +0.030, max +2.074
- f at call 40: n 39: mean +0.752, median +0.722, p90 +1.700, min +0.060, max +2.074
- never feasible: 1; ending f > 1: 0.12; among those: n 5 TOO SMALL: mean +1.705, median +1.803, p90 +2.074, min +1.002, max +2.074
- share of calls at q = 1: +0.079 (se +0.038); first call at q = 1: n 5 TOO SMALL: mean +15.8, median +11.0, p90 +39.0, min +3.0, max +39.0; reached by call 10/20/40: 2/4/5


## T1 (n 10; q_scale {'linear': 10})

### cs3

- f at call 10: n 8 TOO SMALL: mean +0.392, median +0.288, p90 +0.985, min -0.274, max +0.985
- f at call 20: n 9 TOO SMALL: mean +0.513, median +0.514, p90 +0.986, min +0.002, max +0.986
- f at call 30: n 10: mean +0.660, median +0.752, p90 +0.937, min +0.030, max +0.988
- f at call 40: n 10: mean +0.721, median +0.763, p90 +0.994, min +0.060, max +1.002
- never feasible: 0; ending f > 1: 0.10; among those: n 1 TOO SMALL: mean +1.002, median +1.002, p90 +1.002, min +1.002, max +1.002
- share of calls at q = 1: +0.005 (se +0.005); first call at q = 1: n 1 TOO SMALL: mean +39.0, median +39.0, p90 +39.0, min +39.0, max +39.0; reached by call 10/20/40: 0/0/1


## T2 (n 10; q_scale {'linear': 10})

### cs3

- f at call 10: n 10: mean +0.423, median +0.234, p90 +1.054, min -0.672, max +1.472
- f at call 20: n 10: mean +0.899, median +0.602, p90 +1.657, min +0.130, max +2.033
- f at call 30: n 10: mean +1.066, median +0.794, p90 +1.796, min +0.152, max +2.074
- f at call 40: n 10: mean +1.154, median +0.909, p90 +1.948, min +0.169, max +2.074
- never feasible: 0; ending f > 1: 0.40; among those: n 4 TOO SMALL: mean +1.881, median +1.803, p90 +2.074, min +1.700, max +2.074
- share of calls at q = 1: +0.310 (se +0.129); first call at q = 1: n 4 TOO SMALL: mean +10.0, median +10.0, p90 +16.0, min +3.0, max +16.0; reached by call 10/20/40: 2/4/4


## T3 (n 10; q_scale {'linear': 10})

### cs3

- f at call 10: n 10: mean +0.266, median +0.257, p90 +0.430, min +0.053, max +0.561
- f at call 20: n 10: mean +0.549, median +0.578, p90 +0.737, min +0.262, max +0.764
- f at call 30: n 10: mean +0.628, median +0.670, p90 +0.793, min +0.355, max +0.889
- f at call 40: n 10: mean +0.685, median +0.722, p90 +0.870, min +0.371, max +0.949
- never feasible: 0; ending f > 1: 0.00; among those: n 0
- share of calls at q = 1: +0.000 (se +0.000); first call at q = 1: n 0; reached by call 10/20/40: 0/0/0


## T4 (n 10; q_scale {'log': 10})

### cs3

- f at call 10: n 8 TOO SMALL: mean +0.066, median -0.001, p90 +0.387, min -0.013, max +0.387
- f at call 20: n 9 TOO SMALL: mean +0.314, median +0.225, p90 +0.746, min +0.061, max +0.746
- f at call 30: n 9 TOO SMALL: mean +0.377, median +0.314, p90 +0.858, min +0.103, max +0.858
- f at call 40: n 9 TOO SMALL: mean +0.416, median +0.320, p90 +0.968, min +0.120, max +0.968
- never feasible: 1; ending f > 1: 0.00; among those: n 0
- share of calls at q = 1: +0.000 (se +0.000); first call at q = 1: n 0; reached by call 10/20/40: 0/0/0


## per problem

| problem | q = 1 share | first call at q = 1 | final f | first feasible call |
|---|---|---|---|---|
| T1_Peng_ACBC_Pin_3_0153 | 0.050 | 39 | +1.002 | 2 |
| T1_Peng_ACBC_Pin_3_0173 | 0.000 | None | +0.763 | 4 |
| T1_Tan_CLIA_Pin_3_0077 | 0.000 | None | +0.897 | 0 |
| T1_Tan_CLIA_Pin_3_0097 | 0.000 | None | +0.394 | 0 |
| T1_Tan_CLIA_Pin_3_0117 | 0.000 | None | +0.654 | 0 |
| T1_Tan_CLIA_Pin_3_0177 | 0.000 | None | +0.994 | 1 |
| T1_ldo_simple_0041 | 0.000 | None | +0.591 | 0 |
| T1_ldo_simple_0161 | 0.000 | None | +0.060 | 0 |
| T1_ldo_simple_0181 | 0.000 | None | +0.895 | 15 |
| T1_ldo_simple_0201 | 0.000 | None | +0.959 | 22 |
| T2_naca_0012 | 0.000 | None | +0.902 | 2 |
| T2_naca_0038 | 0.000 | None | +0.604 | 3 |
| T2_naca_0053 | 0.000 | None | +0.909 | 0 |
| T2_naca_0078 | 0.750 | 11 | +1.803 | 0 |
| T2_naca_0080 | 0.950 | 3 | +2.074 | 0 |
| T2_naca_0086 | 0.000 | None | +0.169 | 5 |
| T2_naca_0160 | 0.775 | 10 | +1.700 | 0 |
| T2_naca_0192 | 0.625 | 16 | +1.948 | 3 |
| T2_naca_0200 | 0.000 | None | +0.961 | 4 |
| T2_naca_0246 | 0.000 | None | +0.472 | 0 |
| T3_bridge_0011 | 0.000 | None | +0.722 | 0 |
| T3_bridge_0086 | 0.000 | None | +0.386 | 0 |
| T3_bridge_0155 | 0.000 | None | +0.371 | 5 |
| T3_bridge_0227 | 0.000 | None | +0.730 | 2 |
| T3_cantilever_0118 | 0.000 | None | +0.856 | 4 |
| T3_cantilever_0244 | 0.000 | None | +0.949 | 7 |
| T3_cantilever_0259 | 0.000 | None | +0.845 | 0 |
| T3_cantilever_0316 | 0.000 | None | +0.674 | 0 |
| T3_tower_0243 | 0.000 | None | +0.447 | 7 |
| T3_tower_0333 | 0.000 | None | +0.870 | 0 |
| T4_board_0014 | 0.000 | None | +0.968 | 8 |
| T4_board_0018 | 0.000 | None | +0.622 | 9 |
| T4_board_0024 | 0.000 | None | +0.320 | 6 |
| T4_board_0025 | 0.000 | None | +0.228 | 0 |
| T4_board_0031 | 0.000 | None | +0.433 | 0 |
| T4_board_0044 | 0.000 | None | – | None |
| T4_board_0051 | 0.000 | None | +0.120 | 0 |
| T4_board_0057 | 0.000 | None | +0.286 | 0 |
| T4_board_0084 | 0.000 | None | +0.633 | 12 |
| T4_board_0091 | 0.000 | None | +0.138 | 0 |
