# Readout C, mode episodes

arms ['teacher', 'cs3']; problems 200; T4 forced log: True

## all (n 200; q_scale {'linear': 150, 'log': 50})

### teacher

- f at call 10: n 183: mean +1.439, median +1.208, p90 +3.054, min -8.309, max +18.823
- f at call 20: n 193: mean +1.540, median +1.588, p90 +3.775, min -46.805, max +22.762
- f at call 30: n 195: mean +2.262, median +1.745, p90 +4.204, min -15.361, max +30.611
- f at call 40: n 197: mean +2.463, median +1.884, p90 +4.445, min -9.944, max +37.070
- never feasible: 3; ending f > 1: 0.74; among those: n 149: mean +3.240, median +2.323, p90 +5.006, min +1.013, max +37.070
- share of calls at q = 1: +0.588 (se +0.028); first call at q = 1: n 149: mean +9.4, median +6.0, p90 +25.0, min +1.0, max +40.0; reached by call 10/20/40: 105/128/149

### cs3

- f at call 10: n 169: mean +1.052, median +0.706, p90 +2.506, min -14.004, max +34.605
- f at call 20: n 188: mean +1.644, median +1.207, p90 +3.154, min -9.747, max +56.326
- f at call 30: n 190: mean +1.996, median +1.457, p90 +3.243, min -9.321, max +68.375
- f at call 40: n 193: mean +2.253, median +1.548, p90 +3.639, min -7.437, max +79.476
- never feasible: 7; ending f > 1: 0.69; among those: n 138: mean +3.069, median +1.963, p90 +4.175, min +1.002, max +79.476
- share of calls at q = 1: +0.467 (se +0.027); first call at q = 1: n 138: mean +13.9, median +11.0, p90 +31.0, min +1.0, max +40.0; reached by call 10/20/40: 65/106/138

- final f, teacher - cs3 (both feasible, n 193): mean +0.290 (se +0.242), median +0.268, W/L 143/49

## T1 (n 50; q_scale {'linear': 50})

### teacher

- f at call 10: n 34: mean +2.133, median +1.581, p90 +5.159, min -8.309, max +18.823
- f at call 20: n 43: mean +0.731, median +1.767, p90 +5.306, min -46.805, max +22.762
- f at call 30: n 45: mean +2.960, median +1.944, p90 +7.631, min -15.361, max +30.611
- f at call 40: n 47: mean +3.224, median +1.977, p90 +7.809, min -9.944, max +37.070
- never feasible: 3; ending f > 1: 0.72; among those: n 36: mean +4.705, median +2.174, p90 +11.566, min +1.013, max +37.070
- share of calls at q = 1: +0.568 (se +0.059); first call at q = 1: n 36: mean +9.4, median +5.0, p90 +26.0, min +1.0, max +40.0; reached by call 10/20/40: 26/31/36

### cs3

- f at call 10: n 30: mean +2.458, median +1.366, p90 +5.193, min -14.004, max +34.605
- f at call 20: n 38: mean +3.215, median +1.667, p90 +7.484, min -9.747, max +56.326
- f at call 30: n 40: mean +3.626, median +1.754, p90 +5.208, min -9.321, max +68.375
- f at call 40: n 43: mean +4.061, median +1.773, p90 +8.247, min -7.437, max +79.476
- never feasible: 7; ending f > 1: 0.64; among those: n 32: mean +5.783, median +2.249, p90 +8.513, min +1.002, max +79.476
- share of calls at q = 1: +0.486 (se +0.060); first call at q = 1: n 32: mean +10.7, median +6.0, p90 +32.0, min +1.0, max +36.0; reached by call 10/20/40: 21/27/32

- final f, teacher - cs3 (both feasible, n 43): mean -0.409 (se +1.056), median +0.125, W/L 32/11

## T2 (n 50; q_scale {'linear': 50})

### teacher

- f at call 10: n 50: mean +0.169, median +0.197, p90 +0.547, min -1.280, max +0.938
- f at call 20: n 50: mean +0.574, median +0.414, p90 +1.251, min -0.052, max +1.764
- f at call 30: n 50: mean +0.863, median +0.677, p90 +1.638, min +0.045, max +2.054
- f at call 40: n 50: mean +1.075, median +0.950, p90 +1.884, min +0.054, max +2.341
- never feasible: 0; ending f > 1: 0.46; among those: n 23: mean +1.629, median +1.624, p90 +2.027, min +1.057, max +2.341
- share of calls at q = 1: +0.203 (se +0.036); first call at q = 1: n 23: mean +23.3, median +23.0, p90 +36.0, min +14.0, max +39.0; reached by call 10/20/40: 0/10/23

### cs3

- f at call 10: n 49: mean +0.173, median +0.153, p90 +0.577, min -0.977, max +0.922
- f at call 20: n 50: mean +0.491, median +0.453, p90 +0.986, min -0.139, max +1.527
- f at call 30: n 50: mean +0.792, median +0.646, p90 +1.527, min -0.019, max +1.725
- f at call 40: n 50: mean +0.962, median +0.848, p90 +1.641, min +0.098, max +1.919
- never feasible: 0; ending f > 1: 0.42; among those: n 21: mean +1.490, median +1.532, p90 +1.853, min +1.021, max +1.919
- share of calls at q = 1: +0.163 (se +0.032); first call at q = 1: n 21: mean +25.4, median +24.0, p90 +37.0, min +12.0, max +39.0; reached by call 10/20/40: 0/5/21

- final f, teacher - cs3 (both feasible, n 50): mean +0.113 (se +0.077), median +0.043, W/L 28/22

## T3 (n 50; q_scale {'linear': 50})

### teacher

- f at call 10: n 49: mean +1.345, median +1.258, p90 +2.485, min -1.949, max +6.724
- f at call 20: n 50: mean +1.803, median +1.792, p90 +3.204, min -2.085, max +7.170
- f at call 30: n 50: mean +2.108, median +1.913, p90 +3.483, min -1.928, max +7.337
- f at call 40: n 50: mean +2.289, median +1.981, p90 +4.325, min -1.429, max +7.423
- never feasible: 0; ending f > 1: 0.84; among those: n 42: mean +2.671, median +2.323, p90 +4.445, min +1.229, max +7.423
- share of calls at q = 1: +0.718 (se +0.048); first call at q = 1: n 42: mean +6.8, median +5.0, p90 +12.0, min +1.0, max +25.0; reached by call 10/20/40: 36/40/42

### cs3

- f at call 10: n 48: mean +0.747, median +0.875, p90 +1.798, min -4.065, max +5.304
- f at call 20: n 50: mean +1.302, median +1.346, p90 +2.144, min -1.583, max +6.212
- f at call 30: n 50: mean +1.545, median +1.514, p90 +2.500, min -1.583, max +6.664
- f at call 40: n 50: mean +1.702, median +1.567, p90 +2.780, min -1.583, max +6.665
- never feasible: 0; ending f > 1: 0.78; among those: n 39: mean +2.121, median +2.006, p90 +3.043, min +1.017, max +6.665
- share of calls at q = 1: +0.565 (se +0.050); first call at q = 1: n 39: mean +12.0, median +10.0, p90 +27.0, min +2.0, max +40.0; reached by call 10/20/40: 21/34/39

- final f, teacher - cs3 (both feasible, n 50): mean +0.587 (se +0.152), median +0.315, W/L 38/12

## T4 (n 50; q_scale {'log': 50})

### teacher

- f at call 10: n 50: mean +2.327, median +1.976, p90 +3.708, min +0.254, max +7.663
- f at call 20: n 50: mean +2.940, median +2.760, p90 +4.836, min +0.743, max +8.165
- f at call 30: n 50: mean +3.186, median +2.919, p90 +5.268, min +0.791, max +8.390
- f at call 40: n 50: mean +3.310, median +3.238, p90 +5.491, min +0.869, max +8.473
- never feasible: 0; ending f > 1: 0.96; among those: n 48: mean +3.411, median +3.277, p90 +6.122, min +1.045, max +8.473
- share of calls at q = 1: +0.861 (se +0.029); first call at q = 1: n 48: mean +5.1, median +4.0, p90 +11.0, min +1.0, max +26.0; reached by call 10/20/40: 43/47/48

### cs3

- f at call 10: n 42: mean +1.423, median +1.160, p90 +2.803, min -0.087, max +6.561
- f at call 20: n 50: mean +1.945, median +1.687, p90 +3.331, min +0.200, max +6.632
- f at call 30: n 50: mean +2.348, median +2.200, p90 +3.564, min +0.343, max +6.640
- f at call 40: n 50: mean +2.539, median +2.257, p90 +3.828, min +0.395, max +8.062
- never feasible: 0; ending f > 1: 0.92; among those: n 46: mean +2.706, median +2.312, p90 +4.271, min +1.034, max +8.062
- share of calls at q = 1: +0.652 (se +0.041); first call at q = 1: n 46: mean +12.6, median +10.0, p90 +28.0, min +2.0, max +39.0; reached by call 10/20/40: 23/40/46

- final f, teacher - cs3 (both feasible, n 50): mean +0.770 (se +0.122), median +0.428, W/L 45/4
