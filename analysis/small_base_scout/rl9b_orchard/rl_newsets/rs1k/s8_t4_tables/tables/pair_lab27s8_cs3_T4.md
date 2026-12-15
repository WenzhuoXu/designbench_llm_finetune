# lab27 step 8 minus cs3 on T4 v4.2 held-out (9 of Orchard's 10 problems: step 8 was measured on drc's prelim file, 0060 for 0108), 27 pairs (problem x seed)

| problem | start | seed | valid share cs3 / lab27s8 | first feasible call cs3 / lab27s8 | feasible cs3 / lab27s8 | best/design0 cs3 / lab27s8 | best/ordinary cs3 / lab27s8 |
|---|---|---|---|---|---|---|---|
| T4_board_0018 | repair | 0 | 0.72 / 0.88 | 4 / 5 | 12 / 21 | - / - | 0.113 / 0.035 |
| T4_board_0018 | repair | 1 | 0.70 / 0.80 | 2 / 6 | 11 / 20 | - / - | 0.271 / 0.028 |
| T4_board_0018 | repair | 2 | 0.95 / 0.90 | 2 / 5 | 22 / 20 | - / - | 0.034 / 0.027 |
| T4_board_0024 | repair | 0 | 0.78 / 0.90 | 6 / 4 | 7 / 22 | - / - | 0.278 / 0.020 |
| T4_board_0024 | repair | 1 | 0.85 / 0.98 | 3 / 10 | 14 / 12 | - / - | 0.123 / 0.551 |
| T4_board_0024 | repair | 2 | 0.73 / 0.95 | 8 / 6 | 17 / 13 | - / - | 0.057 / 0.315 |
| T4_board_0025 | headroom | 0 | 0.93 / 0.85 | 9 / 6 | 17 / 14 | 0.089 / 0.127 | 0.102 / 0.147 |
| T4_board_0025 | headroom | 1 | 0.83 / 0.95 | 7 / 4 | 16 / 17 | 0.139 / 0.096 | 0.159 / 0.111 |
| T4_board_0025 | headroom | 2 | 0.88 / 0.85 | 4 / 3 | 18 / 14 | 0.128 / 0.133 | 0.147 / 0.152 |
| T4_board_0031 | headroom | 0 | 0.88 / 0.93 | 2 / 1 | 17 / 15 | 0.127 / 0.315 | 0.173 / 0.429 |
| T4_board_0031 | headroom | 1 | 0.85 / 0.63 | 3 / 12 | 22 / 16 | 0.121 / 0.028 | 0.165 / 0.038 |
| T4_board_0031 | headroom | 2 | 0.65 / 0.43 | 1 / 10 | 15 / 4 | 0.297 / 0.641 | 0.405 / 0.874 |
| T4_board_0044 | repair | 0 | 0.69 / 0.82 | 11 / 9 | 6 / 16 | - / - | 0.126 / 0.003 |
| T4_board_0044 | repair | 1 | 0.69 / 0.75 | 8 / 12 | 10 / 6 | - / - | 0.009 / 0.009 |
| T4_board_0044 | repair | 2 | 0.42 / 0.72 | 34 / 25 | 3 / 5 | - / - | 0.006 / 0.016 |
| T4_board_0051 | headroom | 0 | 0.73 / 0.98 | 2 / 4 | 11 / 27 | 0.239 / 0.001 | 0.262 / 0.001 |
| T4_board_0051 | headroom | 1 | 0.66 / 0.98 | 2 / 1 | 10 / 8 | 0.222 / 0.070 | 0.243 / 0.077 |
| T4_board_0051 | headroom | 2 | 0.93 / 0.85 | 2 / 5 | 17 / 14 | 0.110 / 0.159 | 0.120 / 0.174 |
| T4_board_0057 | headroom | 0 | 0.93 / 0.90 | 4 / 6 | 23 / 21 | 0.110 / 0.205 | 0.121 / 0.226 |
| T4_board_0057 | headroom | 1 | 0.80 / 0.93 | 1 / 1 | 18 / 19 | 0.138 / 0.185 | 0.152 / 0.204 |
| T4_board_0057 | headroom | 2 | 0.88 / 0.74 | 2 / 1 | 21 / 13 | 0.150 / 0.293 | 0.165 / 0.322 |
| T4_board_0084 | repair | 0 | 0.62 / 0.90 | 11 / 4 | 12 / 22 | - / - | 0.001 / 0.001 |
| T4_board_0084 | repair | 1 | 0.97 / 0.65 | 2 / 14 | 25 / 13 | - / - | 0.001 / 0.001 |
| T4_board_0084 | repair | 2 | 0.72 / 0.76 | 13 / 12 | 19 / 16 | - / - | 0.001 / 0.002 |
| T4_board_0091 | headroom | 0 | 0.88 / 0.79 | 2 / 2 | 13 / 9 | 0.324 / 0.547 | 0.346 / 0.584 |
| T4_board_0091 | headroom | 1 | 0.83 / 0.83 | 4 / 1 | 13 / 17 | 0.409 / 0.218 | 0.437 / 0.233 |
| T4_board_0091 | headroom | 2 | 0.98 / 0.83 | 1 / 10 | 23 / 16 | 0.067 / 0.098 | 0.072 / 0.104 |

Paired differences, lab27s8 minus cs3 (mean, se over pairs):

- all (27 pairs):
  - valid share +0.036 (se 0.032, n 27)
  - first feasible call +1.074 (se 0.953, n 27); feasible in cs3 only 0, in lab27s8 only 0
  - feasible designs of 40 -0.074 (se 1.407, n 27)
  - best / design0 +0.030 (se 0.041, n 15)
  - best / ordinary +0.022 (se 0.036, n 27)
  - best below cs3's best in 11 of 27
- repair starts (12 pairs):
  - valid share +0.095 (se 0.047, n 12)
  - first feasible call +0.667 (se 1.680, n 12); feasible in cs3 only 0, in lab27s8 only 0
  - feasible designs of 40 +2.333 (se 2.333, n 12)
  - best / design0 -
  - best / ordinary -0.001 (se 0.055, n 12)
  - best below cs3's best in 6 of 12
- headroom starts (15 pairs):
  - valid share -0.011 (se 0.041, n 15)
  - first feasible call +1.400 (se 1.116, n 15); feasible in cs3 only 0, in lab27s8 only 0
  - feasible designs of 40 -2.000 (se 1.612, n 15)
  - best / design0 +0.030 (se 0.041, n 15)
  - best / ordinary +0.040 (se 0.050, n 15)
  - best below cs3's best in 5 of 15
