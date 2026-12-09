# cap3 reset bank, rule resize

50 qualified problems; draws per band per problem: b0 80, b1 80, b2 80; wall 4 s.

| band | problems with >= 1 kept reset: resize / old rule / either | kept resets: resize / old rule | unique draws solved at R_MAX | infeasible at R_MAX | reverted members, median (kept / all solved) | mass excess over A %, median (kept) [IQR] | sized design lighter than A | evaluations |
|---|---|---|---|---|---|---|---|---|
| b0 | 31 / 25 / 33 | 146 / 82 | 3727 | 3569 (95.8%) | 5.0 / 6 | 4.6 [1.0-9.4] | 12 | 15621 |
| b1 | 13 / 8 / 16 | 51 / 29 | 3882 | 3831 (98.7%) | 9 / 12.0 | 15.7 [6.7-20.2] | 0 | 10965 |
| b2 | 7 / 6 / 11 | 21 / 18 | 3731 | 3710 (99.4%) | 26 / 25 | 81.0 [9.4-155.7] | 0 | 11348 |

Sample of 5 kept resets: one reverted member converted back to A's installed / material / radius, looked up among the designs already solved for the problem (search stage ii, old-rule bank, this rule's R_MAX and final designs); no new solve.

| problem | band | reverted | excess % | conversions with a logged solve | best recovered share of the excess |
|---|---|---|---|---|---|
| T3_bridge_0254 | b0 | 6 | 40.1 | 0 of 6 | - |
| T3_tower_0144 | b0 | 3 | 1.4 | 0 of 3 | - |
| T3_bridge_0164 | b0 | 1 | 0.0 | 0 of 1 | - |
| T3_bridge_0200 | b0 | 7 | 6.9 | 0 of 7 | - |
| T3_cantilever_0238 | b0 | 6 | 7.8 | 0 of 6 | - |
