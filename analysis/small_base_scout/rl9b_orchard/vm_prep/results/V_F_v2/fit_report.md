# Value model V_F, fit report

PLAN_value_model_20261209.md part (A) with decisions 1-5. Units: remaining S_B-weighted level gain / S_fit,{F,phase}. Out-of-fold (OOF) rows: complete rows of stored episodes, predicted by a model fitted without their trajectory (5 folds by trajectory). EV wp = within problem; EV wpc = within problem at equal calls used, the groups alpha is computed on.

| family | head | rows (source_mc / _td) | S_fit | alpha | OOF rows (problems) | EV overall | EV within problem | EV wpc (rows) |
|---|---|---|---|---|---|---|---|---|
| T1 | repair | base_mc 234, cs3_mc 602, rl_mc 733, rl_td 6,311, teacher_mc 1,823, teacher_td 293 | 1.039 | 1.000 | 2,659 (25) | 0.463 | 0.360 | -0.177 (2,522) |
| T1 | improve | base_mc 309, cs3_mc 1,417, teacher_mc 3,167, teacher_td 226 | 0.5012 | 0.000 | 4,893 (48) | 0.715 | 0.605 | 0.530 (4,754) |
| T2 | repair | base_mc 88, cs3_mc 119, rl_mc 797, rl_td 624, teacher_mc 423 | 0.6329 | 0.933 | 630 (38) | 0.683 | 0.629 | -0.106 (587) |
| T2 | improve | base_mc 1,919, cs3_mc 1,886, rl_mc 2,940, rl_td 45,236, teacher_mc 4,775, teacher_td 324 | 0.4491 | 0.936 | 8,580 (50) | 0.717 | 0.709 | -0.068 (8,557) |
| T3 | repair | base_mc 68, cs3_mc 224, rl_mc 824, rl_td 2,763, teacher_mc 512 | 0.8834 | 1.000 | 804 (38) | 0.707 | 0.786 | 0.494 (694) |
| T3 | improve | base_mc 384, cs3_mc 1,787, rl_td 4,843, teacher_mc 4,018, teacher_td 602 | 0.1729 | 0.000 | 6,189 (50) | 0.280 | 0.362 | -1.225 (6,133) |
| T4 | repair | base_mc 16, cs3_mc 248, rl_mc 2,308, rl_td 3,159, teacher_mc 392 | 1.958 | 1.000 | 656 (38) | 0.873 | 0.888 | 0.807 (525) |
| T4 | improve | base_mc 491, cs3_mc 1,879, rl_mc 917, rl_td 14,317, teacher_mc 5,207, teacher_td 327 | 2.715 | 1.000 | 7,577 (50) | 0.710 | 0.788 | 0.125 (7,523) |

Same problem AND same policy source at equal calls used, on groups left out of the fit as a whole, rows after the shared start state (j > 0), complete rows (realized remaining gain). Teacher: the teacher's seeds of one problem. Sibling: one RL sibling group (same update, same restored start). alpha deployed = the sibling-group figure.

| family | head | teacher groups: rows (groups) | EV | slope (se) | sibling groups: rows (groups) | EV | slope (se) | alpha deployed |
|---|---|---|---|---|---|---|---|---|
| T1 | repair | 1,138 (339) | 0.049 | 0.76 (0.11) | 137 (54) | 0.418 | 2.81 (0.20) | 1.000 |
| T1 | improve | 28 (14) | - | - | 0 (0) | - | - | 0.000 |
| T2 | repair | 134 (49) | 0.352 | 1.01 (0.15) | 159 (66) | 0.344 | 0.93 (0.13) | 0.933 |
| T2 | improve | 1,406 (469) | 0.225 | 0.97 (0.06) | 2,353 (584) | 0.003 | 0.94 (0.39) | 0.936 |
| T3 | repair | 225 (88) | 0.660 | 1.54 (0.08) | 156 (64) | 0.620 | 1.05 (0.09) | 1.000 |
| T3 | improve | 1,002 (362) | 0.123 | 0.70 (0.07) | 0 (0) | - | - | 0.000 |
| T4 | repair | 128 (47) | 0.943 | 1.19 (0.02) | 344 (159) | 0.933 | 1.21 (0.02) | 1.000 |
| T4 | improve | 1,922 (534) | 0.255 | 0.80 (0.04) | 691 (162) | 0.025 | 1.62 (0.41) | 1.000 |

| family | arch | parameters | steps stage 1 / 2 | final loss stage 1 / 2 | seconds |
|---|---|---|---|---|---|
| T1 | set | 1,836,930 | 1500 / 300 | 0.0096 / 0.0051 | 750.6 |
| T2 | set | 1,836,930 | 1500 / 379 | 0.0141 / 0.0126 | 605.9 |
| T3 | set | 1,836,930 | 500 / 300 | 0.0175 / 0.0137 | 946.4 |
| T4 | set | 1,836,930 | 1500 / 300 | 0.0058 / 0.0037 | 800.1 |
