# Value model V_F, fit report

PLAN_value_model_20261209.md part (A) with decisions 1-5. Units: remaining S_B-weighted level gain / S_fit,{F,phase}. Out-of-fold (OOF) rows: complete rows of stored episodes, predicted by a model fitted without their trajectory (5 folds by trajectory). EV wp = within problem; EV wpc = within problem at equal calls used, the groups alpha is computed on.

| family | head | rows (source_mc / _td) | S_fit | alpha | OOF rows (problems) | EV overall | EV within problem | EV wpc (rows) |
|---|---|---|---|---|---|---|---|---|
| T1 | repair | base_mc 234, cs3_mc 602, rl_mc 727, rl_td 6,268, teacher_mc 1,823, teacher_td 293 | 1.04 | 0.000 | 2,659 (25) | 0.561 | 0.343 | -0.288 (2,522) |
| T1 | improve | base_mc 309, cs3_mc 1,417, teacher_mc 3,167, teacher_td 226 | 0.5012 | 0.000 | 4,893 (48) | -0.787 | -1.488 | -3.349 (4,754) |
| T2 | repair | base_mc 88, cs3_mc 119, rl_mc 792, rl_td 614, teacher_mc 423 | 0.6329 | 0.265 | 630 (38) | 0.745 | 0.602 | -0.201 (587) |
| T2 | improve | base_mc 1,919, cs3_mc 1,886, rl_mc 2,940, rl_td 44,915, teacher_mc 4,775, teacher_td 324 | 0.4491 | 0.379 | 8,580 (50) | 0.741 | 0.714 | -0.104 (8,557) |
| T3 | repair | base_mc 68, cs3_mc 224, rl_mc 818, rl_td 2,739, teacher_mc 512 | 0.8827 | 0.863 | 804 (38) | 0.803 | 0.793 | 0.388 (694) |
| T3 | improve | base_mc 384, cs3_mc 1,787, rl_td 4,038, teacher_mc 4,018, teacher_td 602 | 0.1729 | 0.148 | 6,189 (50) | 0.625 | 0.643 | -0.286 (6,133) |
| T4 | repair | base_mc 16, cs3_mc 248, rl_mc 2,288, rl_td 3,153, teacher_mc 392 | 1.959 | 0.923 | 656 (38) | 0.904 | 0.872 | 0.724 (525) |
| T4 | improve | base_mc 491, cs3_mc 1,879, rl_mc 828, rl_td 13,224, teacher_mc 5,207, teacher_td 327 | 2.729 | 0.622 | 7,577 (50) | 0.850 | 0.844 | 0.148 (7,523) |

| family | arch | parameters | steps stage 1 / 2 | final loss stage 1 / 2 | seconds |
|---|---|---|---|---|---|
| T1 | set | 1,836,930 | 500 / 300 | 0.0692 / 0.0221 | 227.7 |
| T2 | set | 1,836,930 | 1378 / 376 | 0.0140 / 0.0145 | 294.6 |
| T3 | set | 1,836,930 | 500 / 300 | 0.0175 / 0.0141 | 531.2 |
| T4 | set | 1,836,930 | 657 / 300 | 0.0089 / 0.007 | 271.4 |
