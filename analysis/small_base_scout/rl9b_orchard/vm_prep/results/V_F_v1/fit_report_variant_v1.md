# Value model V_F, fit report

PLAN_value_model_20261209.md part (A) with decisions 1-5. Units: remaining S_B-weighted level gain / S_fit,{F,phase}. Out-of-fold (OOF) rows: complete rows of stored episodes, predicted by a model fitted without their trajectory (5 folds by trajectory). EV wp = within problem; EV wpc = within problem at equal calls used, the groups alpha is computed on.

| family | head | rows (source_mc / _td) | S_fit | alpha | OOF rows (problems) | EV overall | EV within problem | EV wpc (rows) |
|---|---|---|---|---|---|---|---|---|
| T1 | repair | base_mc 234, cs3_mc 602, rl_mc 727, rl_td 6,268, teacher_mc 1,823, teacher_td 293 | 1.04 | 0.000 | 2,659 (25) | 0.607 | 0.403 | -0.185 (2,522) |
| T1 | improve | base_mc 309, cs3_mc 1,417, teacher_mc 3,167, teacher_td 226 | 0.5012 | 0.000 | 4,893 (48) | -0.791 | -1.323 | -2.824 (4,754) |
| T2 | repair | base_mc 88, cs3_mc 119, rl_mc 792, rl_td 614, teacher_mc 423 | 0.6329 | 0.299 | 630 (38) | 0.761 | 0.620 | -0.165 (587) |
| T2 | improve | base_mc 1,919, cs3_mc 1,886, rl_mc 2,940, rl_td 44,915, teacher_mc 4,775, teacher_td 324 | 0.4491 | 0.452 | 8,580 (50) | 0.756 | 0.730 | -0.036 (8,557) |
| T3 | repair | base_mc 68, cs3_mc 224, rl_mc 818, rl_td 2,739, teacher_mc 512 | 0.8827 | 0.857 | 804 (38) | 0.865 | 0.856 | 0.538 (694) |
| T3 | improve | base_mc 384, cs3_mc 1,787, rl_td 4,038, teacher_mc 4,018, teacher_td 602 | 0.1729 | 0.216 | 6,189 (50) | 0.578 | 0.612 | -0.336 (6,133) |
| T4 | repair | base_mc 16, cs3_mc 248, rl_mc 2,288, rl_td 3,153, teacher_mc 392 | 1.959 | 0.897 | 656 (38) | 0.939 | 0.915 | 0.796 (525) |
| T4 | improve | base_mc 491, cs3_mc 1,879, rl_mc 828, rl_td 13,224, teacher_mc 5,207, teacher_td 327 | 2.729 | 0.608 | 7,577 (50) | 0.845 | 0.842 | 0.150 (7,523) |

| family | arch | parameters | steps stage 1 / 2 | final loss stage 1 / 2 | seconds |
|---|---|---|---|---|---|
| T1 | set | 1,836,930 | 1500 / 300 | 0.0164 / 0.0061 | 383.0 |
| T2 | set | 1,836,930 | 1500 / 376 | 0.0139 / 0.0131 | 346.9 |
| T3 | set | 1,836,930 | 1500 / 300 | 0.0126 / 0.0126 | 1043.6 |
| T4 | set | 1,836,930 | 1500 / 300 | 0.0060 / 0.0037 | 417.5 |
