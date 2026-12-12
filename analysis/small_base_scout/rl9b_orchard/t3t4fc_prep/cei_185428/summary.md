# Class-entry index, T3 / T4 train logs (2026-12-12T06:14:42)

Windows: improve state with >= 6 calls left, next 6 charged calls of the logged continuation. usable = six charged calls inside the log (pool: inside the verified span). new = first entry into a feasible class (from an existing hand-off); first_handoff = the window started with no raw-feasible design held. Routes of the first new entry: edit / repair (infeasible discrete edit, then feasible repair) / switch (parent switch). Rates per charged call over the disjoint tiling.

| family | key | src | policy | usable windows | pool prefixes | with new class | share | first route edit / repair / switch | problems: usable / with new class / edit / repair / switch | with any activation | start without hand-off | disjoint windows | new per call | activations per call |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T3 | T3 | hzn | hzn:merged_run3 | 1974 | 0 | 404 | 0.205 | 198 / 150 / 56 | 38 / 34 / 26 / 28 / 20 | 423 | 0 | 546 | 0.0375 | 0.0403 |
| T3 | T3 | pool | cs3 | 1424 | 1424 | 340 | 0.239 | 203 / 95 / 42 | 49 / 34 / 24 / 19 / 18 | 381 | 0 | 256 | 0.0475 | 0.0566 |
| T3 | T3 | rl | cap3 | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T3 | T3 | rl | cap4v | 920 | 0 | 396 | 0.430 | 319 / 56 / 21 | 95 / 92 / 87 / 34 / 6 | 424 | 0 | 920 | 0.1022 | 0.1257 |
| T3 | T3 | rl | cap5fv | 191 | 0 | 46 | 0.241 | 32 / 14 / 0 | 34 / 18 / 16 / 10 / 0 | 47 | 0 | 191 | 0.0506 | 0.0602 |
| T3 | T3 | rl | run1 | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T3 | T3 | rl | run2 | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T3 | T3 | rl | run2k | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T4 | T4_sheets_rot | hzn | hzn:merged_run3 | 1984 | 0 | 669 | 0.337 | 596 / 38 / 35 | 35 / 32 / 31 / 11 / 9 | 681 | 0 | 511 | 0.0949 | 0.0978 |
| T4 | T4_sheets_rot | pool | cs3 | 1601 | 1601 | 477 | 0.298 | 385 / 59 / 33 | 50 / 36 / 34 / 12 / 14 | 507 | 0 | 269 | 0.0991 | 0.1059 |
| T4 | T4_sheets_rot | rl | cap1 | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T4 | T4_sheets_rot | rl | cap2 | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T4 | T4_sheets_rot | rl | cap3 | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T4 | T4_sheets_rot | rl | cap4v | 440 | 0 | 286 | 0.650 | 271 / 13 / 2 | 70 / 60 / 59 / 12 / 1 | 287 | 0 | 440 | 0.2561 | 0.2655 |
| T4 | T4_sheets_rot | rl | cap5fv | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T4 | T4_sheets_rot | rl | run1 | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T4 | T4_sheets_rot | rl | run2 | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T4 | T4_sheets_rot | rl | run2k | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T4 | T4_sheets_rot_layout | hzn | hzn:merged_run3 | 1984 | 0 | 1204 | 0.607 | 1109 / 54 / 41 | 35 / 35 / 35 / 14 / 13 | 1224 | 0 | 511 | 0.1667 | 0.1716 |
| T4 | T4_sheets_rot_layout | pool | cs3 | 1601 | 1601 | 916 | 0.572 | 824 / 61 / 31 | 50 / 50 / 50 / 16 / 17 | 934 | 0 | 269 | 0.1747 | 0.1809 |
| T4 | T4_sheets_rot_layout | rl | cap1 | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T4 | T4_sheets_rot_layout | rl | cap2 | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T4 | T4_sheets_rot_layout | rl | cap3 | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T4 | T4_sheets_rot_layout | rl | cap4v | 440 | 0 | 370 | 0.841 | 356 / 13 / 1 | 70 / 69 / 69 / 12 / 1 | 371 | 0 | 440 | 0.3826 | 0.3924 |
| T4 | T4_sheets_rot_layout | rl | cap5fv | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T4 | T4_sheets_rot_layout | rl | run1 | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T4 | T4_sheets_rot_layout | rl | run2 | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T4 | T4_sheets_rot_layout | rl | run2k | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | 0 | 0 | 0 | - | - |

Files: 78649; errors 0; skipped {"family": 37574, "not an improve state with >= 6 calls": 14082, "repair session": 1242}.
