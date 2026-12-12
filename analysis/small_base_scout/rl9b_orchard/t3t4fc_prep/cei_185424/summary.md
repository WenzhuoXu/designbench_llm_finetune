# Class-entry index, T3 / T4 train logs (2026-12-12T06:09:50)

Windows: improve state with >= 6 calls left, next 6 charged calls of the logged continuation. usable = six charged calls inside the log (pool: inside the verified span). new = first entry into a feasible class (from an existing hand-off); first_handoff = the window started with no model-produced feasible design. Routes of the first new entry: edit / repair (infeasible discrete edit, then feasible repair) / switch (parent switch). Rates per charged call over the disjoint tiling.

| family | key | src | policy | usable windows | pool prefixes | with new class | share | first route edit / repair / switch | with any activation | start without hand-off | disjoint windows | new per call | activations per call |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T3 | T3 | hzn | hzn:merged_run3 | 1974 | 0 | 387 | 0.196 | 199 / 144 / 44 | 406 | 93 | 546 | 0.0357 | 0.0385 |
| T3 | T3 | pool | cs3 | 1424 | 1424 | 340 | 0.239 | 203 / 95 / 42 | 381 | 26 | 256 | 0.0475 | 0.0566 |
| T3 | T3 | rl | cap3 | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T3 | T3 | rl | cap4v | 920 | 0 | 388 | 0.422 | 300 / 54 / 34 | 416 | 148 | 920 | 0.0971 | 0.1178 |
| T3 | T3 | rl | cap5fv | 191 | 0 | 44 | 0.230 | 29 / 13 / 2 | 45 | 28 | 191 | 0.0480 | 0.0558 |
| T3 | T3 | rl | run1 | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T3 | T3 | rl | run2 | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T3 | T3 | rl | run2k | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T4 | T4_sheets_rot | hzn | hzn:merged_run3 | 1984 | 0 | 647 | 0.326 | 590 / 33 / 24 | 659 | 90 | 511 | 0.0894 | 0.0923 |
| T4 | T4_sheets_rot | pool | cs3 | 1601 | 1601 | 465 | 0.290 | 372 / 60 / 33 | 495 | 32 | 269 | 0.0954 | 0.1022 |
| T4 | T4_sheets_rot | rl | cap1 | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T4 | T4_sheets_rot | rl | cap2 | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T4 | T4_sheets_rot | rl | cap3 | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T4 | T4_sheets_rot | rl | cap4v | 440 | 0 | 279 | 0.634 | 263 / 11 / 5 | 280 | 180 | 440 | 0.2114 | 0.2193 |
| T4 | T4_sheets_rot | rl | cap5fv | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T4 | T4_sheets_rot | rl | run1 | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T4 | T4_sheets_rot | rl | run2 | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T4 | T4_sheets_rot | rl | run2k | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T4 | T4_sheets_rot_layout | hzn | hzn:merged_run3 | 1984 | 0 | 1183 | 0.596 | 1104 / 47 / 32 | 1203 | 90 | 511 | 0.1575 | 0.1624 |
| T4 | T4_sheets_rot_layout | pool | cs3 | 1601 | 1601 | 904 | 0.565 | 811 / 62 / 31 | 922 | 32 | 269 | 0.1691 | 0.1753 |
| T4 | T4_sheets_rot_layout | rl | cap1 | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T4 | T4_sheets_rot_layout | rl | cap2 | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T4 | T4_sheets_rot_layout | rl | cap3 | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T4 | T4_sheets_rot_layout | rl | cap4v | 440 | 0 | 364 | 0.827 | 350 / 12 / 2 | 365 | 180 | 440 | 0.3227 | 0.3322 |
| T4 | T4_sheets_rot_layout | rl | cap5fv | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T4 | T4_sheets_rot_layout | rl | run1 | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T4 | T4_sheets_rot_layout | rl | run2 | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 | 0 | 0 | - | - |
| T4 | T4_sheets_rot_layout | rl | run2k | 0 | 0 | 0 | 0.000 | 0 / 0 / 0 | 0 | 0 | 0 | - | - |

Files: 78649; errors 0; skipped {"family": 37574, "not an improve state with >= 6 calls": 14082, "repair session": 1242}.
