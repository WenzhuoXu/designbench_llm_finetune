# Readout E item 4: ordinary-to-better witness gaps

rel gap = |o - b| / |o|; log gap = |ln(b / o)|; v4 = the train-style better witness stored in the v4.1 files; record better on v4 scale = f of the record better witness with the v4 better (family scale; T4 log, others linear) and with linear scale

## train (/project/community/wxu2/dopt/data/families/v4/T1/train.jsonl, /project/community/wxu2/dopt/data/families/v4/T2/train.jsonl, /project/community/wxu2/dopt/data/families/v4/T3/train.jsonl, /project/community/wxu2/dopt/data/families/v4/T4/train.jsonl)

| family (n) | quantity | median [q1, q3] | min | max |
|---|---|---|---|---|
| T1 (50) | rel_gap | 0.290 [0.188, 0.439] | 0.001 | 0.987 |
| T1 (50) | log_gap | 0.343 [0.208, 0.577] | 0.001 | 4.314 |
| T2 (50) | rel_gap | 0.323 [0.259, 0.472] | 0.141 | 3.201 |
| T2 (50) | log_gap | 0.280 [0.230, 0.386] | 0.132 | 1.435 |
| T3 (50) | rel_gap | 0.124 [0.085, 0.154] | 0.025 | 0.224 |
| T3 (50) | log_gap | 0.133 [0.088, 0.168] | 0.026 | 0.254 |
| T4 (50) | rel_gap | 0.841 [0.600, 0.929] | 0.368 | 0.997 |
| T4 (50) | log_gap | 1.860 [0.916, 2.643] | 0.459 | 5.764 |

## heldout_v4_witnesses (/project/community/wxu2/dopt/data/families/v4/T1/heldout.jsonl, /project/community/wxu2/dopt/data/families/v4/T2/heldout.jsonl, /project/community/wxu2/dopt/data/families/v4/T3/heldout.jsonl, /project/community/wxu2/dopt/data/families/v4/T4/heldout.jsonl)

| family (n) | quantity | median [q1, q3] | min | max |
|---|---|---|---|---|
| T1 (10) | rel_gap | 0.224 [0.058, 0.307] | 0.020 | 0.377 |
| T1 (10) | log_gap | 0.253 [0.060, 0.368] | 0.020 | 0.473 |
| T2 (10) | rel_gap | 0.245 [0.209, 0.392] | 0.165 | 3.549 |
| T2 (10) | log_gap | 0.219 [0.190, 0.330] | 0.153 | 1.515 |
| T3 (10) | rel_gap | 0.118 [0.078, 0.153] | 0.032 | 0.164 |
| T3 (10) | log_gap | 0.125 [0.082, 0.166] | 0.033 | 0.179 |
| T4 (10) | rel_gap | 0.676 [0.396, 0.901] | 0.280 | 0.956 |
| T4 (10) | log_gap | 1.161 [0.504, 2.340] | 0.328 | 3.115 |

## heldout_record (/project/community/wxu2/dopt/data/families/v4.1/T1/heldout.jsonl, /project/community/wxu2/dopt/data/families/v4/T2/heldout.jsonl, /project/community/wxu2/dopt/data/families/v4.1/T3/heldout.jsonl, /project/community/wxu2/dopt/data/families/v4.1/T4/heldout_rev2.jsonl)

| family (n) | quantity | median [q1, q3] | min | max |
|---|---|---|---|---|
| T1 (10) | rel_gap | 0.874 [0.581, 0.932] | 0.389 | 0.983 |
| T1 (10) | log_gap | 2.112 [0.895, 2.700] | 0.492 | 4.060 |
| T1 (10) | v4_rel_gap | 0.224 [0.058, 0.307] | 0.020 | 0.377 |
| T1 (10) | v4_log_gap | 0.253 [0.060, 0.368] | 0.020 | 0.473 |
| T1 (10) | record_better_on_v4_scale | 3.629 [2.649, 20.148] | 1.206 | 45.709 |
| T1 (10) | record_better_on_v4_scale_linear | 3.629 [2.649, 20.148] | 1.206 | 45.709 |
| T2 (10) | rel_gap | 0.245 [0.209, 0.392] | 0.165 | 3.549 |
| T2 (10) | log_gap | 0.219 [0.190, 0.330] | 0.153 | 1.515 |
| T3 (10) | rel_gap | 0.333 [0.293, 0.350] | 0.191 | 0.409 |
| T3 (10) | log_gap | 0.405 [0.347, 0.431] | 0.212 | 0.527 |
| T3 (10) | v4_rel_gap | 0.118 [0.078, 0.153] | 0.032 | 0.164 |
| T3 (10) | v4_log_gap | 0.125 [0.082, 0.166] | 0.033 | 0.179 |
| T3 (10) | record_better_on_v4_scale | 2.668 [2.030, 3.592] | 1.788 | 10.824 |
| T3 (10) | record_better_on_v4_scale_linear | 2.668 [2.030, 3.592] | 1.788 | 10.824 |
| T4 (10) | rel_gap | 0.993 [0.983, 0.999] | 0.974 | 1.000 |
| T4 (10) | log_gap | 4.988 [4.089, 6.763] | 3.638 | 8.489 |
| T4 (10) | v4_rel_gap | 0.676 [0.396, 0.901] | 0.280 | 0.956 |
| T4 (10) | v4_log_gap | 1.161 [0.504, 2.340] | 0.328 | 3.115 |
| T4 (10) | record_better_on_v4_scale | 4.287 [3.287, 9.459] | 2.005 | 11.363 |
| T4 (10) | record_better_on_v4_scale_linear | 1.477 [1.110, 2.492] | 1.046 | 3.481 |

