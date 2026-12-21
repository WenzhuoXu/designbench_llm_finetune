# Criterion 2 baselines: base 9B, base 27B, teacher (12-21)

Held-out files T1pub (4 problems), T2pub/T3/T4 (10 problems each), seeds 0-2, 40-call episodes under the line's contract
(harness dopt 55159df, think 8000, answer 1024). SE over problems / SE over seeds.

## Raw S_B (episode footers)

drc /storage/wxu/done_c2/tables/base_SB.{md,json}, built by `sb_table.py` from meas_{9b,27b}/runs/episodes_*.
Same S_B and SE-over-problems as the harness score files meas_*/runs/score_<FAM>.json.

| line | family | n | S_B | SE problems | SE seeds | feasible at B |
|---|---|---|---|---|---|---|
| base9b | T1pub | 12 | 0.234 | 0.133 | 0.071 | 5/12 (0.42) |
| base9b | T2pub | 30 | 0.612 | 0.018 | 0.018 | 30/30 (1.00) |
| base9b | T3 | 30 | 0.425 | 0.036 | 0.032 | 28/30 (0.93) |
| base9b | T4 | 30 | 0.348 | 0.072 | 0.025 | 21/30 (0.70) |
| base27b | T1pub | 12 | 0.471 | 0.097 | 0.067 | 11/12 (0.92) |
| base27b | T2pub | 30 | 0.671 | 0.021 | 0.010 | 30/30 (1.00) |
| base27b | T3 | 30 | 0.647 | 0.034 | 0.018 | 29/30 (0.97) |
| base27b | T4 | 30 | 0.782 | 0.020 | 0.015 | 30/30 (1.00) |

## q_40 raw -> after the family's finisher (score_c2.py)

| line | family | feasible eps | q_40 raw | finished | finisher calls (mean) | table |
|---|---|---|---|---|---|---|
| base9b | T1pub | 5/12 | .317 (.164/.072) | .368 (.210/.080) | 6,579 | trace done_c2/tables/T1pub_9b.json |
| base9b | T2pub | 30/30 | .653 (.022/.019) | .870 (.020/.023) | 518 | trace done_c2/tables/T2pub_9b.json |
| base9b | T3 | 28/30 | .485 (.026/.036) | .864 (.047/.060) | 3,261 | drc done_c2/tables/T3_9b.json |
| base9b | T4 | 21/30 | .385 (.079/.036) | .395 (.081/.036) | 78 | drc done_c2/tables/T4_9b.json |
| base27b | T1pub | 11/12 | | running (trace j3785) | | |
| base27b | T2pub | 30/30 | | running (trace j3785) | | |
| base27b | T3 | 29/30 | .734 (.030/.028) | .950 (.032/.032) | 1,653 | drc done_c2/tables/T3_27b.json |
| base27b | T4 | 30/30 | .868 (.024/.008) | .876 (.023/.008) | 29 | drc done_c2/tables/T4_27b.json |
| teacher | T1pub | 9/12 | .556 (.153/.035) | .566 (.149/.030) | 2,177 | trace done_c2/tables/T1pub_teacher.json |
| teacher | T2pub | 30/30 | .878 (.016/.005) | .947 (.012/.005) | 343 | trace done_c2/tables/T2pub_teacher.json |
| teacher | T3 | 30/30 | .764 (.020/.016) | .973 (.008/.005) | 2,082 | drc done_c2/tables/T3_teacher.json |
| teacher | T4 | 30/30 | .868 (.019/.001) | .875 (.018/.001) | 30 | drc done_c2/tables/T4_teacher.json |

T3 level (a): base27b .733 -> .949, teacher .763 -> .970.
Objective medians raw -> finished: base27b T3 1036.3 -> 785.9, T4 .270 -> .237; teacher T3 1050.2 -> 803.5.
Stop codes: base27b T3 trust-region stop 29 (ratio 26, restore_stall 3); T4 converged 27, converged+worse_than_start 3.
Teacher spend 8.36 USD in total.
