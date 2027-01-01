# Task 9.6 (Task 8.11): base 27B on the ten held-out T4 boards, seeds 0-8

**Base 27B is ahead of fcr1g17 by .127 in S_40 and .099 in finished q_40 over nine seeds, on every one of the ten boards.** It is
ahead of cs3 by .221 and .197. fcr1g17 - cs3 over the same seeds is +.097 finished q_40.

Run ended 01-01 13:42 with 60 new episodes (seeds 3-8) beside the 30 stored ones, 90/90 verified, no failed footer. q is on the
held-out record scale (log). Every episode is rescored on `data/T4.jsonl` (sha256 26ee7d18).

## 1. Pairs

d (se boards; se seeds).

| pair | seeds | S_40 | raw q_40 | finished q_40 |
|---|---|---|---|---|
| fcr1g17 - base 27B | 0-8 | -.127 (.021; .009) | -.107 (.022; .008) | -.099 (.022; .008) |
| fcr1g17 - base 27B | 0-2 (stored) | -.104 (.024; .001) | -.086 (.029; .008) | -.081 (.029; .011) |
| fcr1g17 - base 27B | 3-8 (new) | -.139 (.020; .011) | -.117 (.019; .009) | -.108 (.019; .010) |
| cs3 - base 27B | 0-8 | -.221 (.046; .017) | -.204 (.043; .022) | -.197 (.044; .022) |
| cs3 - base 27B | 0-2 (stored) | -.185 (.040; .032) | -.168 (.046; .047) | -.164 (.046; .047) |
| cs3 - base 27B | 3-8 (new) | -.239 (.050; .016) | -.221 (.042; .023) | -.213 (.044; .023) |
| fcr1g17 - cs3 | 0-8 | +.094 (.033; .017) | +.096 (.032; .019) | +.097 (.033; .019) |

Split of the S_40 difference over seeds 0-8, by `pair3_fam.py`: (a) calls before both episodes of a pair are feasible, (b) calls
from then on plus the final .3 term.

| pair | (a) | (b) |
|---|---|---|
| fcr1g17 - base 27B | -.023 (.011; .007) | -.104 (.017; .006) |
| cs3 - base 27B | -.085 (.048; .018) | -.136 (.018; .012) |
| fcr1g17 - cs3 | +.053 (.033; .017) | +.041 (.008; .009) |

Most of fcr1g17's gap to base 27B (.104 of .127) arises after both have a feasible design.

## 2. Levels

| line | S_40 | raw q_40 | finished q_40 | feasible at 40 |
|---|---|---|---|---|
| base 27B | .804 | .887 | .893 | 90/90 |
| fcr1g17 | .677 | .780 | .793 | 90/90 |
| cs3 | .583 | .684 | .696 | 86/90 |

Per board, mean over nine seeds, S_40 / finished q_40. "Feasible start" boards hold a feasible full-spreader design at call 0.

| board | start | base 27B | fcr1g17 | cs3 |
|---|---|---|---|---|
| 0018 | repair | .796 / .874 | .665 / .814 | .633 / .737 |
| 0024 | repair | .793 / .886 | .653 / .772 | .655 / .782 |
| 0044 | repair | .826 / .933 | .707 / .876 | .479 / .692 |
| 0084 | repair | .901 / .976 | .845 / .933 | .756 / .922 |
| 0108 | repair | .834 / .964 | .586 / .790 | .255 / .443 |
| 0025 | feasible | .765 / .844 | .670 / .746 | .634 / .728 |
| 0031 | feasible | .786 / .853 | .654 / .753 | .588 / .642 |
| 0051 | feasible | .842 / .947 | .620 / .689 | .579 / .624 |
| 0057 | feasible | .772 / .846 | .709 / .817 | .638 / .715 |
| 0091 | feasible | .727 / .805 | .665 / .744 | .615 / .678 |

## 3. task42.py counts, seeds 0-8

Per episode, mean over the ten boards. Counts from "improved" to "malformed" are over charged calls after the first feasible design.

| line | spreaders at 40 | spreader cost at 40 $ | total cost at 40 $ | improved | feasible, no gain | infeasible | refused | malformed | revisits | spacing refusals after feasible |
|---|---|---|---|---|---|---|---|---|---|---|
| base 27B | .27 | .104 | .273 | 15.0 | 5.8 | 11.8 | 3.1 | 2.0 | 11.1 | 1.9 |
| fcr1g17 | 1.76 | 1.244 | 1.482 | 12.8 | 2.7 | 15.6 | 4.9 | .1 | 2.2 | 3.4 |
| cs3 | 4.08 | 3.952 | 4.081 | 9.5 | 2.7 | 13.5 | 6.9 | .4 | .7 | 4.3 |

Spacing refusals are the totals of `agg42_s0to8.md` (170, 307, 387) divided by 90 episodes. Base 27B removes nearly all spreaders;
fcr1g17 keeps 1.76 per board, and those spreaders are 84 % of its final cost.

Two of base 27B's 90 episodes end before 40 charged calls, at 120 decisions: board 0108 seed 0 (33 calls, 87 revisits) and board
0024 seed 7 (39 calls, 81 revisits).

## 4. Cost and natural close of base 27B

- New episodes: 99,245 s of generation for 60 episodes = 27.6 GPU minutes per episode (Job 4: 31.9).
- Share of decisions whose thinking closed before the 8,000-token budget, 90 episodes:

| decisions | natural close / decisions | pooled share | Job 4 training boards |
|---|---|---|---|
| new incumbent | 792 / 1392 | .569 | .628 |
| new leader | 805 / 1451 | .555 | .619 |
| all decisions | 2217 / 4588 | .483 | .563 |

## 5. Sources

- drc `/storage/wxu/done_c2/`: `rev1229/r9/t4_27b_tables/paired_T4_fin_27b_s{0,3}-8.json`, `rev1229/r9/task42/agg42_s0to8.md`
  (6ba67f76), `rev1229/r10/t96/` (S_40 tables; `pair3_fcr1g17_vs_base27b_T4_s0-8.md` 67e32517, `pair3_cs3_vs_base27b_T4_s0-8.md`
  ca203ae3), `seeds_ext/RUN_LOG_T4_27b.txt`.
- Drive `dopt_backup/xfer_rev1229/r9_t4_27b_9s/`: meas_27b_T4, meas_27b_s35, meas_27b_s68, task42, tables, t96 (md5 checked).
- Code: `code/r9/after_job4_811.sh`, `code/r8/seeds_ext_t4_27b.sh`, `code/r10/t96.sh`.
