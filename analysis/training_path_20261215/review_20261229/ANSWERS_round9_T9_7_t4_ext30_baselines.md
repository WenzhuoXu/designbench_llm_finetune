# Task 9.7: the 30 new held-out T4 boards, 9B pairs and the 39-board row (base 27B pending)

**fcr1g17 beats cs3 on the 30 new boards by .055 in finished q_40, and by .062 on all 40 held-out boards**, each more than four
times the larger standard error. Leaving out board 0417 changes nothing at three decimals. Base 27B on the 30 boards is
running on drc GPU 4; its pairs are added here when it ends (expected 01-03).

Seeds 0-2, 40 charged calls, log scale. diag2 was not run on these boards.

## 1. fcr1g17 - cs3

d (se boards; se seeds).

| boards | episodes per line | raw q_40 | finished q_40 |
|---|---|---|---|
| 30 new | 90 | +.052 (.014; .002) | +.055 (.013; .001) |
| 40 = 30 new + 10 present | 120 | +.059 (.012; .008) | +.062 (.012; .009) |
| 39 = 40 without 0417 | 117 | +.059 (.013; .008) | +.062 (.013; .009) |

- On the 30 boards, finished q_40 is up on 24 and down on 6. Largest: 0880 +.275, 0829 +.194, 0454 +.149; lowest: 0302 -.068,
  0616 -.033, 0169 -.032.
- The builder's reading of the same episodes with its own finisher (`ANSWERS_t4_40boards_fcr1g17_cs3_imp1g17.md`) gives finished
  q_40 +.055 (30) and +.061 (40), and raw S_40 +.065 (.015; .006) and +.069 (.012; .012).

## 2. Levels

| line | boards | raw q_40 | finished q_40 |
|---|---|---|---|
| fcr1g17 | 30 | .828 | .842 |
| cs3 | 30 | .776 | .787 |
| fcr1g17 | 40 | .816 | .830 |
| cs3 | 40 | .757 | .768 |

One cs3 episode of 90 has no feasible design (board 0880, seed 2) and counts as q 0.

## 3. task42.py counts, 30 new boards

Per episode, mean over boards. Counts from "improved" to "malformed" are over charged calls after the first feasible design.

| line | spreaders at 40 | spreader cost at 40 $ | total cost at 40 $ | improved | feasible, no gain | infeasible | refused | malformed | revisits | spacing refusals after feasible (total) |
|---|---|---|---|---|---|---|---|---|---|---|
| fcr1g17 | .72 | .398 | .614 | 15.5 | 2.9 | 14.1 | 3.6 | .3 | 6.7 | 217 |
| cs3 | 2.06 | .766 | .954 | 12.3 | 3.3 | 13.6 | 5.3 | .1 | 1.9 | 291 |

On the ten present boards (seeds 0-8, Task 9.6) fcr1g17 keeps 1.76 spreaders and cs3 4.08. cs3's rows leave out the episode with
no feasible design.

## 4. Base 27B (pending)

Started 01-01 13:42 on drc GPU 4, 90 episodes (30 boards, seeds 0-2). fcr1g17 - 27B and cs3 - 27B on 30, 40 and 39 boards: not
measured yet.

## 5. Sources

- Episodes: Drive `dopt_backup/orchard/project/dopt_b1_9b/t4x30c_eval` (fcr1g17 and cs3, 90 each, md5 checked against
  `MD5_x30c.txt`); board file md5 63a77072, the same as `T4_heldout_ext_30.jsonl`.
- drc `/storage/wxu/done_c2/rev1229/ext30/`: `tables/paired_T4_ext30_9b.json` (46fa7511), `paired_T4_40_9b.json` (8c2bb813),
  `paired_T4_39_9b.json` (e668ba12), `lines_T4_*_9b.md`, `task42/agg42_ext30_9b.md` (b1a5e110).
- Drive `dopt_backup/drc/rev1229/ext30/`: tables, task42, fin (md5 checked).
- Code: drc `code/r9/pull_x30c.sh`, `ext30_read3.sh` (= `ext30_read2.sh` with the new Drive folder), `ext30_39.sh`.
