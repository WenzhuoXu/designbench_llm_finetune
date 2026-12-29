# Round 8, Task 8.5: T4 finished q_40 on seeds 0-8 (cs3, fcr1g17), and base 9B pairs on T3 / T4

Built 12-29 14:05-14:09 on drc (job j3863, `nice -n 19`). drc's spare CPU was held by another user's nice-19 processes
(49 % ni at 14:02, load 24 on 24 cores), so at nice 19 these finishes shared only that and took no cycles from Job 4
(nice 0). The T4 finisher has its environment only on drc (`/storage/wxu/dopt/t4rev/env`), and running it there keeps
seeds 3-8 in the same environment as the stored seeds 0-2 finishes.

## Method

- Episodes: the stored held-out T4 episodes of cs3 and fcr1g17, seeds 3-8, from
  `/storage/wxu/done_c2/seeds_ext/meas_{cs3,fcr1g17}_T4`. Seeds 0-2 in those folders are md5-identical copies of the
  stored criterion-2 episodes (checked on `T4_board_0044__s1`, both lines).
- Finisher: the stored criterion-2 driver `code/fin_drc_ext.sh`, unchanged. It runs `t4rev/finn/leaders.py`, then
  `fin_c2_t3t4.py T4` (`fin_t4` mode hw through `r2_fin`), then `score_c2.py` on the record file `data/T4.jsonl`
  (md5 6b967bd3). It ran on one 30-episode block per line and seed range (tags `<line>_s35`, `<line>_s68`), as was done
  for the T3 seeds.
- Join: the stored seeds 0-2 table `tables/T4_<line>.json` joined with the two new blocks, giving
  `seeds_ext/tables/T4_<line>_s{0,3}to8.json`. No (problem, seed) cell is repeated, and every count was asserted.
- Pairs: `code/paired_c2.py` (cell-matched; SE over problems / SE over seeds). Line values: `code/r8/r8_lines.py` on the
  same tables.
- Driver: `code/r8/r8_cpu.sh` (repo copy `analysis/done_c2_20261218/review1229/r8/r8_cpu.sh`); log `rev1229/r8/R8_LOG.txt`.

## T4 finished q_40, seeds 0-8 (10 boards; mean (se problems / se seeds))

| line | seeds | episodes | q_40 raw | finished q_40 |
|---|---|---|---|---|
| fcr1g17 | 0-8 | 90 | .780 (.024 / .005) | .793 (.022 / .005) |
| cs3 | 0-8 | 90 | .684 (.038 / .018) | .696 (.039 / .019) |
| fcr1g17 | 3-8 | 60 | .779 (.023 / .007) | .793 (.022 / .007) |
| cs3 | 3-8 | 60 | .675 (.039 / .022) | .689 (.040 / .022) |
| fcr1g17 | 0-2 (stored) | 30 | .782 (.026 / .001) | .794 (.025 / .003) |
| cs3 | 0-2 (stored) | 30 | .700 (.039 / .040) | .711 (.039 / .040) |

| pair | seeds | n | d q_40 raw | d finished q_40 |
|---|---|---|---|---|
| fcr1g17 - cs3 | 0-8 | 90 | +.096 (.032 / .019) | +.097 (.033 / .019) |
| fcr1g17 - cs3 | 3-8 | 60 | +.104 (.035 / .023) | +.104 (.036 / .024) |

Finisher outcome per block (episodes / with a feasible design at call 40 / finisher codes / finishes that improved):

| block | episodes | feasible at 40 | codes | improved |
|---|---|---|---|---|
| cs3 s3-5 | 30 | 29 | converged 26, end not feasible in format 2, ratio 1 | 27 |
| fcr1g17 s3-5 | 30 | 30 | converged 27, converged + worse than start 2, end not feasible in format 1 | 27 |
| cs3 s6-8 | 30 | 28 | converged 23, end not feasible in format 5 | 23 |
| fcr1g17 s6-8 | 30 | 30 | converged 26, end not feasible in format 2, converged + worse than start 2 | 26 |

Where a finish ends worse than the start or infeasible in the format, the raw value is kept (score_c2 rule: a finish never
replaces a design by a worse one).

## Base 9B pairs on T3 and T4 (stored seeds 0-2 tables; mean (se problems / se seeds))

Line values:

| family | line | q_40 raw | finished q_40 |
|---|---|---|---|
| T3 | fcr1g17 | .718 (.027 / .003) | .957 (.013 / .005) |
| T3 | cs3 | .697 (.041 / .022) | .931 (.033 / .036) |
| T3 | base 9B | .485 (.026 / .036) | .864 (.047 / .060) |
| T4 | fcr1g17 | .782 (.026 / .001) | .794 (.025 / .003) |
| T4 | cs3 | .700 (.039 / .040) | .711 (.039 / .040) |
| T4 | base 9B | .385 (.079 / .036) | .395 (.081 / .036) |

Pairs (30 cells each):

| family | pair | d q_40 raw | d finished q_40 |
|---|---|---|---|
| T3 | fcr1g17 - base 9B | +.233 (.043 / .033) | +.093 (.051 / .064) |
| T3 | cs3 - base 9B | +.212 (.037 / .022) | +.067 (.033 / .025) |
| T4 | fcr1g17 - base 9B | +.397 (.085 / .036) | +.399 (.087 / .035) |
| T4 | cs3 - base 9B | +.315 (.070 / .037) | +.316 (.072 / .040) |

## Files (drc `/storage/wxu/done_c2`)

- Per-block tables: `tables/T4_{cs3,fcr1g17}_s{35,68}.json` (+ `.score.out`). Finishes:
  `fin/T4/<board>/<tag>__<episode>.json`. Leaders: `fin/leaders/T4_<tag>.json`. Logs: `fin/logs/T4_<tag>.log`.
- Joined tables: `seeds_ext/tables/T4_{cs3,fcr1g17}_s{0,3}to8.json`. Pairs:
  `seeds_ext/tables/paired_T4_fin_s{0,3}-8.{json,out}`.
- Base 9B pairs: `rev1229/r8/paired_{T3,T4}_9b_s0-2.{json,out}`.
