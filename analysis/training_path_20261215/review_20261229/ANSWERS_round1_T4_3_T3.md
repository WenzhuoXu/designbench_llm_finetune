# Round 1, Task 4.3 — T3 (10 held-out trusses): raw S_40 and finished q_40 per line

Written 12-29 10:35. CPU on drc only; no episode and no finisher was run for this answer.

**Scale.** Raw S_40 = .7 mean(q_1..q_40) + .3 q_40 of the 40-call episode, rescored against the record file drc
`/storage/wxu/done_c2/data/T3.jsonl` (sha256 10261468...; T3 linear). Finished q_40 = q of the final design after the
stored T3 finisher (`score_c2.py` / `fin_drc_ext.sh` / `fin_t3_ext.sh`; missing feasible = 0), scored on the same file.
SE = (se over problems, n = 10; se over seeds). Strict cells: every line files 30 (seeds 0-2) or 210 (seeds 0-20), footers
complete, failed 0.

## A. Raw S_40, raw q_40 and finished q_40

| line | seeds | episodes | raw S_40 (se problems / se seeds) | feasible at 40 | raw q_40 | finished q_40 (se problems / se seeds) | sources |
|---|---|---|---|---|---|---|---|
| base9b | 0-2 | 30 | .425 (.036 / .032) | 28/30 | .485 (.026 / .036) | .864 (.047 / .060) | S_40: `rev1229/tables/line_T3_six_s0-2.json`; q: drc `done_c2/tables/T3_9b.json` |
| base27b | 0-2 | 30 | .647 (.034 / .018) | 29/30 | .734 (.030 / .028) | .950 (.032 / .032) | `line_T3_six_s0-2.json`; `tables/T3_27b.json` |
| teacher | 0-2 | 30 | .696 (.018 / .011) | 30/30 | .764 (.020 / .016) | .973 (.008 / .005) | `line_T3_six_s0-2.json`; `tables/T3_teacher.json` |
| cs3 | 0-2 | 30 | .633 (.036 / .018) | 29/30 | .697 (.041 / .022) | .931 (.033 / .036) | `line_T3_six_s0-2.json`; `tables/T3_cs3.json` |
| fcr1g17 | 0-2 | 30 | .656 (.025 / .005) | 30/30 | .718 (.027 / .003) | .957 (.013 / .005) | `line_T3_six_s0-2.json`; `tables/T3_fcr1g17.json` |
| cs4 | 0-2 | 30 | .625 (.022 / .008) | 30/30 | .691 | **not measured** (no T3 finisher was run on cs4's episodes; none stored on Orchard `cs4_eval` or drc) | `line_T3_six_s0-2.json` |
| cs3 | 0-20 | 210 | .637 (.024 / .004) | 209/210 | .704 (.026 / .005) | .957 (.010 / .006) | `seeds_ext/tables/line_T3_s0-20.json`; `seeds_ext/tables/T3_cs3_s0to20.json` |
| fcr1g17 | 0-20 | 210 | .652 (.020 / .004) | 210/210 | .708 (.022 / .004) | .960 (.011 / .002) | `seeds_ext/tables/line_T3_s0-20.json`; `seeds_ext/tables/T3_fcr1g17_s0to20.json` |
| classical (finisher alone from design0) | one start per problem, no seeds | 10 | not applicable (no 40-call episode) | design0 feasible 5/10 | .250 (.083), design0 | .479 (.160) | drc `done_c2/tables/T3_d0.json`; held-out file at that time sha256 3616ee6f |

Paths without a host are drc `/storage/wxu/done_c2/`; repo copies of the rev1229 and seeds_ext tables under
`analysis/done_c2_20261218/review1229/drc/tables/` and `analysis/done_c2_20261218/seeds_ext/tables/`. The seeds 0-2
finished q_40 rows are the BASELINES_C2.md table (12-27 recomputed with dopt.score.q_of). The seeds 0-20 SEs of q_40 were
computed here from the per-episode `q40_raw` / `q40_fin` fields of the joined finisher records (210 episodes per line).
Classical row: the finisher run from each problem's design0 (12-18; FINISHER_T3 stop codes ratio 4, restore_stall 1;
solves mean 1,970); a start that is not feasible scores 0; SE over problems only.

Episode dirs (drc `/storage/wxu/done_c2/`): base9b `meas_9b/runs/episodes_T3/base_qwen35_9b`; base27b
`meas_27b/runs/episodes_T3/base_qwen38`; cs3 `seeds_ext/meas_cs3_T3/runs/sft/episodes_T3/cs3_qwen35_9b` (seeds 0-20);
fcr1g17 `seeds_ext/meas_fcr1g17_T3/runs/episodes_T3/fcr1_qwen35_9b_g17` (seeds 0-20); cs4
`rev1229/cs4_sft/episodes_T3/cs4_qwen35_9b_ft1` (Drive copy of Orchard `dopt_b1_9b/cs4_eval/meas/runs/sft`); teacher
`rev1229/teacher_dsv41f/T3_*` (Drive copy of trace `done_c3/teacher/episodes/teacher_dsv41f`).

## B. Paired differences (raw S_40, seed k with seed k)

From `rev1229/tables/rev_T3_six.json` (seeds 0-2) and `rev_T3_two.json` (seeds 0-20):

| pair | seeds | d (se problems; se seeds) | (a) | (b) | W/L |
|---|---|---|---|---|---|
| fcr1g17 − cs3 | 0-2 | +.024 (.032; .014) | +.025 (.022; .021) | −.002 (.017; .013) | 6/4 |
| fcr1g17 − cs3 | 0-20 | +.015 (.008; .005) | +.010 (.005; .003) | +.005 (.006; .004) | 8/2 |
| fcr1g17 − base9b | 0-2 | +.231 (.047; .027) | +.098 (.045; .044) | +.132 (.014; .017) | 10/0 |
| base27b − fcr1g17 | 0-2 | −.009 (.029; .014) | −.037 (.031; .014) | +.027 (.014; .002) | 5/5 |
| teacher − fcr1g17 | 0-2 | +.040 (.015; .008) | +.004 (.003; .002) | +.036 (.015; .009) | 9/1 |
| cs4 − cs3 | 0-2 | −.007 (.030; .025) | +.022 (.022; .022) | −.029 (.011; .017) | 2/8 |
| cs4 − fcr1g17 | 0-2 | −.031 (.017; .010) | −.004 (.003; .000) | −.027 (.018; .010) | 2/8 |

Finished q_40 pairs (missing feasible = 0): fcr1g17 − cs3 seeds 0-20 +.003 (.006 / .006), W/L 4/6 (raw q_40 +.004
(.009 / .006)), `seeds_ext/tables/paired_T3_fin_s0-20.json`; seeds 0-2 (drc `tables/paired_T3.json`): fcr1g17 − cs3 +.026
(.034 / .041), base27b − fcr1g17 −.006 (.036 / .037), teacher − fcr1g17 +.016 (.010 / .007).

Think budget reached per decision, seeds 0-2: base9b .012, base27b .604, cs3 .068, fcr1g17 .074, cs4 .033, teacher .000;
seeds 0-20: cs3 .069, fcr1g17 .077.

## Not measured

- cs4 finished q_40: not measured.
- base9b, base27b, teacher, cs4 on T3 seeds 3-20: not measured (no stored episodes).
- Classical line on seeds (a seeded classical search from design0 over 40 calls): not measured; the stored classical record
  is the single finisher run per problem above.
