# Criterion 2 baselines: base 9B, base 27B, teacher (12-21)

Held-out files T1pub (4 problems), T2pub/T3/T4 (10 problems each), seeds 0-2, 40-call episodes under the line's contract
(harness dopt 55159df, think 8000, answer 1024). SE over problems / SE over seeds.

## Raw S_B (episode footers)

drc /storage/wxu/done_c2/tables/base_SB.{md,json}, built by `sb_table.py` from meas_{9b,27b}/runs/episodes_*.
Same S_B and SE-over-problems as the harness score files meas_*/runs/score_<FAM>.json.
Scoring file T1pub: data/T1pub.jsonl sha256 1c4d2be3 (the base lines ran against it; rescored on it 12-27 with
seeds_t1pub/line_sb.py: base9b .234 (.133/.071), base27b .471 (.097/.067), 12/12 cells, 0 failed, equal to the footers;
drc done_c2/audit1227/base_T1pub_rescored.json).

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

q from the final design's objective against the problem file, not the footer score. Scoring files: T1pub trace
data/families/t1pub_v1/heldout.jsonl = sha256 1c4d2be3 (the record file); T2pub trace t2pub_v1/heldout.jsonl sha256
46b3048a; T3/T4 drc done_c2/data/{T3,T4}.jsonl. 12-27: every stored table recomputed with dopt.score.q_of
(`audit_q.py`): no row has a non-finite objective, ordinary == better or a log-scale objective <= 0, and no q differs;
score_c2.py now calls dopt.score.q_of.

| line | family | feasible eps | q_40 raw | finished | finisher calls (mean) | table |
|---|---|---|---|---|---|---|
| base9b | T1pub | 5/12 | .317 (.164/.072) | .368 (.210/.080) | 6,579 | trace done_c2/tables/T1pub_9b.json |
| base9b | T2pub | 30/30 | .653 (.022/.019) | .870 (.020/.023) | 518 | trace done_c2/tables/T2pub_9b.json |
| base9b | T3 | 28/30 | .485 (.026/.036) | .864 (.047/.060) | 3,261 | drc done_c2/tables/T3_9b.json |
| base9b | T4 | 21/30 | .385 (.079/.036) | .395 (.081/.036) | 78 | drc done_c2/tables/T4_9b.json |
| base27b | T1pub | 11/12 | .670 (.109/.082) | .695 (.104/.084) | 2,188 | trace done_c2/tables/T1pub_27b.json |
| base27b | T2pub | 30/30 | .747 (.026/.015) | .923 (.013/.013) | 437 | trace done_c2/tables/T2pub_27b.json |
| base27b | T3 | 29/30 | .734 (.030/.028) | .950 (.032/.032) | 1,653 | drc done_c2/tables/T3_27b.json |
| base27b | T4 | 30/30 | .868 (.024/.008) | .876 (.023/.008) | 29 | drc done_c2/tables/T4_27b.json |
| fcr1g17 | T1pub | 9/12 | .505 (.196/.010) | .530 (.204/.023) | 3,938 | trace done_c2/tables/T1pub_fcr1g17.json |
| fcr1g17 | T2pub | 30/30 | .847 (.026/.010) | .941 (.013/.004) | 429 | trace done_c2/tables/T2pub_fcr1g17.json |
| fcr1g17 | T3 | 30/30 | .718 (.027/.003) | .957 (.013/.005) | 1,735 | drc done_c2/tables/T3_fcr1g17.json |
| fcr1g17 | T4 | 30/30 | .782 (.026/.001) | .794 (.025/.003) | 43 | drc done_c2/tables/T4_fcr1g17.json |
| cs3 | T1pub | 9/12 | .516 (.117/.096) | .558 (.147/.098) | 1,465 | trace done_c2/tables/T1pub_cs3.json |
| cs3 | T2pub | 30/30 | .795 (.019/.009) | .938 (.012/.015) | 351 | trace done_c2/tables/T2pub_cs3.json |
| cs3 | T3 | 29/30 | .697 (.041/.022) | .931 (.033/.036) | 3,614 | drc done_c2/tables/T3_cs3.json |
| cs3 | T4 | 29/30 | .700 (.039/.040) | .711 (.039/.040) | 47 | drc done_c2/tables/T4_cs3.json |
| teacher | T1pub | 9/12 | .556 (.153/.035) | .566 (.149/.030) | 2,177 | trace done_c2/tables/T1pub_teacher.json |
| teacher | T2pub | 30/30 | .878 (.016/.005) | .947 (.012/.005) | 343 | trace done_c2/tables/T2pub_teacher.json |
| teacher | T3 | 30/30 | .764 (.020/.016) | .973 (.008/.005) | 2,082 | drc done_c2/tables/T3_teacher.json |
| teacher | T4 | 30/30 | .868 (.019/.001) | .875 (.018/.001) | 30 | drc done_c2/tables/T4_teacher.json |

T3 level (a): base27b .733 -> .949, teacher .763 -> .970.
Objective medians raw -> finished: base27b T3 1036.3 -> 785.9, T4 .270 -> .237; teacher T3 1050.2 -> 803.5.
Stop codes: base27b T3 trust-region stop 29 (ratio 26, restore_stall 3); T4 converged 27, converged+worse_than_start 3.
Teacher spend 8.36 USD in total.

fcr1g17 = fcr1 step 17 (start checkpoint of cbd1), stored held-out episodes Orchard
dopt_b1_9b/fcr1_eval/meas/runs/sft/episodes_*/fcr1_qwen35_9b_g17; cs3 = Orchard dopt_b1_9b/rs1_prep/start_ref/cs3/{T1pub,T3,T4}
and lab27/step5/cs3_ref/T2pub. Copies on drc /storage/wxu/done_c2/meas_{fcr1g17,cs3}; finishes by `fin_drc_ext.sh` (T3/T4)
and `run_c2_fd.sh` (T1pub/T2pub). T3 level (a): fcr1g17 .717 -> .954, cs3 .696 -> .928.
Stop codes: fcr1g17 T3 trust-region 27, converged 3; T4 converged 26, ratio 2, end_not_feasible_in_format 2.

## Paired differences on q_40 (A - B per problem and seed, missing feasible = 0; SE problems / seeds)

Scoring files as in the q_40 table. Every stored pair has the same cells on both sides (only_a = only_b = 0; T1pub 12,
T2pub/T3/T4 30 pairs used); paired_c2.py now stops on an unmatched cell instead of filling it with 0.

`paired_c2.py`, drc done_c2/tables/paired_{T3,T4}.json.

| pair | family | raw | finished |
|---|---|---|---|
| fcr1g17 - cs3 | T3 | +.021 (.030/.020) | +.026 (.034/.041) |
| 27B - fcr1g17 | T3 | +.016 (.019/.025) | -.006 (.036/.037) |
| teacher - fcr1g17 | T3 | +.046 (.013/.013) | +.016 (.010/.007) |
| fcr1g17 - cs3 | T4 | +.082 (.029/.039) | +.083 (.031/.037) |
| 27B - fcr1g17 | T4 | +.086 (.029/.008) | +.081 (.029/.011) |
| teacher - fcr1g17 | T4 | +.086 (.022/.003) | +.080 (.021/.004) |
| fcr1g17 - cs3 | T2pub | +.052 (.034/.009) | +.003 (.019/.013) |
| 27B - fcr1g17 | T2pub | -.101 (.030/.022) | -.018 (.018/.009) |
| teacher - fcr1g17 | T2pub | +.030 (.018/.005) | +.006 (.010/.004) |
| fcr1g17 - cs3 | T1pub | -.012 (.114/.104) | -.028 (.107/.114) |
| 27B - fcr1g17 | T1pub | +.165 (.134/.074) | +.165 (.142/.072) |
| teacher - fcr1g17 | T1pub | +.051 (.106/.042) | +.037 (.111/.041) |

T2pub / T1pub pairs: trace done_c2/tables/paired_{T2pub,T1pub}.json. fcr1g17 T1pub stop codes: at limit 6, on noise 2,
converged 1, no feasible design 3 (Sau_CFCC, all seeds).

## T3 end mass over the reference mass

Reference = the problem file's `witnesses_private.better` objective ("best known (stored designs + finisher, no search),
2026-12-13"). Episodes with a feasible design.

| line | n | raw median (mean) | finished median (mean) |
|---|---|---|---|
| fcr1g17 | 30 | 1.534 (1.562) | 1.043 (1.097) |
| cs3 | 29 | 1.490 (1.563) | 1.057 (1.083) |
| base27b | 29 | 1.443 (1.497) | 1.020 (1.033) |
| teacher | 30 | 1.425 (1.477) | 1.032 (1.057) |

## T1pub held-out, added seeds (coordinator 12-27; cs3, fcr1g17 done 12-28 00:15, pkb1g18 06:14)

k = 21 (seeds 0-20; seeds 3-20 new): the k rule on the stored seeds 0-2 pair fcr1g17 - cs3 in S_40 (record scale)
gives s_w^2 = .0486, s_b^2 = .0019, k_rule = 27; the time bound on drc GPU 4 before 00:15 12-28 is 21.
Record: `seeds_t1pub/K_RECORD.md`. Lines on drc GPU 4, each served as its stored reading: cs3 (base + run3 LoRA),
fcr1g17 (bf16 merged), pkb1g18 (bf16 merged, 00:20 -> 06:14 12-28).

Scoring file: data/T1pub.jsonl sha256 1c4d2be3 (every episode rescored with its witnesses_private and objective,
cells.py). Each line: files 84, footers 84, failed 0, cells used 84 (seeds 0-20); no cell filled in. Tables:
`seeds_t1pub/tables/line_T1pub_s{0-20,3-20,0-2}.md` and `pair3_{fcr1g17_vs_cs3,pkb1g18_vs_cs3,fcr1g17_vs_pkb1g18}_T1pub_s{0-20,3-20,0-2}.md`
(drc /storage/wxu/done_c2/seeds_t1pub/tables).

| line | seeds | S_40 (se problems / se seeds) | feasible at B | Fan_SMC | Peng_ACBC | Peng_IAC | Sau_CFCC | wall / episode mean (max) |
|---|---|---|---|---|---|---|---|---|
| cs3 | 0-20 | .319 (.127/.014) | 56/84 | .320, 18/21 | .227, 14/21 | .663, 21/21 | .064, 3/21 | 2583 s (4230 s) |
| fcr1g17 | 0-20 | .407 (.147/.017) | 63/84 | .420, 21/21 | .355, 18/21 | .782, 21/21 | .069, 3/21 | 3372 s (5715 s) |
| pkb1g18 | 0-20 | .408 (.148/.016) | 63/84 | .385, 19/21 | .378, 19/21 | .795, 21/21 | .075, 4/21 | 3206 s (4920 s) |
| cs3 | 3-20 | .310 (.131/.014) | 47/72 | .332, 16/18 | .192, 11/18 | .663, 18/18 | .052, 2/18 | 2534 s (4166 s) |
| fcr1g17 | 3-20 | .412 (.144/.019) | 54/72 | .429, 18/18 | .355, 15/18 | .781, 18/18 | .081, 3/18 | 3450 s (5715 s) |
| pkb1g18 | 3-20 | .400 (.150/.016) | 53/72 | .377, 16/18 | .378, 16/18 | .790, 18/18 | .055, 3/18 | 3275 s (4920 s) |
| cs3 | 0-2 | .371 (.117/.048) | 9/12 | .250, 2/3 | .438, 3/3 | .666, 3/3 | .132, 1/3 | 2876 s (4230 s) |
| fcr1g17 | 0-2 | .377 (.162/.034) | 9/12 | .366, 3/3 | .350, 3/3 | .792, 3/3 | .000, 0/3 | 2908 s (3662 s) |
| pkb1g18 | 0-2 | .457 (.133/.064) | 10/12 | .431, 3/3 | .382, 3/3 | .826, 3/3 | .189, 1/3 | 2791 s (3710 s) |

Paired differences (seed k with seed k; (a) calls before both feasible, (b) the rest plus the .3 final term;
mean over seeds, se over problems; se over seeds):

| pair | seeds | pairs used | d | (a) | (b) | W/L over problems |
|---|---|---|---|---|---|---|
| fcr1g17 - cs3 | 0-20 | 84 | +.088 (.028; .025) | +.074 (.026; .026) | +.014 (.014; .006) | 4/0 |
| fcr1g17 - cs3 | 3-20 | 72 | +.102 (.028; .026) | +.090 (.028; .026) | +.012 (.012; .007) | 4/0 |
| fcr1g17 - cs3 | 0-2 | 12 | +.006 (.067; .074) | -.022 (.055; .077) | +.027 (.028; .007) | 2/2 |
| pkb1g18 - cs3 | 0-20 | 84 | +.090 (.032; .024) | +.073 (.028; .024) | +.017 (.016; .005) | 4/0 |
| pkb1g18 - cs3 | 3-20 | 72 | +.090 (.041; .024) | +.076 (.038; .024) | +.014 (.012; .006) | 4/0 |
| pkb1g18 - cs3 | 0-2 | 12 | +.086 (.054; .098) | +.052 (.048; .097) | +.034 (.039; .015) | 3/1 |
| fcr1g17 - pkb1g18 | 0-20 | 84 | -.002 (.013; .024) | -.000 (.013; .024) | -.001 (.001; .004) | 1/3 |
| fcr1g17 - pkb1g18 | 3-20 | 72 | +.011 (.017; .024) | +.012 (.017; .025) | -.000 (.001; .004) | 2/2 |
| fcr1g17 - pkb1g18 | 0-2 | 12 | -.080 (.037; .082) | -.073 (.042; .077) | -.007 (.011; .010) | 0/4 |

Seeds 0-2 equal Orchard fcr1_eval/tables/pair3_fcr1_vs_cs3_T1pub.md: same summary row, per-pair rows md5 00d13d2e
on both. Wall time: 12 episodes at once on one vLLM server (CONC 12); fcr1g17 client 18:00 -> 00:15 (22,503 s),
pkb1g18 client 00:20 -> 06:14 (21,273 s).

## Held-out seed count per family (coordinator 12-28, owner 12-27)

Rule: stored paired episodes fcr1g17 - cs3, seeds 0-2, total S_40 rescored on the record file (cells.py, strict;
files 30, footers 30, failed 0, pairs used 30 per family); one-way layout over the 10 problems:
s_w^2 = MS_within (seed part), s_b^2 = (MS_between - MS_within) / 3 (between-problem part); k = smallest integer with
s_w^2 / (10 k) <= s_b^2 / 10. Files `seeds_ext/krule/k_rule_{T2pub,T3,T4}_s012.json` (drc done_c2/seeds_ext/krule).

| family | scoring file sha256 | mean d | MS_between | MS_within = s_w^2 | s_b^2 | k |
|---|---|---|---|---|---|---|
| T2pub | 46b3048a | +.058 | .02236 | .00588 | .00549 | 2 (<= 3: no seeds added) |
| T3 | 10261468 | +.024 | .03069 | .01329 | .00580 | 3 (<= 3: no seeds added) |
| T4 | 26ee7d18 | +.081 | .01624 | .02708 | -.00362 | none (s_b^2 <= 0) |

Mean d equal the Orchard pair3_fcr1_vs_cs3_{T2pub,T3,T4}.md rows. T4: MS_between < MS_within, so the between-problem
part is estimated at 0 and no finite k meets the rule; the expansion runs in blocks of 3 seeds and recomputes the rule on
all finished seeds after each block, stopping when k <= seeds done, at most at seeds 0-20 (the T1pub ruler).
Started 12-28 06:35 on drc GPU 4 (`seeds_ext/seeds_ext_t4.sh`, slurm-mcp j3821): cs3 base + run3 LoRA (sha1 072eadbc1d5d),
client t4r2/code/measure_t4r2.sh, CONC 30, problem file per problem as stored (heldout_prelim for nine, record line for
T4_board_0108); fcr1g17 merged bf16, client measure_seeds.sh (harness 55159df) on data/T4.jsonl, CONC 30. The first
decision context of every stored T4 seed-0 pair is md5-equal across the two lines (10/10 problems).

T4 expansion ended 12-28 12:39 at seeds 0-8 (rule met). The rule's k across blocks (k = ceil(s_w^2 / s_b^2); k_rule.py's
own `k_rule` field rounds up to a multiple of 3 and gives the same stop decisions):

| T4 seeds | pairs | mean d | MS_between | s_w^2 | s_b^2 | k | k_rule field | decision |
|---|---|---|---|---|---|---|---|---|
| 0-2 | 30 | +.081 | .01624 | .02708 | -.00362 | none | none | block 3-5 |
| 0-5 | 60 | +.085 | .04019 | .02237 | .00297 | 8 | 9 | block 6-8 |
| 0-8 | 90 | +.094 | .09636 | .02587 | .00783 | 4 | 6 | stop |

Files `seeds_ext/krule/k_rule_T4_s{012,0-5,0-8}.json`. Run times (one server, 30 episodes at once): seeds 3-5 cs3 5,327 s,
fcr1g17 5,394 s; seeds 6-8 cs3 5,810 s, fcr1g17 4,862 s (06:35 -> 12:39). No failed footer in any block.

### T4 held-out, added seeds (12-28)

Rescored on data/T4.jsonl (sha256 26ee7d18), strict cells: cs3 files 90, footers 90, failed 0; fcr1g17 files 90,
footers 90, failed 0; pairs used 90. Tables `seeds_ext/tables/{line_T4,pair3_fcr1g17_vs_cs3_T4}_s{0-8,0-2,3-8}.{md,json}`
(scripts `seeds_t1pub/line_sb.py`, `pair3_fam.py --family T4`, driver `seeds_ext/tables_ext.sh T4 8`; drc copies
done_c2/seeds_ext/tables). Episodes: drc done_c2/seeds_ext/meas_{cs3,fcr1g17}_T4.

| line | seeds | S_40 (se problems / se seeds) | feasible at B | q_B | wall per episode mean (max) |
|---|---|---|---|---|---|
| cs3 | 0-8 | .583 (.043 / .014) | 86/90 | .684 | 3429 s (7202 s) |
| fcr1g17 | 0-8 | .677 (.022 / .008) | 90/90 | .780 | 3054 s (5315 s) |
| cs3 | 0-2 | .597 (.035 / .023) | 29/30 | .700 | 4028 s (7202 s) |
| fcr1g17 | 0-2 | .678 (.023 / .015) | 30/30 | .782 | 2248 s (3054 s) |
| cs3 | 3-8 | .576 (.046 / .017) | 57/60 | .675 | 3130 s (5737 s) |
| fcr1g17 | 3-8 | .677 (.022 / .011) | 60/60 | .779 | 3457 s (5315 s) |

Per problem, seeds 0-8, S_40 and feasible (episodes / 9):

| line | 0018 | 0024 | 0025 | 0031 | 0044 | 0051 | 0057 | 0084 | 0091 | 0108 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | .633 9 | .655 9 | .634 9 | .588 9 | .479 8 | .579 9 | .638 9 | .756 9 | .615 9 | .255 6 |
| fcr1g17 | .665 9 | .653 9 | .670 9 | .654 9 | .707 9 | .620 9 | .709 9 | .845 9 | .665 9 | .586 9 |

Paired fcr1g17 - cs3 (seed k with seed k; mean over seeds, se over problems; se over seeds; W/L over problems):

| seeds | pairs | d | (a) before both feasible | (b) after | W/L |
|---|---|---|---|---|---|
| 0-8 | 90 | +.094 (.033; .017) | +.053 (.033; .017) | +.041 (.008; .009) | 9/1 |
| 0-2 | 30 | +.081 (.023; .031) | +.038 (.029; .024) | +.043 (.012; .020) | 10/0 |
| 3-8 | 60 | +.101 (.038; .022) | +.061 (.035; .023) | +.040 (.009; .011) | 9/1 |

Seeds 0-2 equal the Orchard pair3_fcr1_vs_cs3_T4.md row (+.081 (.023; .031)). Serving of the added seeds: cs3 one drc
server (stored nine problems: drc 12-13, same script; T4_board_0108: Orchard), fcr1g17 one drc server at CONC 30 (stored:
4 Orchard servers); first prompts md5-equal across both lines and all nine seeds on every problem (180 episodes).

### T3 held-out, added seeds 3-5 (12-28)

Block seeds 3-5 of `seeds_ext/seeds_ext_t3t2.sh` (slurm-mcp j3822, drc GPU 4): cs3 13:16 -> 15:41 (8,751 s), fcr1g17
15:44 -> 18:02 (8,301 s); failed footers 0; first prompts md5-equal across both lines and seeds 0-5 on every problem (120 episodes).
Rule on seeds 0-5: pairs 60, mean d +.027, MS_between .01398, s_w^2 .01108, s_b^2 .00048, k = 23 (k_rule field 24) > 6:
T3 continues (block seeds 6-8 from 18:02). File `seeds_ext/krule/k_rule_T3_s0-5.json`.

Rescored on data/T3.jsonl (sha256 10261468), strict cells: cs3 files 60, footers 60, failed 0; fcr1g17 files 60,
footers 60, failed 0; pairs used 60. Tables `seeds_ext/tables/{line_T3,pair3_fcr1g17_vs_cs3_T3}_s{0-5,0-2,3-5}.{md,json}`
(`seeds_ext/tables_ext.sh T3 5`). Episodes: drc done_c2/seeds_ext/meas_{cs3,fcr1g17}_T3. Wall times of seeds 3-5 are
30 episodes at once on one server (stored seeds 0-2: cs3 CONC 10, fcr1g17 4 Orchard servers).

| line | seeds | S_40 (se problems / se seeds) | feasible at B | q_B | wall per episode mean (max) |
|---|---|---|---|---|---|
| cs3 | 0-5 | .633 (.030 / .010) | 59/60 | .699 | 6303 s (8645 s) |
| fcr1g17 | 0-5 | .660 (.025 / .004) | 60/60 | .721 | 4706 s (8225 s) |
| cs3 | 0-2 | .633 (.036 / .018) | 29/30 | .697 | 5438 s (7817 s) |
| fcr1g17 | 0-2 | .656 (.025 / .005) | 30/30 | .718 | 2455 s (3030 s) |
| cs3 | 3-5 | .632 (.027 / .012) | 30/30 | .702 | 7167 s (8645 s) |
| fcr1g17 | 3-5 | .663 (.027 / .007) | 30/30 | .724 | 6957 s (8225 s) |

Per problem, seeds 0-5, S_40 and feasible (episodes / 6):

| line | br 0011 | br 0086 | br 0155 | br 0227 | ca 0118 | ca 0244 | ca 0259 | ca 0316 | to 0243 | to 0333 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | .645 6 | .576 6 | .524 6 | .635 6 | .752 6 | .723 6 | .695 6 | .680 6 | .439 5 | .657 6 |
| fcr1g17 | .668 6 | .590 6 | .527 6 | .633 6 | .714 6 | .785 6 | .731 6 | .697 6 | .583 6 | .669 6 |

Paired fcr1g17 - cs3 on S_40 (seed k with seed k; mean over seeds, se over problems; se over seeds; W/L over problems):

| seeds | pairs | d | (a) before both feasible | (b) after | W/L |
|---|---|---|---|---|---|
| 0-5 | 60 | +.027 (.015; .010) | +.018 (.012; .010) | +.009 (.009; .009) | 8/2 |
| 0-2 | 30 | +.024 (.032; .014) | +.025 (.022; .021) | -.002 (.017; .013) | 6/4 |
| 3-5 | 30 | +.030 (.008; .018) | +.011 (.005; .007) | +.020 (.007; .012) | 9/1 |

Seeds 0-2 equal the stored rule row (+.024). Largest per-problem term: tower_0243 +.143 (cs3 seed 2 never feasible by B).

T3 finished pair (criterion reading, after hand-off): the stored finisher `fin_drc_ext.sh` (leaders.py, fin_c2_t3t4.py in
/storage/wxu/dopt/fin_t3, score_c2.py) ran unchanged on the CPU on the seed 3-5 episodes (`seeds_ext/fin_t3_ext.sh 3 5`,
slurm-mcp j3824, ~10 min); joined with the stored seed 0-2 tables and paired by paired_c2.py on data/T3.jsonl. q_40 per
problem and seed, missing feasible = 0, se problems / seeds; W/L over problems. Finisher stops: all 60 new episodes
"trust region below the design format after rejected trials". Files `seeds_ext/tables/paired_T3_fin_s{0-5,3-5}.json`,
`T3_{cs3,fcr1g17}_s0to5.json`, `T3_{cs3,fcr1g17}_s35.json`.

| q_40 | seeds | cs3 | fcr1g17 | fcr1g17 - cs3 | W/L |
|---|---|---|---|---|---|
| raw | 0-5 | .699 | .721 | +.022 (.016/.011) | 7/3 |
| finished | 0-5 | .945 | .958 | +.013 (.022/.020) | 5/5 |
| raw | 0-2 (stored) | .697 | .718 | +.021 (.030/.020) | 4/6 |
| finished | 0-2 (stored) | .931 | .957 | +.026 (.034/.041) | 5/5 |
| raw | 3-5 | .702 | .724 | +.022 (.008/.014) | 8/2 |
| finished | 3-5 | .959 | .959 | -.001 (.010/.013) | 4/6 |

Finished, seeds 0-5, per problem (fcr1g17 - cs3): tower_0243 +.205 (cs3 seed 2 has no feasible design to finish); the
other nine between -.040 (bridge_0155) and +.005.

### T3 held-out, added seeds 6-8 (12-28)

Block seeds 6-8 (j3822): cs3 18:03 -> 20:32 (8,942 s), fcr1g17 20:35 -> 23:04 (8,967 s); failed footers 0; first prompts
md5-equal across both lines and seeds 0-8 on every problem (180 episodes). Rule on seeds 0-8: pairs 90, mean d +.0285,
MS_between .01152, s_w^2 .01017, s_b^2 .00015, k = 68 (k_rule field 69) > 9: T3 continues. Per the block order of
12-28 18:30 the T3/T2pub driver was stopped by TERM at 23:04:42, 3 s after it began T3 block 9-11 (no seed 9-11 episode
written; its cs3 server stopped by the driver's trap), and `seeds_ext_alt.sh` started T2pub block seeds 3-5 at 23:05
(slurm-mcp j3823). File `seeds_ext/krule/k_rule_T3_s0-8.json`.

Rescored on data/T3.jsonl (sha256 10261468), strict cells: cs3 files 90, footers 90, failed 0; fcr1g17 files 90,
footers 90, failed 0; pairs used 90. Tables `seeds_ext/tables/{line_T3,pair3_fcr1g17_vs_cs3_T3}_s{0-8,0-2,3-8}.{md,json}`
(`seeds_ext/tables_ext.sh T3 8`).

| line | seeds | S_40 (se problems / se seeds) | feasible at B | q_B | wall per episode mean (max) |
|---|---|---|---|---|---|
| cs3 | 0-8 | .629 (.027 / .007) | 89/90 | .693 | 6645 s (8884 s) |
| fcr1g17 | 0-8 | .657 (.022 / .003) | 90/90 | .715 | 5731 s (8915 s) |
| cs3 | 0-2 | .633 (.036 / .018) | 29/30 | .697 | 5438 s (7817 s) |
| fcr1g17 | 0-2 | .656 (.025 / .005) | 30/30 | .718 | 2455 s (3030 s) |
| cs3 | 3-8 | .627 (.025 / .006) | 60/60 | .691 | 7249 s (8884 s) |
| fcr1g17 | 3-8 | .658 (.022 / .004) | 60/60 | .714 | 7368 s (8915 s) |

Per problem, seeds 0-8, S_40 and feasible (episodes / 9):

| line | br 0011 | br 0086 | br 0155 | br 0227 | ca 0118 | ca 0244 | ca 0259 | ca 0316 | to 0243 | to 0333 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | .639 9 | .571 9 | .520 9 | .620 9 | .696 9 | .736 9 | .696 9 | .682 9 | .470 8 | .658 9 |
| fcr1g17 | .648 9 | .586 9 | .536 9 | .649 9 | .710 9 | .761 9 | .727 9 | .695 9 | .597 9 | .663 9 |

Paired fcr1g17 - cs3 on S_40 (mean over seeds, se over problems; se over seeds; W/L over problems):

| seeds | pairs | d | (a) before both feasible | (b) after | W/L |
|---|---|---|---|---|---|
| 0-8 | 90 | +.029 (.011; .007) | +.016 (.010; .007) | +.013 (.004; .007) | 10/0 |
| 0-2 | 30 | +.024 (.032; .014) | +.025 (.022; .021) | -.002 (.017; .013) | 6/4 |
| 3-8 | 60 | +.031 (.010; .008) | +.011 (.005; .004) | +.020 (.007; .006) | 8/2 |

Per problem d (seeds 0-8): every problem positive, +.005 (tower_0333) to +.031 (cantilever_0259), tower_0243 +.127.

T3 finished pair (stored finisher unchanged, CPU, `seeds_ext/fin_t3_ext.sh 6 8`, slurm-mcp j3826; joins the stored seed 0-2
tables with tables/T3_<line>_s35.json and _s68.json). q_40, missing feasible = 0, se problems / seeds; W/L over problems.
Files `seeds_ext/tables/paired_T3_fin_s{0-8,3-8,6-8}.json`, `T3_{cs3,fcr1g17}_s{0to8,3to8}.json`, `T3_*_s68.json`.

| q_40 | seeds | cs3 | fcr1g17 | fcr1g17 - cs3 | W/L |
|---|---|---|---|---|---|
| raw | 0-8 | .693 | .715 | +.022 (.011/.008) | 9/1 |
| finished | 0-8 | .944 | .961 | +.017 (.014/.013) | 5/5 |
| raw | 3-8 | .691 | .714 | +.023 (.007/.008) | 9/1 |
| finished | 3-8 | .951 | .963 | +.012 (.009/.009) | 6/4 |
| raw | 6-8 | .680 | .703 | +.023 (.014/.009) | 7/3 |
| finished | 6-8 | .942 | .966 | +.025 (.021/.009) | 6/4 |

Finished, seeds 0-8, per problem: tower_0243 +.135, bridge_0227 +.040, cantilever_0118 +.026; the other seven between
-.022 (bridge_0155) and +.004.

## T2pub held-out, added seeds 3-5 (12-29; family ends at seeds 0-5)

seeds_ext_alt.sh (slurm-mcp j3823), drc GPU 4: cs3 seeds 3-5 23:05-00:01 (3,268 s), fcr1g17 00:02-01:10 (3,982 s); failed
0; first prompts equal on seeds 0-5 (10 problems, 120 episodes). Every episode rescored on data/T2pub.jsonl (sha256
46b3048a). Files `seeds_ext/tables/{line,pair3_fcr1g17_vs_cs3}_T2pub_s{0-5,0-2,3-5}.{md,json}`,
`seeds_ext/krule/k_rule_T2pub_s0-5.json`. No finisher for the added seeds (not ordered).

| line | seeds | S_40 (se problems / se seeds) | feasible | q_B |
|---|---|---|---|---|
| cs3 | 0-5 | .700 (.014/.004) | 60/60 | .796 |
| fcr1g17 | 0-5 | .731 (.017/.015) | 60/60 | .817 |
| cs3 | 0-2 | .694 (.013/.007) | 30/30 | .795 |
| fcr1g17 | 0-2 | .752 (.024/.011) | 30/30 | .847 |
| cs3 | 3-5 | .705 (.023/.004) | 30/30 | .797 |
| fcr1g17 | 3-5 | .709 (.018/.024) | 30/30 | .786 |

Per problem, S_40 mean over seeds 0-5 (all 6/6 feasible):

| line | 03 | 09 | 15 | 21 | 27 | 33 | 39 | 45 | 51 | 57 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | .703 | .719 | .694 | .747 | .726 | .608 | .700 | .641 | .731 | .728 |
| fcr1g17 | .792 | .811 | .783 | .768 | .709 | .685 | .679 | .725 | .689 | .666 |

Paired fcr1g17 - cs3 on S_40 (mean over seeds, se over problems; se over seeds; W/L over problems):

| seeds | pairs | d | (a) before both feasible | (b) after | W/L |
|---|---|---|---|---|---|
| 0-5 | 60 | +.031 (.020; .016) | +.000 (.000; .000) | +.031 (.020; .016) | 6/4 |
| 0-2 | 30 | +.058 (.027; .007) | +.001 (.001; .000) | +.057 (.027; .007) | 7/3 |
| 3-5 | 30 | +.004 (.024; .023) | +.000 (.000; .000) | +.004 (.024; .023) | 4/6 |

Per seed d: +.045, +.062, +.067, +.004, -.036, +.045 (seeds 0-5); both feasible at call 0 in 9 of 10 problems at every seed.

## T3 held-out, seeds 0-20 (12-29; drc seeds 0-11, Orchard seeds 12-20)

Seeds 0-11 on drc (9-11: seeds_ext_alt.sh, cs3 01:10-03:30, fcr1g17 03:30-05:59, failed 0); seeds 12-20 from Orchard stage
98zz_t3s1220_9b (90 + 90 episodes, Drive copy gdrive:dopt_backup/orchard/project/dopt_b1_9b/seeds_ext, md5 180/180 against
MD5_T3_s12-20.txt, list md5 861ad01e = Orchard source; copy `seeds_ext/orchard_MD5_T3_s12-20.txt`). `seeds_ext/t3_s020.sh`
(drc j3835, log `seeds_ext/RUN_LOG_T3_s020.txt`): first prompts equal on seeds 0-20 (10 problems, 420 episodes); every
episode rescored on data/T3.jsonl (sha256 10261468). Files `seeds_ext/tables/{line,pair3_fcr1g17_vs_cs3}_T3_s{0-20,0-2,
3-20,0-11,3-11}.{md,json}`, `seeds_ext/krule/k_rule_T3_s0-{11,20}.json`, `seeds_ext/tables/paired_T3_fin_s*.{json,out}`,
`seeds_ext/tables/T3_{cs3,fcr1g17}_s{0to20,3to20,0to11}.json` (per-block finisher tables on drc /storage/wxu/done_c2/tables/T3_<line>_s{911,1214,1517,1820}.json).

| line | seeds | S_40 (se problems / se seeds) | feasible | q_B |
|---|---|---|---|---|
| cs3 | 0-20 | .637 (.024/.004) | 209/210 | .704 |
| fcr1g17 | 0-20 | .652 (.020/.004) | 210/210 | .708 |
| cs3 | 3-20 | .638 (.023/.004) | 180/180 | .706 |
| fcr1g17 | 3-20 | .651 (.020/.004) | 180/180 | .707 |
| cs3 | 0-11 | .633 (.026/.006) | 119/120 | .699 |
| fcr1g17 | 0-11 | .658 (.023/.002) | 120/120 | .716 |

Per problem, S_40 mean over seeds 0-20:

| line | br 0011 | br 0086 | br 0155 | br 0227 | ca 0118 | ca 0244 | ca 0259 | ca 0316 | to 0243 | to 0333 |
|---|---|---|---|---|---|---|---|---|---|---|
| cs3 | .641 | .575 | .524 | .632 | .709 | .740 | .692 | .680 | .517 (20/21) | .660 |
| fcr1g17 | .640 | .584 | .544 | .644 | .690 | .741 | .726 | .697 | .589 | .666 |

Paired fcr1g17 - cs3 on S_40 (mean over seeds, se over problems; se over seeds; W/L over problems):

| seeds | pairs | d | (a) before both feasible | (b) after | W/L |
|---|---|---|---|---|---|
| 0-20 | 210 | +.015 (.008; .005) | +.010 (.005; .003) | +.005 (.006; .004) | 8/2 |
| 0-2 | 30 | +.024 (.032; .014) | +.025 (.022; .021) | -.002 (.017; .013) | 6/4 |
| 3-20 | 180 | +.014 (.006; .005) | +.008 (.004; .002) | +.006 (.006; .004) | 7/3 |
| 0-11 | 120 | +.026 (.008; .005) | +.013 (.007; .005) | +.012 (.003; .005) | 10/0 |
| 3-11 | 90 | +.026 (.007; .006) | +.009 (.004; .003) | +.017 (.004; .005) | 10/0 |

Per problem d (seeds 0-20): tower_0243 +.071, cantilever_0259 +.034, bridge_0155 +.020, cantilever_0316 +.016, bridge_0227
+.013, bridge_0086 +.009, tower_0333 +.007, cantilever_0244 +.001, bridge_0011 -.002, cantilever_0118 -.019.

k rule: seeds 0-11 none (s_b^2 -.00005 <= 0, s_w^2 .00816, mean d +.0255); seeds 0-20 k = ceil(s_w^2/s_b^2) = 32 (s_b^2
.00024, s_w^2 .00749, MS_between .01249, mean d +.015; k_rule field 33), against the cap of seeds 0-20.

T3 finished pair (stored finisher unchanged, `seeds_ext/fin_t3_ext.sh` per block 9-11, 12-14, 15-17, 18-20). q_40, missing
feasible = 0, se problems / seeds; W/L over problems. Stops: 399 "trust region below the design format", 20 converged,
1 no feasible design (seeds 0-20, both lines).

| q_40 | seeds | cs3 | fcr1g17 | fcr1g17 - cs3 | W/L |
|---|---|---|---|---|---|
| raw | 0-20 | .704 | .708 | +.004 (.009/.006) | 6/4 |
| finished | 0-20 | .957 | .960 | +.003 (.006/.006) | 4/6 |
| raw | 3-20 | .706 | .707 | +.001 (.008/.006) | 6/4 |
| finished | 3-20 | .962 | .960 | -.001 (.002/.004) | 5/5 |

Per block, fcr1g17 - cs3 raw / finished: 9-11 +.003 (.008/.006) / -.008 (.008/.003); 12-14 -.013 (.012/.009) / -.005
(.006/.005); 15-17 -.026 (.025/.011) / -.016 (.007/.009); 18-20 -.002 (.014/.015) / -.001 (.004/.003).
