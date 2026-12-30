# Task 10.6 — Arm 1 (`d1u`, update 40) after the numerical finish, against fcr1g17

**State 12-30 05:40.** T2pub is finished on all 60 held-out episodes. Arm 1's drop shrinks from −.054 to **−.014 (.008; .013)** on the final term q_40 after the hand-off. The finished drop is still beyond both SEs, by a small margin. T4 was finished as well, because the armed drc job ran when the export landed. It reproduces the builder's raw S_40 exactly. Its q_40 pair is reported below beside the builder's S_40 pair.

## 1. Inputs

| item | value |
|---|---|
| episodes | Orchard reading `d1u_eval` (`98zz_zk2readd1u_9b`), exported to `gdrive:dopt_backup/orchard/project/dopt_b1_9b/d1u_eval/`; MD5SUMS md5 e92052e5; pulled T2pub 60/60 and T4 90/90, every file md5-checked |
| episode check | clean footers; method `d1u_qwen35_9b_g40`; T2pub 10 problems × seeds 0–5, T4 10 boards × seeds 0–8; problem ids equal the held-out files |
| identity with the builder's reading | raw S_40 from the pulled footers: T2pub arm 1 .686 (builder .686); T4 arm 1 − fcr1g17 +.021 (.012; .014) (builder +.021 (.012; .014)) |
| T2pub finisher | `fin_fd.py` (file of record, md5 bdab9384), the noisy black-box finisher of the stored fcr1g17 T2pub finishes; one finish per episode from its last leader; problem file `t2pub_v1/heldout.jsonl` md5 d74694f2; leaders by `leaders_t4rev.py` (md5 5db2fde2) |
| T4 finisher | `fin_c2_t3t4.py T4` in drc `t4rev` (deterministic), one finish per episode from its last leader, leaders by `leaders.py` (md5 5db2fde2) |
| fcr1g17 reference | T2pub: stored finishes seeds 0–5 (`r8/T2pub_fcr1g17_s0to5.json`, joined from `tables/T2pub_fcr1g17{,_s35}.json`); T4: stored finishes seeds 0–8 (`tables/T4_fcr1g17{,_s35,_s68}.json`) |
| pairing | (problem, seed) cell by cell, all cells present on both lines; SEs over problems and over seeds |
| runs | T2pub trace `cpuonly` job 812222 (64 cores, 05:15–05:36); T4 drc nice 19, 03:50–03:52 |

## 2. T2pub (the family that dropped)

| line | episodes | q_40 raw (SE problems / SE seeds) | finished q_40 (SE problems / SE seeds) |
|---|---|---|---|
| arm 1 | 60 | .763 (.028 / .010) | .913 (.013 / .006) |
| fcr1g17 | 60 | .817 (.018 / .020) | .928 (.015 / .015) |
| **arm 1 − fcr1g17** | 60 pairs | **−.054 (.017; .019)** | **−.014 (.008; .013)** |

- The finish closes about three quarters of the raw q_40 gap: −.054 becomes −.014. What remains is beyond SE_problems (.008) and just beyond SE_seeds (.013).
- By problem (raw → finished): 03 +.025 → −.020, 09 −.034 → +.004, 15 −.130 → −.027, 21 −.002 → −.012, 27 −.014 → −.041, 33 −.028 → −.028, 39 −.071 → −.053, 45 −.107 → −.008, 51 −.056 → +.007, 57 −.122 → +.034. Seven of ten problems remain below fcr1g17 after the finish.
- By seed 0–5 (finished): −.003, −.019, −.026, −.050, +.041, −.029.
- Finisher end codes on arm 1: 42 stopped at the call limit, 14 converged, 4 stopped on noise. The finish improved all 60 episodes; mean finisher calls 475. On fcr1g17 seeds 0–2 the codes were 23 / 6 / 1 of 30, with mean calls 429.
- The builder's raw S_40 reading (−.045 (.011; .016)) weights the whole trajectory. q_40 is the end design only. The finish acts on that end design.

## 3. T4

| pair | quantity | raw | finished |
|---|---|---|---|
| arm 1 − fcr1g17, this run | q_40 (end design), one finish per episode | +.007 (.011; .008) | +.005 (.011; .007) |
| arm 1 − fcr1g17, builder (`ANSWERS_task9_2_arm1_final.md` §2.6) | S_40 (.7 · mean over 40 calls + .3 · end), 924 finishes (every leader) | +.021 (.012; .014) | +.017 (.012; .014) |

Line means for q_40: arm 1 .787 raw and .798 finished; fcr1g17 .780 raw and .793 finished.

My finished pair does not equal the builder's +.017. The two pairs measure different quantities, so this is not a finisher-setting difference:
- The builder's value is finished S_40, which needs a finish at every leader (924 finishes).
- Mine is finished q_40, the end term only (90 finishes from the last leaders).
- The episodes are the same. Raw S_40 recomputed from my pulled footers gives the builder's +.021 (.012; .014) exactly.
- The finisher settings of the two runs were not compared, because the quantities already differ.

On the end design alone, arm 1's T4 gain is within both SEs, raw and finished.

## 4. Files

- trace `/trace/scratch/biosimmlab/wxu2/dopt/done_c2/r10/`: `RUN_LOG_T2pub_d1u.txt`, `T2pub_d1u.json`, `paired_T2pub_d1u.{json,out}`, `lines_T2pub_d1u.md`, `src_d1u/` (pulled episodes); finishes in `out/T2pub_d1u/`; driver `code/r10/d1u_fin_t2.sh` (md5 2866432b).
- drc `/storage/wxu/done_c2/rev1229/d1u/`: `RUN_LOG_T4.txt`, `tables/T4_d1u.json`, `tables/paired_T4_d1u.{json,out}`, `tables/lines_T4_d1u.md`, `fin/T4/`, `src/`; driver `code/r9/d1u_fin_t4.sh` (md5 7227fa73).
