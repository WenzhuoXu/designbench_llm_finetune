# Readout A: where the teacher's whole-episode margin over cs3 arises (coordinator 12-08 16:35; Orchard CPU, 16:35)

## Files

- Teacher: the Flash teacher_dsv41f seed-0 episodes on the 200 v4 train problems.
  - Drive: gdrive:dopt_backup/trace/scratch/dopt/runs/harness/v4/teacher_T*/teacher_dsv41f/*__s0.jsonl.
  - Orchard copy: dopt_b1_9b/hzn2/teacher_v4.
- cs3: merged run3/final, seed 0, on the same 200 problems. These are the 12-06 train-pool episodes in
  dopt_b1_9b/pool_v1_9b/episodes/*__cs3_qwen35_9b_merged__s0.jsonl (pool sha1 7594cc72a09a), the run behind
  RECOMMENDATION.md "Update 12-06 15:55".
- Problems: dopt/data/families/v4/T*/train.jsonl. They supply witnesses and the objective.
- Script: episode_lead.py (md5 6a2a117e on Orchard).

## Scale

- q per call is dopt.score.trajectory's q: 0 while infeasible, .5 at the ordinary witness, 1 at the better witness.
- S_B = .7 mean(q_1..q_40) + .3 q_40.
- T4 is linear. The v4 train files carry no q_scale, and with linear T4 the run reproduces FACTS line 145 exactly:
  .855 vs .791, +.064 (.010), 150/46 with 4 ties. Per family it also matches: T1 .765/.678, T2 .773/.752,
  T3 .908/.842, T4 .974/.893.
- With T4 on a log scale: all +.066 (.010), T4 +.091 (.012), split .035 / .026 / .019 / .007 / .004.
- Paired by problem, se = sd / sqrt(n). Every cell has n >= 21, so none is too small.
- Tables: out/epA_lin.{md,json}; the log-T4 variant is in out/epA_log.{md,json}.

## Findings

1. **The lead in q_c peaks at calls 2-5 and is flat from call 20 on.**
   - Overall lead: +.074 at c = 1, +.210 at c = 2, +.230 at c = 5, +.102 at c = 10, +.070 at c = 15, +.043 at c = 20,
     +.040 at c = 30, +.035 at c = 40.
   - From call 20 the lead stays at .035-.043: cs3 does not close it, and the teacher does not widen it.
2. **The +.064 splits into:**
   - calls 1-5: +.017;
   - calls 6-10: +.011;
   - calls 11-20: +.011;
   - calls 21-40: +.014;
   - final: +.011 (se .002-.004 each).
   - So 44% comes from calls 1-10 and 39% from calls 21-40 plus the final. The late 39% is the level difference that
     stands at call 20 and is carried to the end, not new late gains.
3. **The families differ.**
   - T4 and T3 are early. T4's lead is +.47 at calls 2-5 and +.005 at call 40, so 75% of its +.081 falls in calls
     1-10. T3 peaks at +.33 at call 5.
   - T1 grows: its lead goes from +.041 at c = 1 to +.112 at c = 30. Of T1's +.087, +.063 comes from calls 21-40 plus
     the final.
   - T2 is small and early: +.091 at c = 1, +.015 at c = 40.
4. **Feasibility.**
   - Share of calls with an infeasible incumbent: teacher .074, cs3 .132.
   - First feasible call: 3.08 vs 4.69 (T4 1.50 vs 4.96).
   - Never feasible: 3 teacher episodes vs 7 cs3 episodes, all T1.
   - On the 115 problems where both arms became feasible within one call of each other (61 of them feasible from the
     start), the margin is +.025 (.008). That is about 40% of the full margin.
5. **Late calls 21-40: no difference in gains.**
   - q gains per episode: 2.37 vs 2.34. Their total size: .063 vs .072.
   - The teacher improves its incumbent objective more often there (7.87 vs 6.53 times). The extra improvements leave
     q unchanged: the incumbent is already at q = 1, or still at or below the ordinary witness.
   - No q gain after call 10: teacher .55, cs3 .38.
6. **Wasted calls.** Refused decisions are charged calls that yield no design.
   - Refused per episode: teacher .70, cs3 2.21 (T4 2.26 vs 6.96).
   - Malformed: .06 vs .23 (T3 0 vs .74).
   - Uncharged revisits: 1.04 vs .81.

## 1. Mean incumbent q_c, teacher / cs3 / lead (se)

| cell | c=1 | c=2 | c=5 | c=10 | c=15 | c=20 | c=30 | c=40 |
|---|---|---|---|---|---|---|---|---|
| all | .269/.195/+.074 (.018) | .483/.272/+.210 (.027) | .691/.460/+.230 (.027) | .781/.679/+.102 (.022) | .833/.763/+.070 (.017) | .868/.825/+.043 (.012) | .910/.869/+.040 (.012) | .932/.897/+.035 (.011) |
| T1 | .335/.293/+.041 (.027) | .412/.335/+.077 (.030) | .536/.460/+.076 (.030) | .615/.557/+.058 (.048) | .719/.647/+.072 (.041) | .769/.681/+.087 (.031) | .834/.722/+.112 (.037) | .866/.776/+.090 (.033) |
| T2 | .272/.181/+.091 (.032) | .407/.325/+.082 (.037) | .531/.479/+.053 (.021) | .622/.596/+.026 (.024) | .687/.659/+.028 (.021) | .761/.740/+.021 (.025) | .841/.834/+.007 (.023) | .893/.878/+.015 (.016) |
| T3 | .194/.143/+.051 (.032) | .408/.197/+.211 (.053) | .751/.420/+.330 (.063) | .898/.802/+.096 (.041) | .927/.859/+.068 (.034) | .945/.900/+.045 (.026) | .964/.929/+.035 (.021) | .969/.938/+.031 (.020) |
| T4 | .274/.162/+.111 (.048) | .703/.231/+.472 (.065) | .944/.482/+.462 (.061) | .988/.762/+.226 (.051) | .998/.887/+.112 (.036) | .999/.979/+.020 (.008) | .999/.991/+.008 (.004) | 1.000/.995/+.005 (.003) |

## 2. S_B margin split (.7 x mean-over-calls part by band, .3 x final), lead (se)

| cell | 1-5 | 6-10 | 11-20 | 21-40 | final | total |
|---|---|---|---|---|---|---|
| all | +.017 (.002) | +.011 (.002) | +.011 (.002) | +.014 (.004) | +.011 (.003) | +.064 (.010) |
| T1 | +.006 (.002) | +.005 (.003) | +.014 (.006) | +.036 (.012) | +.027 (.010) | +.087 (.024) |
| T2 | +.005 (.002) | +.002 (.002) | +.005 (.004) | +.004 (.007) | +.004 (.005) | +.021 (.015) |
| T3 | +.021 (.004) | +.014 (.004) | +.011 (.005) | +.012 (.007) | +.009 (.006) | +.067 (.022) |
| T4 | +.036 (.004) | +.025 (.004) | +.016 (.004) | +.003 (.001) | +.001 (.001) | +.081 (.010) |

## 3. Feasibility

| cell | infeasible-call share T / C (lead se) | never feasible T / C | first feasible call T / C (episodes ever feasible; feasible at 0) | margin, both feasible from the same call ±1 (n; both at 0) |
|---|---|---|---|---|
| all | .074 / .132 (−.058 (.009)) | .015 / .035 | 3.08 / 4.69 (197 / 193; 61 / 61) | +.025 (.008) (115; 61) |
| T1 | .200 / .288 (−.088 (.029)) | .060 / .140 | 6.43 / 7.33 (47 / 43; 25 / 25) | +.012 (.006) (28; 25) |
| T2 | .026 / .040 (−.015 (.006)) | 0 / 0 | 1.80 / 2.38 (50 / 50; 12 / 12) | +.010 (.017) (37; 12) |
| T3 | .050 / .093 (−.043 (.012)) | 0 / 0 | 2.78 / 4.48 (50 / 50; 12 / 12) | +.040 (.020) (29; 12) |
| T4 | .019 / .105 (−.086 (.015)) | 0 / 0 | 1.50 / 4.96 (50 / 50; 12 / 12) | +.049 (.013) (21; 12) |

## 4. Late behaviour

The q gains columns count what S_B sees; objective changes are given for reference.

| cell | q gains in 21-40 per episode T / C (lead se) | their total size T / C (lead se) | objective changes 21-40 T / C | no q gain after 10, T / C | no q gain after 20, T / C |
|---|---|---|---|---|---|
| all | 2.37 / 2.34 (+.03 (.25)) | .0634 / .0715 (−.0081 (.0087)) | 7.87 / 6.53 | .55 / .38 | .69 / .58 |
| T1 | 1.18 / 1.08 (+.10 (.33)) | .0971 / .0947 (+.0024 (.0236)) | 5.62 / 4.80 | .60 / .58 | .78 / .70 |
| T2 | 7.18 / 6.44 (+.74 (.84)) | .1322 / .1380 (−.0058 (.0218)) | 11.04 / 9.24 | 0 / 0 | .20 / .10 |
| T3 | .82 / 1.10 (−.28 (.33)) | .0236 / .0377 (−.0141 (.0127)) | 7.34 / 5.42 | .74 / .46 | .84 / .74 |
| T4 | .28 / .74 (−.46 (.25)) | .0005 / .0154 (−.0149 (.0057)) | 7.46 / 6.66 | .86 / .46 | .94 / .80 |

## 5. Decisions per episode, teacher / cs3 (lead se)

| cell | refused | invalid (malformed + unfinished) | no counted call (revisit, stop) | all decisions |
|---|---|---|---|---|
| all | .70 / 2.21 (−1.51 (.24)) | .06 / .23 (−.17 (.07)) | 1.04 / .81 (+.23 (.63)) | 40.95 / 40.81 |
| T1 | .24 / .50 (−.26 (.15)) | .02 / .06 (−.04 (.05)) | .14 / .38 (−.24 (.16)) | 40.14 / 40.38 |
| T2 | .22 / .76 (−.54 (.31)) | 0 / .02 (−.02 (.02)) | .02 / .10 (−.08 (.05)) | 40.02 / 40.10 |
| T3 | .08 / .64 (−.56 (.11)) | 0 / .74 (−.74 (.24)) | .30 / .22 (+.08 (.18)) | 40.30 / 40.22 |
| T4 | 2.26 / 6.96 (−4.70 (.74)) | .22 / .12 (+.10 (.12)) | 3.72 / 2.54 (+1.18 (2.54)) | 43.34 / 42.54 |
