# hzn2 result: does the teacher's action keep its lead when cs3 continues? (Orchard, 12-08)

Order: coordinator 12-08 14:20. Run: stage 59_hzn2_9b, chain jobs 182445 then 182843, generation 14:29 to 16:20,
1600/1600 tasks. Readout: `hzn2_readout.py` (md5 dccb6513) on `$R9/hzn2/run`; full tables in
`out/hzn2_readout.{md,json}`, the 50-group partial in `out/hzn2_partial50.{md,json}`.

## Design

- Starts: 100 decision states from the 200 seed-0 Flash teacher episodes (teacher_dsv41f, v4 train problems),
  17 improve + 8 repair per family, one state per problem (`starts_hzn2.jsonl`, sha1 9b8402aa).
- Siblings: sibling 0 replays the teacher's stored reply (its decision `t_upto`, 1 or 2 decisions until one
  counted call); siblings 1-3 are cs3 (`merged_run3`) replies.
- Continuations: 3 cs3 continuations x 9 calls per sibling.
- SFT flag: all 100 starts come from the seed-0 set (rows in SFT rounds 1-2), so the split is by whether the
  teacher decision was a kept SFT row: 90 yes, 10 no.

## Counts

- 98 groups in the readout. 3 own siblings made no counted call in their 2 decisions, which removes 2 starts.
- 1180 continuations ended on the call budget, 11 on the 18-decision cap.

## Definitions

- L_k = teacher minus the mean of the 3 own siblings, continuation means, cumulative over calls 1..k.
- L_best = teacher minus the own sibling ranked best on continuation 1, both valued on continuations 2-3.
- L_nm = L on starts where the teacher's call-1 action matches none of the own call-1 actions.
- Catch-up slope: hzn1's within-group OLS of the calls 2..k gain on the call-1 gain.
- Units: qS (w-weighted dq, T4 in log q; 40 L is in S_B points) and r (r3h call reward). se clustered by start.

## Results (qS, se)

| cell | groups | match | L_1 | L_2 | L_4 | L_10 | L_best,1 | L_best,10 | L_nm,10 |
|---|---|---|---|---|---|---|---|---|---|
| all | 98 | .15 | +.056 (.019) | +.049 (.016) | +.019 (.011) | +.014 (.005) | +.021 (.022) | +.012 (.007) | +.016 (.006) |
| improve | 66 | .21 | +.003 (.003) | +.002 (.003) | -.006 (.005) | +.001 (.003) | -.005 (.004) | +.001 (.005) | +.002 (.004) |
| repair | 32 | .03 | +.164 (.055) | +.147 (.045) | +.070 (.029) | +.042 (.015) | +.074 (.067) | +.035 (.019) | +.041 (.015) |
| T1 repair | 8 | .12 | -.035 (.035) | -.024 (.024) | -.024 (.024) | -.005 (.022) | -.105 (.105) | -.010 (.027) | -.014 (.023) |
| T2 repair | 8 | 0 | +.187 (.095) | +.075 (.056) | +.055 (.024) | +.048 (.016) | +.145 (.094) | +.059 (.036) | +.048 (.016) |
| T3 repair | 8 | 0 | +.126 (.131) | +.200 (.101) | +.022 (.009) | +.028 (.012) | +.047 (.183) | +.026 (.018) | +.028 (.012) |
| T4 repair | 8 | 0 | +.378 (.116) | +.337 (.106) | +.228 (.093) | +.096 (.046) | +.208 (.140) | +.064 (.061) | +.096 (.046) |
| sft_row | 90 | .17 | +.061 (.021) | +.054 (.018) | +.021 (.011) | +.015 (.006) | +.022 (.024) | +.014 (.008) | +.018 (.007) |
| sft_not_row | 8 | 0 | 0 | 0 | 0 | +.004 (.009) | 0 | -.005 (.005) | +.004 (.009) |

Families over both phases, qS L at k = 1 / 4 / 10: T1 (25) -.004 / -.005 / +.002; T2 (25) +.063 (.034) /
+.011 / +.014 (.009); T3 (25) +.036 (.042) / -.006 / +.010 (.006); T4 (23) +.133 (.054) / +.080 (.039) /
+.033 (.018).

Means at k = 10 (qS): all teacher .239, own .224; repair teacher .623, own .582; improve teacher .052, own .051.

Reward units (r), L at k = 1 / 4 / 10: all +.075 (.024) / +.036 (.026) / +.021 (.025); improve +.026 (.021) /
+.009 (.014) / +.011 (.009); repair +.176 (.054) / +.090 (.075) / +.041 (.074).

Catch-up slope (all, qS): -.59 at k = 2, -.77 at k = 4, -.86 at k = 8, -.90 at k = 10 (se .04 to .10).
Improve: -.56 at k = 4, -.90 at k = 10. Repair: -.77 at k = 4, -.90 at k = 10.

Call-1 classes (hit / no gain / refused):

| cell | teacher | own |
|---|---|---|
| all | .56 / .40 / .04 | .42 / .50 / .08 |
| improve | .50 / .44 / .06 | .34 / .59 / .08 |
| repair | .69 / .31 / 0 | .59 / .32 / .08 |
| T4 repair | 1.0 / 0 / 0 | .50 / .17 / .33 |
| T1 repair | 0 / 1.0 / 0 | .17 / .83 / 0 |
| sft_not_row | 0 / .50 / .50 | .04 / .83 / .12 |

## Findings

1. **Improve states: no lead at any k.** Over 66 groups the teacher's action is level with cs3's own actions
   from k = 1 to k = 10 (|L| <= .006, within 1.2 se), and .011-.012 behind the best own sibling at k = 2-3 (about 2 se).
   The teacher's first call hits more often (.50 vs .34), but improve hits are small in qS and the own
   continuations make up the difference by k = 3.
2. **Repair states: a lead that shrinks but stays.** L is +.164 (.055) at k = 1, +.070 (.029) at k = 4 and
   +.042 (.015) at k = 10: a quarter of the call-1 lead remains after 10 calls (40 L = 1.66 S_B points).
   Against the best own sibling the lead is +.074 (.067) at k = 1 and +.035 (.019) at k = 10.
3. **The repair lead sits in T2, T3 and T4.** T4 repair carries the most (+.378 at k = 1, +.096 (.046) at
   k = 10). There cs3 refuses at call 1 in a third of own siblings and the teacher hits in all 8. In T1 repair the
   teacher's first call gained nothing in all 8 starts.
4. **The teacher acts differently, not only better.** Its call-1 action matches an own action in 15% of starts
   (improve 21%, repair 3%). L without matched starts is slightly larger than L (+.070 vs +.056 at k = 1).
5. **Catch-up matches hzn1.** Within a group, about 90% of a call-1 gain difference is given back by k = 10
   (slope -.90). This matches hzn1, where the slope was -.90 at k = 8 for cs3's own siblings.
6. **The SFT-row split does not separate anything.** The 8 non-row groups are teacher refusals or no-gain first
   calls, and both L and L_best are about 0. The 90 row groups reproduce the all-cell numbers.
