# hzn1 result (12-08): at how many calls do cs3's sibling replies differ reproducibly

Owner's question: "8次到底有没有好坏？到底几次有信号？" Collection: Orchard chain stage 58_hzn1_9b (job 182445,
orchard-community-4, 4 H100s), 12:41:46-14:06:34. Generation took 83 min, and all 1,600 tasks finished with no
failures. Design as ordered (HZN1_PREP.md):
- 100 starts (r3h's own draw), 4 sibling first actions each, one counted call each;
- 3 independent continuations of each sibling, 9 counted calls each or to the end of the 40-call budget;
- cs3 = merged_run3, no adapter, training sampling settings.

Full tables: `out/hzn1_readout.md` (per family, phase and family x phase; units qS, r, rS) and `out/hzn1_readout.json`.

## How to read the columns

- v_k: sum over the first k calls of w_c dq_c, with w_c = 0.3 + 0.7(B - c + 1)/B (qS, at the scale of record, T4 log q),
  and the same in reward units (r).
- D_k: rank the 4 siblings by continuation 1, then evaluate on continuations 2-3: best minus group mean. D_1 is
  in sample, because call 1 is shared.
- ICC: the share of within-group variance of v_k that belongs to the first action.
- slope: the within-group slope of the calls-2..k gain on the call-1 gain.
- All se are clustered by start.

## All starts, qS (S_B units)

| k | full-window groups | D_k (se) | 40 D_k | ICC (se) | v_k = 0 | slope (se) |
|---|---|---|---|---|---|---|
| 1 | 100 | +.058 (.014) | 2.30 | – | .85 | – |
| 2 | 100 | +.038 (.010) | 1.54 | .46 (.08) | .75 | −.50 (.06) |
| 3 | 99 | +.021 (.007) | 0.84 | .20 (.09) | .66 | −.68 (.06) |
| 4 | 98 | +.018 (.007) | 0.73 | .17 (.05) | .59 | −.82 (.05) |
| 5 | 96 | +.014 (.007) | 0.56 | .11 (.08) | .56 | −.86 (.04) |
| 6 | 93 | +.009 (.007) | 0.35 | .09 (.14) | .53 | −.87 (.05) |
| 8 | 86 | +.017 (.005) | 0.68 | .07 (.05) | .48 | −.90 (.05) |
| 10 | 82 | +.014 (.006) | 0.57 | .13 (.06) | .46 | −.90 (.05) |

## Findings

1. **At 8 calls, siblings differ only in repair starts.** The sibling that ranked best on one continuation is
   still ahead on fresh continuations, by D_8 = +.017 S_B (se .005). That lead comes from repair starts:
   - repair (36 starts): +.037 (se .012), 40 D = 1.46;
   - improve (64 starts): +.006 (se .005), not distinguishable from 0.
2. **The first action's share of variance is non-zero only up to k = 4.** It is .46 at k = 2, .20 at k = 3 and
   .17 at k = 4, and indistinguishable from 0 from k = 5 on. In improve starts it is .40 at k = 2 and between −.01
   and .06 (se about .1) from k = 3.
3. **Later calls catch up.** The slope reaches −.82 by k = 4 and −.90 by k = 8, so later calls make up about 90% of
   a sibling's call-1 lead. The ICC of calls 2..k alone (.42-.57) mirrors this slope and is not separate evidence
   about the first action.
4. **Most improve continuations gain nothing.** 58% of improve continuations still have v_8 = 0, against 31% of
   repair continuations.

## By family (qS D_k, se) at k = 2 / 4 / 8 / 10

- T1: .044 (.025) / .024 (.016) / .020 (.008) / .011 (.009)
- T2: .034 (.018) / .027 (.010) / .018 (.012) / .018 (.014)
- T3: .044 (.019) / .003 (.016) / .017 (.013) / .001 (.008)
- T4: .033 (.015) / .019 (.010) / .012 (.011) / .027 (.016)

## Reward units (r, all starts)

- D_k: .048 (.011) at k = 2; .034 (.012) at k = 4; .001 (.010) at k = 6; .025 (.014) at k = 8; .035 (.018) at k = 10.
- By phase at k = 8: improve .009 (.007); repair .054 (.037).

## What bends it

- 18 starts have budget for fewer than 9 more calls. Their 216 continuations end at the budget, so there are 86
  full-window groups at k = 8 and 82 at k = 10.
- No continuation ended early by the policy, by the decision cap or by prompt overflow.
- T4 is on log q (rev 2), so it is not comparable with kwin's linear T4.
