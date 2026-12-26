# mpr1 (stage 15): cause readout from stored records, 12-26

Sources on Orchard, under `dopt_b1_9b/`: `mpr1/{progress.jsonl, mpr_records.jsonl, logs/train_mpr.log, ckpt_mpr}`, `fcr1/{logs/train_gpg.log, progress.jsonl, ckpt_gpg}`, both hydra configs, `mpr1_eval` and `fcr1_eval` episodes. No new episode, no training. Scripts and raw outputs: `dopt_b1_9b/mpr1_cause/` (copies in `rev16_prep/mpr1_cause/`).

## Result

1. The adapter did move: |dW| is .870 after 72 updates, against .524 for fcr1 after 17. The movement has the size of a walk without a preferred direction. From update 32 to 71, |B| moved .486. Uncorrelated gradients through Adam (beta1 .9) at the measured step size give .511; a straight path gives .84.
2. The direction shared by successive updates carries .6 % to 1.6 % of the update gradient's energy (Adam state at updates 72 and 71; −.3 % at 31). The other share is specific to the single update.
3. On the held-out problems, mpr1 and fcr1g17 differ in the first decision and in the final class as often as two seeds of one model do. No systematic change of behaviour shows at this sample size.
4. The one training return that rose is T4 improve on fixed starts: +.041 (se .021), last third minus first. T4 repair is +.014 (.013), T1pub repair −.000 (.004), T1pub improve −.002 (.015). The T4 rise does not show in held-out T4.
5. fcr1 did not gain over its own start on T4 beyond the se: fcr1g17 − pkb1g18 is +.011 (se problems .020, se seeds .011), part (b) −.007 (.016; .005). Its +.081 (.023; .031) is against cs3 and was built up by earlier stages. Section (c) is therefore a comparison with a stage that also shows no T4 gain of its own.
6. The low repeated share is not particular to mpr1. It is between −.9 % and +.7 % in t4d1c, rs1k2, t4d1p, rs1k3, imp1, pkb1, txr1, exr1, fcr1 and gpk1g. So it describes how these updates work, but it does not separate stages with a gain from stages without one.

## (a) How far the policy moved

Means over thirds of the run (mpr1 24 / 24 / 24 updates, fcr1 5 / 6 / 6).

| quantity | mpr1 first / middle / last | mpr1 update 1 -> 72 | fcr1 first / middle / last | fcr1 update 1 -> 17 |
|---|---|---|---|---|
| KL to the start, per token | 1.14e-3 / 1.34e-3 / 1.54e-3 | 2.95e-4 -> 1.71e-3 | 4.1e-4 / 1.51e-3 / 2.17e-3 | 9.9e-5 -> 2.18e-3 |
| policy term | −.0151 / −.0201 / −.0260 | −.0050 -> −.0146 | −.0096 / −.0137 / −.0123 | −.0071 -> −.0134 |
| gradient norm (clip at 1.0, never reached) | .0064 / .0064 / .0097 | .0064 -> .0064 | .0093 / .0085 / .0086 | .0104 -> .0102 |
| sampler against loss, mean abs log-ratio | .0146 / .0145 / .0144 | .0146 -> .0144 | .168 / .167 / .172 | .167 -> .174 |

- mpr1's KL is the logged `kl_loss` / .05 and is the **sum** of three means: on-policy tokens, T2pub anchors, T3 anchors. The split is not logged, so 1.71e-3 is an upper bound for the on-policy part. The value at update 1 is the numerical floor, because the adapter is still zero there.
- mpr1's KL reached 1.07e-3 by update 6 and stayed at 1.1e-3 to 1.4e-3 until about update 50. fcr1's rose for 12 updates, to 2.2e-3.
- At update 72 the KL penalty is 8.5e-5 and the policy term .0146. The gradient share of each is not stored.

Adapter weights. Checkpoints with weights on disk are 31, 32, 71, 72 (mpr1) and 1, 2, 16, 17 (fcr1), so a norm per update is not available on disk.

| | mpr1 31 / 32 / 71 / 72 | fcr1 1 / 2 / 16 / 17 |
|---|---|---|
| norm of B | .510 / .515 / .736 / .742 | .089 / .137 / .435 / .447 |
| size of one step in B | 31->32 .0213, 71->72 .0217 | 1->2 .0633, 16->17 .0252 |
| \|dW\| at the end | .870 | .524 |

The cosine between mpr1's and fcr1's dW is −.0003: the two stages moved in unrelated directions.

Repeated share of the update gradient = (r − f) / (1 − f), with r = sum m² / sum v from the stored Adam state (bias-corrected) and f = its value for gradients that are uncorrelated between updates.

| stage, last stored update | r | f | repeated share |
|---|---|---|---|
| mpr1 71 / 72 | .0675 / .0586 | .0527 / .0527 | 1.6 % / .6 % |
| fcr1 16 / 17 | .0759 / .0774 | .0766 / .0737 | −.1 % / .4 % |
| gpk1g 28 | .0625 | .0584 | .4 % |
| rs1k2 17 | .0748 | .0737 | .1 % |
| t4d1p 36 | .0565 | .0551 | .2 % |
| rs1k3 26 | .0661 | .0599 | .7 % |
| t4d1c 38 | .0499 | .0546 | −.5 % |

cbr1, mfr1 and sgo1L stopped at updates 7, 7 and 5. Their shares (1.8 %, 29 %, 16 %) come from very few updates and are not comparable with the rows above.

## (b) Held-out pairs, same problem and seed

Share of pairs that differ, mean over problems (se over problems). "Two seeds, one model" is the rate between seeds of fcr1g17 / of mpr1.

| family (pairs) | first decision differs | two seeds, one model | verbs of the first decision differ | two seeds, one model | final class differs | two seeds, one model |
|---|---|---|---|---|---|---|
| T4 (30) | .97 (.03) | 1.00 / .97 | .73 (.11) | .70 / .70 | 1.00 | 1.00 / 1.00 |
| T1pub (12) | .92 (.08) | 1.00 / 1.00 | .67 (.14) | .75 / .75 | .75 (.25) | .75 / .75 |
| T3 (30) | 1.00 | .97 / 1.00 | .57 (.11) | .53 / .60 | .93 (.04) | .90 / .97 |
| T2pub (30) | .97 (.03) | .90 / .97 | .70 (.08) | .73 / .73 | no class defined | |

Class: T4 the finisher's class, T3 installed members + materials + offsets, T1pub the multiplier tuple. In T4 no two episodes end in the same class, so the class comparison has no resolution there.

Who finished better where they differ (final raw objective of the pair):

| family | first decision differs: mpr1 / fcr1g17 / equal | mean dS_40 | final class differs: mpr1 / fcr1g17 / equal | mean dS_40 |
|---|---|---|---|---|
| T4 | 12 / 17 / 0 of 29 | −.014 | 13 / 17 / 0 of 30 | −.012 |
| T4, finished S_40 | 14 / 15 / 0 of 29 | −.011 | 14 / 16 / 0 of 30 | −.011 |
| T1pub | 3 / 5 / 3 of 11 | +.011 | 3 / 6 / 0 of 9 | +.002 |
| T3 | 16 / 14 / 0 of 30 | −.012 | 14 / 14 / 0 of 28 | −.014 |
| T2pub | 13 / 16 / 0 of 29 | −.021 | no class | |

Same-seed pairs scatter like independent draws: the sd of the T4 S_40 difference between seeds is .185, against .164 expected for independent draws. T3 is .068 against .067, T2pub .094 against .099, T1pub .134 against .143. The shared seed removes no noise from the comparison.

## (c) Recipe as run, fcr1 against mpr1

| | fcr1 (stage 9) | mpr1 (stage 15) |
|---|---|---|
| start and KL reference | merged_pkb1g18 | merged_fcr1g17 |
| adapter | fresh, r 64, alpha 128 | same |
| lr, optimizer | 1e-5, AdamW .9 / .95, no decay, clip 1.0 | same |
| optimizer steps per update | 1 (optimizer step 17 at update 17) | 1 (optimizer step 72 at update 72) |
| updates | 17 | 72 |
| rows trained per update | 372 to 829, mean 632, of about 1,700 | 520 to 540, of which (means by third) about 361 to 375 on-policy with non-zero advantage, 11 to 16 stored-chain, 32 anchors |
| groups with contrast | 27 to 41 of 53 to 64 | 48 to 60 of 64 |
| starts per update | T3 improve 24, T1pub repair 20, T3 repair 7, T4 improve 8, T4 repair 5 | T4 improve 24, T4 repair 16, T1pub repair 16, T1pub improve 8 |
| T4 share of the groups | 13 of 64 | 40 of 64 |
| T3 / T2pub | T3 trained by reward | T2pub and T3 as KL anchors only |
| credit, on-policy | first decision; every turn in T1pub repair, weight 1/L | first decision only |
| credit, stored | replayed tokens, 0 to 2 % of tokens | verified stored chains, every turn |
| K of pass@K | T4 improve 3, T4 repair 1, T1pub repair 4, T3 improve 4 | T4 improve 3, T4 repair 1, T1pub repair 4, T1pub improve 3 |
| KL | .05, all trained tokens in one mean | .05, one mean per family part |
| policy term | GPG on the merged copy's samples | sampler-true term (top-24 log-probs stored) |
| serving in training | merged copy, gap .17 | start + exact adapter, gap .0145 |
| time per update | 49 min | 34 min |

T4 S_40, each stage against its own start: rs1k2 +.047 (.025; .030), rs1k3 −.002 (.012; .020), imp1 −.031 (.021; .005), pkb1 +.013 (.023; .027), fcr1 +.011 (.020; .011), mpr1 −.012 (.014; .034). These are raw values from the stored pair tables (se problems; se seeds).

## (d) Signal per update, mpr1

| per update | first third | middle | last | range over updates |
|---|---|---|---|---|
| on-policy sessions | 448 | 448 | 448 | |
| rows with non-zero advantage | 361 | 360 | 375 | 334 to 418 |
| rows with \|A\| > .1 | 102 | 109 | 124 | 70 to 168 |
| groups with contrast, of 64 | 51.8 | 51.5 | 53.6 | 48 to 60 |
| mean \|A\| | .083 | .089 | .104 | .069 to .131 |
| sd of A | .133 | .139 | .168 | .112 to .199 |
| 5 % / 95 % points of A | −.19 / .25 | −.19 / .26 | −.22 / .30 | |

fcr1 for comparison: 27 to 41 groups with signal, mean \|A\| on trained rows .126 / .122 / .120. Both stages had signal in every update. mpr1 had more groups with contrast.

Training return on fixed starts (se over updates):

| cell | first third | middle | last | last − first | fitted change over 72 updates | mean \|A\|, first -> last third |
|---|---|---|---|---|---|---|
| T4 improve | .139 (.012) | .153 (.016) | .180 (.018) | +.041 (.021) | +.054 (.031) | .087 -> .111 |
| T4 repair | .229 (.008) | .233 (.011) | .243 (.010) | +.014 (.013) | +.018 (.019) | .125 -> .158 |
| T1pub repair | .072 (.003) | .071 (.003) | .072 (.003) | −.000 (.004) | −.000 (.005) | .036 -> .033 |
| T1pub improve | .031 (.011) | .030 (.011) | .029 (.009) | −.002 (.015) | −.006 (.020) | .067 -> .100 |
| progress series (all strata) | .113 | .108 | .119 | | +.006 (.012) | |

Over all on-policy sessions (fixed and stored starts), the share of T4 repair sessions with a positive return fell from .586 to .529 and its model-failure share rose from .408 to .461. T1pub repair moved the other way: .542 to .566, and .273 to .226.

## Settings rev16 inherits: did they carry the no-movement?

| setting | what the readout says |
|---|---|
| fixed-half quotas | No sign of it. 52 to 54 of 64 groups had contrast, more than in fcr1, and the fixed starts are where T4 improve rose. |
| KL .05 to merged_fcr1g17 | Not shown. The final KL (at most 1.7e-3 on-policy) is in the range of earlier stages at .05 (rs1k2 1.65e-3, t4d1p 2.3e-3, fcr1 2.2e-3), and the penalty is .6 % of the policy term. The flat KL from update 6 to about 50 fits a pull back to the start, but the gradient share of the KL term is not stored, so this is not settled. |
| lr 1e-5 | No. It is the same in every stage, and mpr1's weights moved further than fcr1's. |
| one optimizer step per update | It did not differ from fcr1 or any earlier stage. It sets how the noise accumulates: each update's gradient is .6 % to 1.6 % shared direction, and 72 such steps gave a walk of the size noise gives. |
| sampler-true term | Not shown. The term worked as built (gap .0145 against .17). It changed together with credit, cell mix and serving, so the records cannot separate its effect. |
| exact serving | No. The sampler carried the full adapter in all 72 updates (`sampler_carried_min` 1). The held-out episodes also ran with start + adapter. |

What the records do show: the update gradient has little direction in common from one update to the next, and the weights moved accordingly. Missing rows, a stalled optimizer and lost adapter weight are ruled out. The records do not say which part of the recipe would raise the shared direction.

## T1pub verify line ("n_episodes 12, n_ok 1")

Standing behaviour, not new. Every stage measurement since 12-15 has n_ok 0 or 1 of 12 and n_failed_runs 0 on T1pub. All failures are of one kind, "stored request differs from the prompt rebuilt from the state": 223 decisions in fcr1, 192 in mpr1.

Cause: verify solves every circuit again, and the fresh solve differs in printed digits, which changes the rebuilt prompt. With the stored solver results in place of the re-solve, all 24 T1pub episodes of both arms rebuild every request exactly (0 differences). No ledger or score mismatch is reported in any episode. The T1pub rows of A8 stand as they are.
