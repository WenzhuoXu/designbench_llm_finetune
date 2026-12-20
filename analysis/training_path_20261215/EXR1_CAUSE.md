# Stage 8 (exr1): cause readout, 12-20

Coordinator order 12-20 08:35. Built from stored files only; CPU jobs on Orchard preempt (191869, 191878). Scope is method and data only.

**Sources.** `R9=/project/community/wxu2/dopt_b1_9b`; outputs are in `$R9/exr1_prep/`:
- `exr1_cause_train_b.json`: training trees, steps 2–19, md5 2f968d5f.
- `exr1_cause_eval.json`: held-out T3, md5 62d30b2f.
- `turn_adv_tok_s19.json`: step-19 advantages from the rollout cache, md5 11acb41d.
- `exr1_cause_summary.txt`: the tables below, md5 3a3a14bc.

The scripts are in this branch under `rl_newsets/rs1k/up_p8/orchard/exr1_prep/`: `exr1_cause_readout.py`, `turn_adv_tok.py`, `exr1_cause_summary.py`, `exr1_cause*.sbatch`.

**How the readout worked.**
- It used impl_exr1b's tree code (`t1tree.leaf_return`). The finish caches (`exr1/fin_cache_t3`, `exr1/t2cd_cache_b`) were read only.
- The tree root is the trunk's `branch.at_decision`.
- Step 2 uses only the files written after the exr1b resume.
- T3|improve has 24 trees per step, 192 leaves; T2pub|improve has 19–20 trees, 152–160 leaves. Every leaf was valued.
- "Raw gain" means the leaf's final raw incumbent is strictly better than the root's.
- s = s_P from `s_table_exr1.json`.
- For a raw-gain leaf, the finish gain is (F_end − F0)/s, sign-adjusted so that better is positive. F is min(raw, operator finish): fin_t3f for T3, fin_t2cd for T2pub.

## 1. Training trees, improve cells, steps 2–19

### 1a–1c. Per step

Column meanings:
- **raw gain**: share of leaves whose final raw incumbent beats the start.
- **paid**: share of leaves with G+ > 0.
- **G+/leaf**: mean G+ over valued leaves. **G+/paid**: mean G+ over paid leaves.
- **D/leaf**: mean D.
- **raw→paid**: share of raw-gain leaves that were paid.
- **op>start**: share of raw-gain leaves where the operator's finish of the start beats the start's raw value.
- **ρ**: Spearman correlation between raw gain and finish gain over raw-gain leaves.
- **tok contr.**: share of think tokens in trees whose return part has contrast, meaning G+ or D is not equal across the valued leaves.

**T3|improve**

| step | raw gain | paid | G+/leaf | G+/paid | D/leaf | raw→paid | op>start | ρ | tok contr. |
|---|---|---|---|---|---|---|---|---|---|
| 2 | .844 | .281 | .0089 | .032 | −.0039 | .33 | .75 | −.18 | .65 |
| 3 | .828 | .464 | .0215 | .046 | −.0115 | .56 | .59 | .16 | .77 |
| 4 | .750 | .365 | .0179 | .049 | −.0025 | .49 | .58 | .13 | .79 |
| 5 | .865 | .401 | .0199 | .050 | −.0083 | .46 | .61 | .26 | .90 |
| 6 | .760 | .385 | .0201 | .052 | −.0038 | .51 | .62 | .32 | .84 |
| 7 | .802 | .370 | .0367 | .099 | −.0004 | .46 | .67 | .32 | .69 |
| 8 | .849 | .328 | .0288 | .088 | −.0032 | .39 | .65 | .37 | .61 |
| 9 | .799 | .690 | .0214 | .031 | .0000 | .86 | .18 | .64 | .88 |
| 10 | .766 | .495 | .0300 | .061 | −.0013 | .65 | .54 | .58 | .86 |
| 11 | .760 | .432 | .0505 | .117 | −.0005 | .57 | .65 | .54 | .64 |
| 12 | .755 | .318 | .0190 | .060 | −.0054 | .42 | .72 | .07 | .79 |
| 13 | .786 | .526 | .0341 | .065 | −.0004 | .67 | .38 | .12 | .79 |
| 14 | .708 | .458 | .0259 | .057 | −.0026 | .65 | .43 | .11 | .80 |
| 15 | .854 | .578 | .0570 | .099 | .0000 | .68 | .38 | .43 | .84 |
| 16 | .849 | .453 | .0153 | .034 | −.0032 | .53 | .60 | .17 | .84 |
| 17 | .807 | .422 | .0229 | .054 | −.0034 | .52 | .59 | .23 | .83 |
| 18 | .818 | .422 | .0245 | .058 | −.0074 | .52 | .62 | .18 | .81 |
| 19 | .818 | .500 | .0348 | .070 | −.0010 | .61 | .60 | .33 | .80 |

**T2pub|improve**

| step | raw gain | paid | G+/leaf | G+/paid | D/leaf | raw→paid | op>start | ρ | tok contr. |
|---|---|---|---|---|---|---|---|---|---|
| 2 | .783 | .316 | .0027 | .009 | −.0060 | .40 | 1.0 | .26 | .90 |
| 3 | .863 | .406 | .0066 | .016 | −.0076 | .47 | 1.0 | −.05 | 1.0 |
| 4 | .831 | .344 | .0082 | .024 | −.0057 | .41 | 1.0 | .05 | 1.0 |
| 5 | .844 | .350 | .0043 | .012 | −.0054 | .42 | 1.0 | .18 | 1.0 |
| 6 | .838 | .306 | .0064 | .021 | −.0086 | .37 | .96 | .13 | 1.0 |
| 7 | .763 | .362 | .0054 | .015 | −.0040 | .47 | 1.0 | .10 | 1.0 |
| 8 | .869 | .463 | .0051 | .011 | −.0046 | .53 | 1.0 | .41 | .96 |
| 9 | .887 | .369 | .0147 | .040 | −.0090 | .42 | 1.0 | .01 | .95 |
| 10 | .869 | .406 | .0032 | .008 | −.0034 | .47 | 1.0 | .14 | 1.0 |
| 11 | .887 | .438 | .0073 | .017 | −.0065 | .49 | 1.0 | .01 | 1.0 |
| 12 | .875 | .588 | .0079 | .013 | −.0031 | .67 | 1.0 | .18 | 1.0 |
| 13 | .831 | .287 | .0040 | .014 | −.0067 | .35 | 1.0 | −.11 | 1.0 |
| 14 | .825 | .312 | .0039 | .012 | −.0082 | .38 | 1.0 | .06 | 1.0 |
| 15 | .794 | .331 | .0045 | .014 | −.0060 | .42 | 1.0 | .07 | 1.0 |
| 16 | .855 | .349 | .0066 | .019 | −.0077 | .41 | 1.0 | .09 | .94 |
| 17 | .838 | .512 | .0056 | .011 | −.0036 | .61 | 1.0 | .01 | 1.0 |
| 18 | .831 | .388 | .0056 | .015 | −.0058 | .47 | 1.0 | .29 | 1.0 |
| 19 | .862 | .322 | .0055 | .017 | −.0063 | .37 | 1.0 | .16 | 1.0 |

**No trend across steps.** On T3, the raw-gain share averages .81 over steps 2–10 and .80 over steps 11–19. The paid share averages .42 and .46. T2pub is flat at about .84 raw gain and .38 paid.

### Advantage at step 19, exact from `rollout_cache/gpg_step19.pt`

This uses the stage's estimator with K and S before the update. Tokens are counted by response_mask. The "return part only" columns rerun the same estimator with the per-row validity/length term u set to 0.

| cell | rows | tokens with A ≠ 0 | tokens with return part ≠ 0 | mean \|A\| | mean \|A\|, return part only |
|---|---|---|---|---|---|
| T3\|improve | 433 | .884 | .487 | .0178 | .0037 |
| T2pub\|improve | 336 | .990 | .920 | .0110 | .0047 |
| T4\|improve (flat, for scale) | 196 | .354 | .230 | .0237 | .0214 |

**What the code does** (adv.py `dopt_txr1_advantages`, lines 552–557):
- In tree cells, the return part is multiplied by w_leaf = 1/6 on leaf rows and w_trunk = 1/3 on trunk rows. The u − b^u term is added at full size.
- S for T3|improve (.101) and T2pub (.066) is below the median reference (.53). The divisor is therefore 1 and these cells get no amplification.

So on T3|improve rows, the return part is about a fifth of the mean |A|, and the rest comes from the length/validity term. On T4, the return part is 90% of |A|.

### 1d. Moves of paid and unpaid leaves (pooled over steps 2–19)

The leaf's own calls are classified by the verbs they contain: has topology (INSTALL_/REMOVE_MEMBER), has geometry (MOVE_JOINT), has material, or sizing only.

| T3 leaves | calls | sizing only | has geometry | has material | has topology | verb share: SET_RADIUS / MOVE_JOINT |
|---|---|---|---|---|---|---|
| paid | 5,875 | .773 | .097 | .091 | .039 | .71 / .21 |
| raw gain, unpaid | 4,945 | .826 | .092 | .063 | .019 | .79 / .14 |
| no raw gain | 2,566 | .670 | .199 | .094 | .037 | .53 / .38 |

**T3:** paid and unpaid raw-gain leaves are nearly the same in kind. Both are about 80% sizing-only calls, and region/topology calls are 4–10% of either. Geometry concentrates in the leaves that produced no raw gain within their 2 turns: 20% of their calls, with MOVE_JOINT at 38% of their verbs.

**T2pub:** every verb is a shape parameter, so the region/sizing split does not apply. The verb shares are close across groups:

| T2pub leaves | MOVE_CP | SET_CAMBER | SCALE_THICKNESS | SET_WEIGHT |
|---|---|---|---|---|
| paid | .61 | .14 | .10 | .10 |
| raw gain, unpaid | .68 | .14 | .07 | .08 |
| no raw gain | .54 | .18 | .08 | .12 |

### 1e. Operator against move (raw-gain leaves, pooled)

| | T3 | T2pub |
|---|---|---|
| raw-gain leaves | 2,762 | 2,397 |
| paid | 1,509 (.55) | 1,085 (.45) |
| finish gain exactly 0 (start and end finish to the same objective) | 1,108 (.40) | 163 (.07) |
| operator's finish of the start beats its raw value | .18–.75 by step, median .60 | .96–1.0 |
| Spearman ρ(raw gain, finish gain) | .26 | .10 |
| median raw gain, paid vs unpaid | .029 vs .026 | .027 vs .020 |

G+ is paid only when the operator's finish of the end design beats its finish of the start (t1tree.py:593–611). The model's raw gain is a gate on that payment, not its measure.

- **T3:** 40% of raw gains finish to exactly the start's finished objective, so they are unpaid. Paid and unpaid raw gains have nearly the same size.
- **T2pub:** fin_t2cd improves every start. The finish gain is unrelated to the raw gain (ρ .10), and its median is ≤ 0 at most steps.

The paid signal mostly measures which basin the operator finishes in, and only weakly the size of the model's own improvement.

## 2. Held-out T3 after feasibility, exr1g18 vs pkb1g18

The episodes are the 10 held-out problems × 3 seeds per arm (paths in `pair3_exr1_vs_pkb1g18_T3.md`). Every one of the 60 episodes reached feasibility. Shares are of each arm's post-feasible calls.

| | exr1g18 | pkb1g18 |
|---|---|---|
| calls after first feasible, mean | 37.2 | 37.3 |
| share of those calls that are feasible | .348 | .343 |
| share of calls that raise the incumbent | .309 | .306 |
| raises per episode | 11.5 | 11.4 |
| mean raise size (/s_P) | .0178 | .0187 |
| call of last raise, mean | 37.0 | 38.0 |
| calls after last raise | 3.0 | 2.0 |
| gain from first feasible to final (/s_P) | .205 | .213 |
| call mix: sizing only / geometry / material / topology | .81 / .10 / .06 / .04 | .79 / .11 / .08 / .03 |
| raise rate: sizing only / geometry / material / topology | .357 / .019 / .106 / .357 | .362 / .009 / .143 / .286 |
| verbs: SET_RADIUS / MOVE_JOINT / REMOVE / SET_MATERIAL / INSTALL | 5,490 / 1,414 / 207 / 197 / 130 | 5,857 / 1,528 / 156 / 290 / 78 |

**Post-feasibility behaviour did not change.** Every row matches within noise.

**Who raises the incumbent.** In both arms, the raising calls are sizing-only (321 of 345 for exr1g18, 321 of 342 for pkb1g18). Geometry calls almost never raise it: 2 of 108 and 1 of 118. exr1 makes slightly more topology calls (42 vs 28) and less material (66 vs 84). These counts are small.

**Where it stalls.** The incumbent does not stall before the budget ends. Raises continue in small sizing steps of about 1.8% of s_P each, with the last one near call 37 of 40.

## 3. Which design element the evidence points to

| element | finding | confidence |
|---|---|---|
| **Signal content (operator)** | Payment depends on the finish operator's basin: T3 ρ .26 with 40% of raw gains finishing to the same objective; T2pub ρ .10. Paid and unpaid leaves barely differ in move kind or raw-gain size. | High for training (direct from all 18 steps) |
| **Signal size** | On T3 rows the return part is about 1/5 of the update magnitude: w_leaf 1/6 and w_trunk 1/3, no S amplification, and the length/validity term u dominates. | High at step 19 (exact). Steps 2–18: their caches are gone, so the u term is not measured; tree contrast is shown in the table. |
| **Draw** | Not the limit. The model raw-improves in about 80% of leaves within 2 turns, and 60–100% of tree tokens carry return contrast. | Medium. Whether training start states match held-out post-feasible states is not measured. |
| **Held-out link** | The held-out move mix and incumbent path are unchanged. That the two training elements above caused this null is an inference. | Inferred; not measured |

## Conclusions

exr1's T3 and T2pub training trees did not lack signal or variety: about 80% of leaves raw-improved, and most tree tokens carried return contrast. But which leaves were paid was decided mainly by whether the finish operator (fin_t3f, fin_t2cd) landed the end design in a better basin than the start. Raw gain and finish gain correlate at only ρ .26 on T3 and .10 on T2pub, and 40% of T3 raw gains finished to exactly the start's objective. Paid and unpaid leaves made the same kinds of moves: about 80% sizing-only on T3, with geometry and topology at 4–10% in both groups. So the gradient carried almost no information separating good moves from bad ones in kind.

The return part was also small next to the per-row length/validity term. At step 19 it was about 1/5 of the mean |A| on T3|improve, because of the 1/6 and 1/3 tree weights and no scale amplification.

The held-out post-feasibility behaviour is unchanged against pkb1g18 on every measured line: move mix, raise rate .309 vs .306, raise size, last raise near call 37, gain .205 vs .213. That is consistent with an update carrying little move-specific signal.

The evidence points first to the signal content (operator-defined payment) and second to its size; the draw is not implicated. The causal link from these training properties to the held-out null is inferred, not measured.
