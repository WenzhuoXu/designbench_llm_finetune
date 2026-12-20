# Stage 7 (txr1): T1pub|repair cause readout, 12-20

Coordinator order 12-20 08:55. All numbers come from stored files; the operator cache was only read. The work ran as one CPU job on Orchard preempt (191883).

**Outputs**, in `R9=/project/community/wxu2/dopt_b1_9b`, folder `$R9/exr1_prep/`:
- `t1pub_repair_train.json` (md5 4fa4e553)
- `t1pub_repair_eval.json` (md5 19b57309)
- `turn_adv_tok_txr1_s20.json` (md5 649e9c7d)

**Scripts**, in this branch under `rl_newsets/rs1k/up_p8/orchard/exr1_prep/`:
- `t1pub_repair_cause.py`, `t1pub_repair_cause.sbatch`
- `turn_adv_tok.py`, reused with the existing txr1 step-20 K/S inputs

**Training-side definitions** (txr1 `rollouts_gpg`, steps 1–20):
- **Repair leaf:** a T1pub leaf whose tree root holds no raw-feasible design. The root is the trunk's `branch.at_decision`.
- **Leaf return:** computed with impl_txr1e `t1tree.leaf_return('repair')`.
- **V:** the least violation held, summed over spec lines as log1p of the negative margin.
- **Reduced:** V at the leaf's end is below V at the root, or the leaf ends feasible.
- **Spec lines:** lines violated in the root's least-violation design, compared with the leaf's least-violation design.
- Every leaf was valued. Step 17 holds two rollout passes, so it has 181 leaves.

## 1. Per step

Column key:
- **reduced**: share of leaves that reduce the violation.
- **paid**: share of leaves with G+ > 0.
- **paid & feas.**: share of paid leaves that end feasible.
- **ρ(G, ΔV)** and **ρ(G, feas.)**: Spearman correlations of G+ with the violation reduction and with feasibility.
- **G feas. / G paid-not-feas.**: mean G+ of leaves that end feasible, and of paid leaves that do not.
- **share of ΣG to feas.**: share of the cell's total G+ that goes to leaves ending feasible.

| step | leaves | feasible end | reduced | paid | paid & feas. | ρ(G, ΔV) | ρ(G, feas.) | G feas. | G paid-not-feas. | share of ΣG to feas. |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 88 | .125 | .625 | .625 | .20 | .93 | .40 | .64 | .53 | .23 |
| 2 | 96 | .229 | .771 | .771 | .30 | .95 | .46 | .79 | .50 | .40 |
| 3 | 98 | .306 | .663 | .663 | .46 | .91 | .59 | .51 | .42 | .51 |
| 4 | 96 | .260 | .750 | .750 | .35 | .90 | .60 | .67 | .39 | .48 |
| 5 | 88 | .239 | .670 | .670 | .36 | .89 | .54 | .68 | .37 | .51 |
| 6 | 96 | .156 | .583 | .583 | .27 | .93 | .62 | .90 | .32 | .51 |
| 7 | 96 | .083 | .656 | .656 | .13 | .97 | .43 | .88 | .33 | .28 |
| 8 | 96 | .177 | .635 | .635 | .28 | .96 | .31 | .46 | .55 | .24 |
| 9 | 96 | .250 | .760 | .760 | .33 | .96 | .48 | .95 | .55 | .46 |
| 10 | 96 | .198 | .781 | .781 | .25 | .95 | .33 | .42 | .39 | .27 |
| 11 | 96 | .260 | .740 | .740 | .35 | .93 | .32 | .62 | .64 | .35 |
| 12 | 96 | .167 | .740 | .740 | .23 | .85 | .20 | .43 | .60 | .17 |
| 13 | 96 | .115 | .698 | .698 | .16 | .98 | .47 | 1.14 | .39 | .37 |
| 14 | 96 | .156 | .635 | .635 | .25 | .98 | .36 | 1.08 | 1.08 | .25 |
| 15 | 96 | .281 | .833 | .833 | .34 | .82 | .55 | .59 | 2.41 | .11 |
| 16 | 96 | .271 | .740 | .740 | .37 | .92 | .57 | 1.60 | .77 | .55 |
| 17 | 181 | .177 | .768 | .768 | .23 | .92 | .29 | .87 | .91 | .22 |
| 18 | 96 | .177 | .812 | .812 | .22 | .90 | .14 | .64 | .62 | .22 |
| 19 | 96 | .385 | .812 | .812 | .47 | .54 | .62 | .59 | .30 | .64 |
| 20 | 96 | .229 | .708 | .708 | .32 | .93 | .68 | .65 | .17 | .64 |
| mean | | .212 | .73 | .73 | .29 | | | | | .37 |

**Payment tracks violation reduction, not feasibility.**
- Every leaf that reduces violation is paid, and only those. The paid share equals the reduced share at every step.
- G+ follows the size of the reduction closely (ρ .82–.98, except .54 at step 19). It follows feasibility much less (ρ .14–.68).
- A paid leaf that stays infeasible earns about as much as one that crosses feasibility. Typical G+ is .3–.6 for the first and .5–.9 for the second; at steps 8, 11, 12, 14, 15 and 17 the infeasible leaf earns as much or more.
- Leaves short of feasibility take 63% of the cell's paid return on average, and 70% of paid leaves end infeasible.

Why this happens (t1tree.leaf_return):
- The crossing bonus is w(c_feas)·(0.5·V_before + 0.5) + w_f·(q − 0.5).
- Each reduction step pays w(c)·0.5·ΔV, where ΔV is summed log1p over the spec lines.
- So a large log-reduction on a badly violated line pays as much as reaching feasibility.

There is no trend over steps: the feasible-end share is .20 over steps 1–10 and .22 over steps 11–20.

### Return part vs validity/length term in |A|

Only `rollout_cache/gpg_step20.pt` still exists. It is read with the stage's estimator and the K and S before the update, with tokens counted by response_mask. The "return part" columns rerun the same estimator with the per-row u term set to 0.

| cell, step 20 | rows | tokens with A ≠ 0 | tokens with return part ≠ 0 | mean \|A\| | mean \|A\|, return part only |
|---|---|---|---|---|---|
| T1pub\|repair | 435 | .905 | .407 | .0317 | .0160 |
| T1pub\|improve (for scale) | 693 | .975 | .906 | .0256 | .0236 |

In the repair cell, the return part is about half of |A|, and it reaches only 41% of tokens. Steps 1–19: not measured, because their caches are gone.

## 2. Move kinds of leaves that reach feasibility vs leaves that do not

Pooled over steps 1–20: 1,991 leaves. "M" means a call changed a key containing `_M_`.

| leaf group | leaves | calls changing M | SET_CC | SET_M | SET_W | SET_BIAS | SET_L | SET_RZ | violated lines at root per leaf | Ts violated at root |
|---|---|---|---|---|---|---|---|---|---|---|
| ends feasible | 420 | .22 | .41 | .21 | .16 | .12 | .10 | .001 | 2.16 | .70 |
| reduces, not feasible | 1,017 | .42 | .23 | .31 | .23 | .09 | .09 | .04 | 3.22 | .90 |
| no reduction | 554 | .40 | .22 | .26 | .22 | .08 | .12 | .09 | 2.85 | .93 |

The verb columns are shares of each group's verbs.

**Which lines get fixed.** In leaves that reduce violation but stay infeasible, the share of root-violated lines fixed by the leaf's end is:
- PM_min .81, CMRR .73, PM_max .71, PSRR_pos .64, PSRR_neg .61, gain .60, vos_abs .47
- **Ts .19** (169 of 913)

Ts is still violated at the end of 75% of these leaves (766 of 1,017). Leaves that end feasible fixed every root line by construction. Their typical root had 2.2 violated lines, against 3.2 for the reduced-only group, so they started from easier roots.

**How the groups differ.** Leaves reaching feasibility mostly move compensation and bias: SET_CC is 41% of their verbs, SET_BIAS 12%, and 22% of their calls change M. Leaves that stay infeasible change device multiplicity and width much more: 42% of calls change M, SET_M 31%, SET_W 23%. They also use SET_RZ, which feasible leaves almost never do.

## 3. Held-out T1pub before feasibility (4 circuits × 3 seeds)

### First raw-feasible call

The first-feasible calls agree with the pair3 tables' last column.

| circuit | txr1g19 s0/s1/s2 | pkb1g18 | cs3 |
|---|---|---|---|
| Fan_SMC | 4 / 8 / 19 | 9 / 4 / 15 | 14 / never / 18 |
| Peng_ACBC | never / 19 / 14 | 19 / 15 / 19 | 19 / 13 / 8 |
| Peng_IAC | 7 / 12 / 10 | 4 / 9 / 18 | 9 / 11 / 11 |
| Sau_CFCC | never / never / never | 25 / never / never | never / never / 35 |
| never feasible | 4 of 12 | 2 of 12 | 3 of 12 |
| mean first call (feasible episodes) | 11.6 (8 episodes) | 13.7 (10) | 15.3 (9) |

### Lines that stay violated longest

Measured in the least-violation design held, up to the first feasible call or call 40.

| line | txr1g19: calls violated / mean last call violated | pkb1g18 | cs3 |
|---|---|---|---|
| PM_max (Sau_CFCC only, 3 episodes) | 90 / 31.7 | 87 / 33.3 | 98 / 38.0 |
| Ts | 203 / 21.9 | 137 / 15.6 | 155 / 15.1 |
| vos_abs | 177 / 14.6 | 167 / 13.2 | 187 / 15.1 |
| PSRR_pos | 139 / 15.6 | 128 / 13.8 | 124 / 13.1 |
| CMRR | 120 / 13.4 | 109 / 11.3 | 114 / 12.9 |
| PSRR_neg | 117 / 12.9 | 67 / 7.6 | 58 / 5.6 |
| PM_min | 36 / 4.9 | 40 / 6.1 | 45 / 5.4 |
| gain | 22 / 2.4 | 27 / 2.0 | 22 / 1.4 |

**Did txr1 or pkb1g18 change this vs cs3?** Not in any way 12 episodes per arm can show:
- txr1 reaches feasibility in fewer calls when it gets there (11.6 vs 15.3). But it never gets there more often (4 vs 3), including all three Sau_CFCC seeds.
- Ts and PSRR_neg stay violated longer under txr1 (Ts 203 calls vs 155 for cs3; last violated near call 22 vs 15).
- The ordering of lines is the same in all three arms: PM_max on Sau_CFCC and Ts last, gain and PM_min first.

## 4. Which design element the evidence points to

| element | finding | confidence |
|---|---|---|
| **Signal content (return definition)** | Every violation reduction is paid, in proportion to the summed log violation (ρ ≈ .9). The crossing bonus is no larger than a big partial reduction, so 63% of paid return goes to leaves that stay infeasible, mostly with Ts still violated. | High; direct, all 20 steps |
| **Move / line** | Feasible leaves move compensation and bias (SET_CC, SET_BIAS). Partial leaves move multiplicity and width (SET_M, SET_W, RZ) and rarely fix Ts (.19). Ts is also the long-violated line held-out. | High as description. Medium as cause: feasible leaves also started from easier roots (2.2 vs 3.2 lines). |
| **Draw (root difficulty)** | Roots with more violated lines, and Ts at 90%, end infeasible more often. Whether the draw limits learning cannot be told apart from the move effect with these files. | Not measured |
| **Signal size** | At step 20 the return part is half of repair-cell \|A\| and reaches 41% of tokens. | Measured at step 20 only. Steps 1–19 not measured. |
| **Held-out link** | Before feasibility, txr1 and pkb1g18 show no detectable change vs cs3. That this follows from the return definition is an inference. | Inferred; not measured |

## Conclusions

The repair cell's feasible-end share stays near .21 with no trend because the repair return pays violation reduction, not feasibility. Payment equals "violation reduced" at every step, tracks the size of the log-violation reduction at ρ ≈ .9, and gives a leaf that stays infeasible about the same G+ as one that crosses. As a result, 63% of the cell's paid return and 70% of its paid leaves go to leaves that end infeasible.

The leaves that reach feasibility differ in kind. They move compensation and bias, start with fewer violated lines, and fix Ts. The partial leaves change multiplicity and width and leave Ts violated in 75% of cases. Ts is also among the lines that stay violated longest on held-out circuits, where neither txr1 nor pkb1g18 shortens the path to the first feasible design relative to cs3.

The evidence points first to the signal content (a return that does not single out the crossing), with the move/line pattern as its visible consequence. At step 20, the only update still on disk, the signal is also diluted to half of |A| by the validity/length term. Whether the start draw limits the cell, and the causal link to the held-out result, are not measured.
