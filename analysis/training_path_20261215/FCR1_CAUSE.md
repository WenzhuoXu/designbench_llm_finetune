# Stage 9 (fcr1): cause readout, 12-21

Coordinator order of 12-21. The readout uses stored files only, on CPU (`srun --overlap` in chain job 191424). It made no new runs. Scope is method and data only.

**Sources.** `R9=/project/community/wxu2/dopt_b1_9b`. Training records are in `$R9/fcr1`:
- `logs/train_gpg.log`: per-update metrics.
- `rollouts_gpg/step*/{*.jsonl, defer/*.json}`: 9,671 sessions, steps 1–18.
- `fin_cache_t3/`: 2,101 fin_t3f finishes.
- `adv_scale.json` and `progress.jsonl`.

Held-out episodes (seeds 0–2) are in two places:
- fcr1g17: `$R9/fcr1_eval/meas/runs/sft/episodes_{T3,T1pub}/fcr1_qwen35_9b_g17/`.
- pkb1g18: `$R9/pkb1_eval/meas/runs/sft/episodes_{T3,T1pub}/pkb1_qwen35_9b_g18/`.

T3 reference levels come from `$R9/rs1_prep/heldout/T3.jsonl`, field `witnesses_private.better`. That is the best-known design: "stored designs + finisher, no search".

Outputs and scripts are in `$R9/fcr1_cause/`, with `MD5SUMS`. The scripts are also in this branch under `rl_newsets/rs1k/up_p8/orchard/fcr1_prep/` (`fcr1_cause.py`, `fcr1_cause_t1.py`).

**Counting conventions**
- T3|improve windows are recomputed from the session logs with `t3val.class_key`:
  - the window is the session's last `n_dec` decisions;
  - root is the first window decision's node;
  - C_0 is the class of the incumbent before the window.
- "Return" means G+ + D, the trained return term.
- In the tables, se is over sessions or over groups. For held-out results, se is over problems, after averaging the three seeds.

## 1. T3|improve: crossing a class was booked as a loss

**What happened in training (steps 1–18).**
- 3,633 T3|improve sessions; the gate C(root) ≠ C_0 opened in 1,463 (40%).
- Gate-open sessions returned −.209 (se .015). Sessions that stayed in class returned −.012 (se .003).
- Within the same group (362 groups that hold both kinds), gate-open minus stay was −.083 (se .016).
- The gate payment existed but was small: G+ > 0 in 386 gate-open sessions, at .082 per paid session.
- The penalty was large: D < 0 in 264 gate-open sessions, at −1.27 per penalised session over all 287 with D < 0.
- In those 287 sessions the trained return was about 15× larger as a penalty than as a payment.

**Neither the share nor the payoff moved across the run:**

| steps | sessions | gate share | G+ > 0 among gate-open | return, gate-open | return, stayed |
|---|---|---|---|---|---|
| 1–6 | 1,329 | .394 | .266 | −.221 | −.010 |
| 7–12 | 1,152 | .411 | .249 | −.191 | −.018 |
| 13–18 | 1,152 | .405 | .277 | −.213 | −.011 |

**The penalised sessions were real raw improvements.**
- Every one of the 287 sessions with D < 0 ended on an incumbent in a new class.
- 284 of the 287 ended with a raw mass below the start's raw mass (raw_end / raw_0 = .967, se .002).
- Over all 630 sessions that ended in a new class on the lineage, 627 lowered raw mass, and 287 of these were booked D < 0.

**Cause: the two classes are valued on different footings.**
- The start class gets B_0 = −min(raw(d_0), m_op(C_0)) / s_P.
- A new class gets only B(C) = −m_op(C) / s_P. Its raw mass is "never valued by raw" (`pkval.fcr1_t3_value`).
- m_op is fin_t3f's format-written mass. When the rounded design is infeasible, `to_format` resizes members by their stress ratio and then scales all radii uniformly.
- Over the 2,101 cached finishes:
  - the format-written mass averages 1.89× (se .03) of the finisher's own continuous end point;
  - it is more than 2% above that end point in 1,047 finishes;
  - it is more than 1.5× the design's raw mass in 738 finishes.
- For sessions ending in a new class, m_op / raw_end = 1.68 (se .04).
- The start class is shielded from this inflation by the min with raw. In 39% of starts, m0 > raw0, and raw0 is what counted. A new class is not shielded.

**Implication for stage 10 (method).** Both sides of the T3 class comparison must be valued on the same footing. Either both use min(raw, finish), or both use the same finish without the write-out inflation. Under fcr1's mixed footing, 284 raw improvements into new classes were trained as losses. This is the direction the owner's goal needs ("feasible point in the global optimum's convex cone"; 12-16: pay topology moves boldly).

## 2. How much signal reached the updates, by cell (steps 1–18)

| cell | groups | zero-contrast groups | sessions | rows generated | trained rows in kept groups | adv_mult = ref / S (mean, range) | starts from replay |
|---|---|---|---|---|---|---|---|
| T3\|improve | 456 | 205 (45%) | 3,633 | 10,877 | 2,003 (first row only) | .61 (.31–1.00) | 6 of 18 a step from step 3 (4 at step 2) |
| T1pub\|repair | 380 | 128 (34%) | 2,962 | 13,635 | 8,156 (every row, weight 1/L) | 4.62 (3.34–6.40) | 5 of 15 a step from step 2 |
| T3\|repair | 137 | 31 (23%) | 1,080 | 1,943 | 844 | .88 (.76–1.00) | — |
| T4\|improve | 152 | 20 (13%) | 1,216 | 3,705 | 1,056 | 1.58 (1.00–2.71) | — |
| T4\|repair | 100 | 26 (26%) | 780 | 1,250 | 592 | 1.01 (.92–1.23) | — |

Notes on the table:
- "Trained rows in kept groups" counts the rows the advantage rule trains, in groups with return contrast. The trainer's `rows_trained` (~626 an update) also drops physically invalid rows.
- E_c injected 8–21 rows an update, about 2% of trained rows.

**T3|improve has the largest zero-contrast share (45%).** Sixty percent of its sessions do not open the gate, and all but 23 of those return 0.

**Its scale is the smallest.**
- In updates 1–2, S_T3|improve was 2.17, then 2.03 (`LOG.txt`), against S_T1pub|repair .146, then .124.
- The final `adv_scale.json` S values are .86 and .20.
- S is the cell's p95–p5 spread of A_ret. Section 1's D tail (−1.27 a penalised session) sets that spread.
- So the crossing payment (.082 a paid session) entered the early updates at about 1/3 of its value, and later at par with the median cell.

**Effect on held-in progress.** T3's by-family progress in `progress.jsonl` stayed between −.19 and +.07 over 18 batches, and the flat-progress rule stopped the run.

**Cause:** the D outliers of section 1 set both the sign and the scale of T3|improve's return contrast.

**Implication for stage 10 (method).** With section 1's valuation fixed, T3|improve's per-cell scale is no longer set by mis-booked losses. The cell then needs no other change to carry its crossing payment.

## 3. Held-out T3: fcr1 made fewer class moves after feasibility, and both arms stop far from the best-known level

| per episode (30 per arm) | fcr1g17 | pkb1g18 | fcr1 − pkb1g18 (se over problems) |
|---|---|---|---|
| proposals into a new class after first feasibility | 6.63 (se .81) | 8.17 (.63) | −1.53 (1.38) |
| … of them raw-feasible | 1.27 (.30) | 1.33 (.28) | −.07 (.51) |
| incumbent class changes | 1.70 (.33) | 1.93 (.27) | −.23 (.59) |
| episodes with an incumbent class change | 20 / 30 | 25 / 30 | |
| end mass / best-known level | 1.56 (.05) | 1.58 (.05) | end-mass ratio −0.8% (2.0%) |

- **Episode ends sit far from the reference.**
  - No episode of either arm ends at or below the best-known level, or in its class.
  - Every episode ends below the "ordinary" witness (fcr1 .79×, pkb1g18 .80×).
- **How the best-known designs differ from d_0.**
  - Members: 0–28% fewer (median 15%).
  - Materials: 10–73% Ti6Al4V, plus S355 on three problems.
  - Joint offsets: 12–20 moved joints.
- **Where episode ends stay.**
  - Most keep d_0's member count.
  - Non-aluminium share: median .06 for fcr1 (max .23) and .09 for pkb1g18 (max .31).
  - Offsets: 0–20 moved joints.
- **fcr1 change.** It ends in d_0's class in 5 episodes, against 2 for pkb1g18.
- **Per-problem detail** is in `C_t3_summary.json`. One example: T3_cantilever_0244, fcr1 1.11–1.13× against pkb1g18 1.17–1.57×.

**Cause:** the trained direction of section 1. Crossing was paid −.083 relative to staying, within groups, so the policy did not move toward class changes after feasibility.

**Implication for stage 10 (data).** The gap to the reachable level is a region gap (fewer members, mixed materials, moved joints), not a radius-tuning gap. Both arms end about 1.57× above that level. Stage 10's T3|improve sessions therefore have to reach states off d_0's member set and materials, and they have to be paid for it under section 1's corrected valuation. In fcr1 such sessions were penalised, so the policy did not move there.

## 4. T1pub|repair: the held-out deficit is seed-level, and training did not change repair

**Training.**
- The crossing share per update ranged .26–.53 over steps 1–18, with no trend (mean .44).
- The BUNDLE share ranged .56–.74, also with no trend; the mean bundle size was 2.7–3.8 verbs.
- Neither moved under the ×4.6 scale and all-turn training.

**Held-out verb mix is the same for both arms:**

| verb | fcr1g17 (476 decisions) | pkb1g18 (470 decisions) |
|---|---|---|
| BUNDLE | .54 | .54 |
| SET_CC | .21 | .20 |
| SET_M | .08 | .11 |
| SET_BIAS | .08 | .09 |
| SET_W | .06 | .03 |

**The three named episodes** (calls with the spec violated, out of 40):

| episode | fcr1: first feasible; specs held violated | pkb1g18, same seed |
|---|---|---|
| Sau_CFCC s0 | never feasible. Ts 40/40 (value 199.8 µs = no settling, limit 1 µs), vos_abs 40/40, PSRR_pos 28, PM_min 20. Verbs: BUNDLE 28, SET_CC 7, SET_BIAS 1 | feasible at call 25. Ts 11, vos_abs 13. Verbs: BUNDLE 19, SET_CC 12, SET_BIAS 3 |
| Fan_SMC s0 | call 37. Ts 36, PM_min 17. Verbs: BUNDLE 28, SET_CC 6, SET_BIAS 2 | call 9. Ts 29 (on later designs). Verbs: BUNDLE 13, SET_CC 11, SET_BIAS 10 |
| Peng_ACBC s2 | call 32. Ts 37, vos_abs 24 | call 19. Ts 30, vos_abs 15 |

**Sau_CFCC is hard for both arms.** pkb1g18 is never feasible on s1 and s2, and fcr1 on none of s0–s2.

**Seed variation.** The T1pub d −.080 has se .037 over problems and .082 over seeds. The seed se equals the effect, and it comes from these single-seed episodes.

**Did training rows for these violation patterns exist?**
- The circuits did not: the held-out circuits (Fan, Peng, Sau) are not in the training pool. The pool holds 9 circuits: Leung ×4, Ramos, Alfio, HoiLee, Qu2017 and Yan.
- The patterns did. Among training windows, Ts was the most common violated spec: 2,353 windows, 37% crossed, Ts fixed at some point in 52%.
- vos_abs: 917 windows, 34% crossed. PSRR_pos: 805 windows, 27% crossed. PM_min: 960 windows, 50% crossed.

**Cause:** fcr1's T1pub|repair arrangement trained no change in repair behaviour: crossing share and verb mix were flat for 17 updates. The held-out difference is the seed-level outcome of three episodes stuck on the no-settling Ts plus vos_abs pattern.

**Implication for stage 10 (method).** Crossing-only pay at ×4.6 with all-turn training is not a source of T1pub gain. It moved nothing in 17 updates, even though rows with the same violation patterns were present in volume.
