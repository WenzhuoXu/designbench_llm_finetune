# Stage 10 (cbr1): cause readout, 12-21

Coordinator order of 12-21. The readout uses stored files only, on CPU (`srun --overlap` in chain job 191888). It made no new runs. Scope is method and data only.

**Held-out readings** (cbr1g7 against fcr1g17, from `dopt_b1_9b/cbr1_eval/tables`; brackets give se over problems; se over seeds):
- T3 (b): +.007 (.011; .003).
- T2pub: −.055 (.025; .019).
- T4: −.029 (.021; .024).
- T1pub: +.028 (.043; .048).

The run stopped by the think rule: progress.jsonl has 8 batches; the trainer log has update metrics for steps 1–7.

**Sources.** `R9=/project/community/wxu2/dopt_b1_9b`. Training records are in `$R9/cbr1`:
- `logs/train_gpg.log`.
- `rollouts_gpg/step*/{*.jsonl, defer/*.json}`: 4,220 sessions, of which 1,622 are T3|improve.
- `adv_scale.json`, `progress.jsonl`, `LOG.txt`.

Start origins come from two files:
- `pool_pkb1/pool.jsonl` (fixed pool).
- `cbr1_prep/arch_seed/arch_seed.jsonl` (seeded archive).

Any other prefix is an archive entry the run made itself. Held-out episodes (seeds 0–2) are in:
- `$R9/cbr1_eval/meas/runs/sft/episodes_*/cbr1_qwen35_9b_g7/`.
- `$R9/fcr1_eval/meas/runs/sft/episodes_*/fcr1_qwen35_9b_g17/`.

Outputs and scripts are in `$R9/cbr1_cause/` (`out/`, `MD5SUMS`). The scripts are also in this branch under `rl_newsets/rs1k/up_p8/orchard/cbr1_prep/` (`cbr1_cause.py`, `cbr1_cause2.py`, `cbr1_cause3.py`).

**How the advantages were recomputed.** The per-row advantages come from impl_cbr1's own `adv.dopt_fcr1_advantages`:
- run on each update's stored rows;
- with the logged S = `adv_ref / adv_mult`, K_T3|improve = 4, and all-turn training on T3|improve.

The recomputed per-cell ranges match the logged ones. At update 1 they were T3|improve .0171 and T1pub|repair .396 in both. Replay rows and injected E_c rows are not in the stored sessions; they are 8–21 rows an update.

## 1. T3 (b): the revaluation took effect, but the paid crossings are small moves

### 1.1 What the revaluation fixed

- **D < 0** now occurs in 23 of 1,622 T3|improve sessions, at −.002 each. In fcr1 it was 287 of 3,633, at −1.27 each. The mis-booked losses of FCR1_CAUSE §1 are gone.
- **Crossings are paid.** G+ > 0 in 289 sessions (17.8%), and the gate opened in 44% of sessions.

### 1.2 What is paid is small

- **G+ in units of s_P, among paid sessions:** q25 .003, median .015, q75 .049, q90 .087, max .27.
  - 123 of the 289 are below .01.
  - 71 are at or above .05: 4.4% of all sessions.
- **No trend across the run.** Per batch:
  - mean G+ ranged .0025–.0107;
  - gate share ranged .37–.51;
  - G+ > 0 in 22–47 of 192 sessions.
- **Zero-contrast groups:** 97 of 211 (46%); fcr1 had 45%.

**What the paid sessions changed.** These are new-class designs on the lineage, compared with the start incumbent:

| | material swap | joint offset | member set | combinations |
|---|---|---|---|---|
| paid sessions | 303 (152 feasible) | 227 (123) | 52 (34) | 20 |
| unpaid sessions | 209 | 247 | 99 | 18 |

- Member-set changes are 9% of the paid moves.
- The best-known designs have 0–28% fewer members than d_0 and 10–73% Ti (FCR1_CAUSE §3).

**Window shape.**
- 1,026 of 1,622 windows (63%) stop at L = 1, where j = 0 stayed in C_0. Their j = 0 advantage is −.03 to −.08 per update: this is the baseline side.
- Windows that stop at L = 2–3 crossed and found a lighter new class. Their advantage is +.01 to +.84: this is the paid side.
- The 466 windows that ran to L = 4 average −.05 to +.03.

### 1.3 What the archive starts contributed

| origin | sessions | groups | G+ > 0 | mean G+ | G+ ≥ .05 | D < 0 | zero-contrast groups | share of T3's update weight* |
|---|---|---|---|---|---|---|---|---|
| fixed pool | 1,039 | 136 | 157 (15%) | .0046 | 30 | 2 | 66 | .69 |
| seeded archive | 505 | 64 | 104 (21%) | .0054 | 18 | 20 | 27 | .29 |
| archive made by the run | 78 | 11 | 28 (36%) | .026 | 23 | 1 | 4 | .016 |

\* Token-weighted |A| · w_row over trained T3|improve rows, updates 1–7.

- The run's own archive entries produced a third of the ≥ .05 gains (23 of 71) from 5% of sessions. Their raw end mass was .972 of the start, against .989 for fixed starts.
- They were drawn only at step 3 (8 sessions), step 7 (32) and step 8 (38), and they carried 1.6% of T3's weight.

### 1.4 The adv_scale of T3|improve

**Mechanics.**
- x = clip(A_ret / S_cell × S_ref, −S_ref, +S_ref), where S_ref is the median S over cells (.63–.79).
- S_T3|improve is the p95–p5 spread of A_ret over contrast members. That spread is .016–.056 per update because most member returns are 0 or tiny.
- The resume value .01944 is the moving average after update 7.

**It made T3's rows larger, not smaller.**
- The logged multiplier S_ref / S_T3|improve was 46.6 at update 1, 39.1 at update 4 and 31.2 at update 7. Other cells were at .73–2.0.
- 2.1–3.0% of T3 rows were clipped.

**Share of the update** (token-weighted |A| · w_row, updates 1–7):

| T1pub\|repair | T3\|improve | T3\|repair | T4\|improve | T4\|repair |
|---|---|---|---|---|
| .39 | .21 (.17–.28 per update) | .20 | .10 | .10 |

- T3|improve held 24 of 64 starts.
- Its mean |A| · w per trained row is .045, because each trajectory's L rows share weight 1/L. Other cells are at .13–.19.

**Where T3's weight went:**

| side of the update | share |
|---|---|
| G+ = 0 trajectories (baseline side) | .56 |
| 0 < G+ < .01 | .09 |
| .01 ≤ G+ < .05 | .20 |
| G+ ≥ .05 | .15 |

**Saturation.** With S ≈ .02, an A_ret of about .02 s_P already reaches the clip. A 2% gain and a 27% gain therefore enter the update at the same size.

**Answer.** The scale did not shrink T3's step and does not explain the null. What it did was equalise every gain above about .02.

### 1.5 Held-out T3 (30 episodes per arm)

| per episode | cbr1g7 | fcr1g17 | cbr1 − fcr1 (se over problems) |
|---|---|---|---|
| class moves after first feasibility | 8.07 (.67) | 6.63 (.81) | +1.43 (.94) |
| … of them raw-feasible | 1.63 (.26) | 1.27 (.30) | +.37 (.44) |
| incumbent class changes | 2.43 (.31) | 1.70 (.33) | +.73 (.44) |
| episodes with an incumbent class change | 28 / 30 | 20 / 30 | |
| episodes ending in d_0's class | 1 | 5 | |
| end mass / best-known level | 1.559 (.053) | 1.562 (.048) | −.003 (.023) |
| class moves by type (offset / material / member set) | 118 / 79 / 45 | 98 / 64 / 37 | |
| think-budget ends | .121 | .074 | |

- **End design compared with d_0** (I = member set, M = material, O = offsets):
  - cbr1: −MO 12, −M− 6, IM− 5, IMO 5, −−O 1, unchanged 1.
  - fcr1: −MO 10, IMO 6, unchanged 5, IM− 3, −M− 3, I−− 2, −−O 1.
- **m_cont reached on held-out: not measured.** No held-out problem has an entry in `fin_cache_t3`.

### 1.6 Cause

The revaluation did what it was built for:
- the mis-booked losses are gone;
- crossings are paid;
- held-out behaviour moved toward crossing (+.73 incumbent class changes; 28 against 20 episodes; 1 against 5 ending in d_0's class).

The end mass did not move, for four reasons:
- **Small moves.** What training paid was mostly a material swap or a joint offset, worth a median .015 s_P. The held-out gap to the best-known level is a 1.56× region gap (fewer members, mixed materials).
- **Few large gains.** Gains of the size that closes that gap (≥ .05) were 4.4% of sessions.
- **Saturation.** The per-cell scale gave those gains the same advantage as a .02 gain (§1.4).
- **Late archive starts.** The run's own archive starts produced a third of the ≥ .05 gains, but they reached the draws only at updates 3 and 7–8 (1.6% of T3's weight).

A second loss of signal came from §3's think-budget rise. Under all-turn training, a budget end at any of a window's L turns removes the whole trajectory from the return term. Removed T3|improve trajectories rose from 34 to 55 of 192 per update.

## 2. T2pub −.055 with no T2pub draws

**When the gap opens.** Paired q by call (cbr1 − fcr1, se over problems):

| call | 1 | 2 | 3 | 5 | 10 | 20 | 30 | 40 |
|---|---|---|---|---|---|---|---|---|
| Δq | −.035 (.033) | −.005 | −.003 | −.021 (.019) | −.071 (.033) | −.072 (.038) | −.062 (.031) | −.047 (.026) |

The gap opens between calls 5 and 10 and then holds. (a) is −.001: both arms are feasible at call 0 on 9 of 10 problems, so the gap sits in (b).

**Unchanged:**
- **Stop timing.** All 60 episodes use 40 calls, with no stop. The last improvement comes at call 38.3 against 38.5.
- **Edit sizes.** The MOVE_CP |step| median is .002 in both arms (q90 .006 against .008). Bundle size is 1.31 against 1.26.
- **Improving calls.** 19.9 against 19.3 per episode (+.67, se .88). The per-call improvement rate by verb is equal or higher.

**Changed:**
- **Thinking.** 2,574 against 2,354 tokens per call (+220, se 69).
- **Budget ends.** .9 against .2 per episode (27 against 6 of 1,201 calls).
- **Solver divergences.** 98 against 85 in total. By verb:
  - SCALE_THICKNESS .095 against .052;
  - SET_CAMBER .081 against .053;
  - MOVE_CP .072 against .061.
- **Verb mix.** Single MOVE_CP calls 443 against 509; SET_CAMBER 273 against 244; SET_WEIGHT 79 against 50. Refusals 12 against 25.

**Reading.** cbr1 improved about as often, but by less per improvement. From call 5 on, it made fewer local control-point moves, more global shape moves (camber, weight) and more divergent calls.

**What could carry over to T2pub.**
- T2pub's verbs are not in any training cell, so the change came through shared weights.
- The update went to T1pub|repair (.39), T3|improve (.21), T3|repair (.20) and T4 (.20).
- The stored records do not tie the T2pub change to one cell. Two shared behaviours did move during training:
  - longer thinking, in every trained family (§3);
  - in T3|improve, pay for structural class moves over radius tuning.

  The T2pub shift away from local moves points the same way as the second, but this is not shown.

## 3. The think-budget rise

**Training.** The share of rows that ended at the think budget, per batch: .094, .091, .070, .121, .122, .141, .155, .161.

| cell | budget rows (of 1,489) | share, batch 1 → 8 | mean think tokens, batch 1 → 8 |
|---|---|---|---|
| T1pub\|repair | 939 | .116 → .184 | 4,152 → 4,492 |
| T3\|improve | 388 | .093 → .175 | 3,513 → 4,536 |
| T4\|repair | 76 | .077 → .250 | 3,909 → 5,350 |
| T4\|improve | 47 | flat, .005–.056 | |
| T3\|repair | 39 | flat, .03–.06 | |

**By turn.**
- T1pub|repair rose at every turn: j = 0 .106 → .146, j = 1 .12 → .18, j = 3 .115 → .204.
- T3|improve rose at j = 0 (.13 → .17) and at j = 1–3 (.04–.08 → .14–.20).

**It is a policy change, not the start mix.**
- On fixed-pool starts alone, the share went .096 → .159 (T1pub .116 → .178; T3|improve .108 → .174).
- Archive starts went .080 → .153.

**The trained advantage pointed the other way in every cell.**
- The |A| w-weighted covariance of A with think tokens was negative everywhere, in tokens per unit |A|:

  | T3\|improve | T4\|repair | T3\|repair | T1pub\|repair | T4\|improve |
  |---|---|---|---|---|
  | −598 | −214 | −138 | −102 | −68 |

- Trained budget-ended rows had negative A: T3|improve 150 rows (Σ A·w −4.7), T1pub|repair 78 rows (−4.6).
- T1pub|repair trains j = 0 rows only: 728 of its 6,311 rows were trained. Its rise at j ≥ 1 sits on rows that the update never touched directly.
- The stored records do not identify the mechanism. They show that the rise is not carried by the return or length terms of the trained rows.
- **Consequence:** trajectories removed from the return term as invalid rose per update in T3|improve (34 → 55 of 192) and T1pub|repair (17 → 37 of 160).

**Held-out think-budget rate.** By family, fcr1g17 → cbr1g7:

| T1pub | T3 | T4 | T2pub |
|---|---|---|---|
| .054 → .141 | .074 → .121 | .084 → .115 | .005 → .022 |

In T4, 61 of cbr1's 144 budget turns were refused (fcr1: 64 of 106).

**T1pub (CFCC).**
- **Budget turns by circuit**, cbr1 against fcr1:

  | Sau_CFCC | Peng_ACBC | Peng_IAC | Fan_SMC |
  |---|---|---|---|
  | 38 of 124 (rate .31) against 8 of 121 | 13 against 10 | 10 against 5 | 8 against 3 |

- **Timing.** They come late: calls 25+ at .196 against .077. 64 of the 69 still executed an action.
- **CFCC behaviour:**
  - mean think tokens 5,197 against 5,037;
  - budget turns 3, 13 and 22 on seeds 0–2;
  - verbs SET_CC 41 against 28, BUNDLE 64 against 76.
- **No score effect.** Both arms are never feasible on CFCC at any seed (S_B 0).

**Where the T1pub +.028 comes from:**
- Fan_SMC s0: .452 against .185 (first feasible call 8 against 37).
- Peng_ACBC s0 and s2: first feasible call 14 against 25, and 14 against 32.
- Peng_IAC is lower on s0 and s1 (.742 against .840; .640 against .822).
