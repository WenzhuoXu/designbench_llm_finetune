# Stage 11 (mfr1): cause readout, 12-21

Coordinator order of 12-21 (owner rule 12-19: a stage with no effect gets a cause readout from stored records before the
next method is settled). Stored files only, on CPU (`srun --overlap` in chain job 191888); no new runs. Scope is method
and data only.

**Held-out readings** (mfr1g7 merged on merged_fcr1g17 against fcr1g17, `dopt_b1_9b/mfr1_eval/tables`; brackets give se
over problems; se over seeds):
- T3 (b), own target: −.006 (.011; .013). No effect.
- T4 S_B: .597 against .678, −.081 (.059; .025); (a) −.073 (.057; .010). Against cs3: .000.
- T2pub: −.033 (.018). T1pub: +.039 (.055).

The run stopped by the think rule (.152 at update 7, .155 at update 8); the measured checkpoint is update 7.

**Sources.** `R9=/project/community/wxu2/dopt_b1_9b`. Training records in `$R9/mfr1`:
- `logs/train_gpg.log` (update metrics for steps 1–7), `progress.jsonl` (8 batches), `k_table_mfr1.json`.
- `rollouts_gpg/step*/{*.jsonl, defer/*.json}`: 3,840 sessions (480 per batch), 11,400 window rows.

Start origins: `pool_pkb1/pool.jsonl` (fixed pool), `mfr1_prep/arch_seed/arch_seed.jsonl` (seeded archive), any other
prefix = an archive entry the run made itself. Held-out episodes (seeds 0–2) in
`$R9/{mfr1,fcr1,cbr1}_eval/meas/runs/sft/episodes_*/` and `$R9/rs1_prep/start_ref/cs3/`.

Outputs in `$R9/mfr1_cause/out/`; scripts in this branch under `rl_newsets/rs1k/up_p8/orchard/mfr1_prep/`
(`mfr1_cause.py`, `mfr1_cause2.py`, `run_mfr1_cause.sh`, `run_mfr1_cause2.sh`).

**How the advantages were recomputed.** impl_mfr1's own `adv.dopt_mfr1_advantages`, run on each update's stored rows
with that update's logged S = `adv_ref / adv_mult`, K from `k_table_mfr1.json` (T3|improve 4) and all-turn training on
T3|improve. The recomputed per-cell RMS matches the logged one for every cell at update 1 and for T3|repair, T4|improve and
T4|repair at every update; T3|improve and T1pub|repair differ at updates 2–7 by the replay (E_c) rows, which are not in the
stored sessions (as in CBR1_CAUSE). Shares below are token-weighted |A| · w_row over updates 1–7.

## 1. T3 (b): what the update paid for

**Rows with nonzero advantage.**

| cell | window rows | nonzero A | share of the update |
|---|---|---|---|
| T3\|improve | 3,247 | 1,908 (.59) | .30 |
| T1pub\|repair | 4,171 | 496 (.12; j = 0 only) | .21 |
| T4\|repair | 457 | 240 (.53) | .20 |
| T3\|repair | 720 | 256 (.36) | .17 |
| T4\|improve | 1,362 | 344 (.25) | .11 |

- T3|improve groups with return contrast: 15, 13, 13, 15, 14, 11, 17 of 24 per update.
- Failed members (any turn at the think budget, malformed, refused or unfinished; G+ = 0, u = −1): 33, 56, 64, 53, 57,
  81, 59 of 192 per update.

**Where T3|improve's weight went** (share of the cell's |A| · w):

| side | valid rows | 6,400–8,000 think tokens | at the think budget | refused / malformed |
|---|---|---|---|---|
| positive A | .33 | .04 | .00 | .00 |
| negative A | .21 | .12 | .28 | .02 |

- 41% of the cell's weight pushed down replies that were long or ended at the budget (validity term u and the G+ = 0
  of a failed member). The return contrast proper (valid rows, both signs) carried .54.
- By the trajectory's G+ (in s_P): G+ = 0 .56 (of it −.48, +.08); 0–.01 .07; .01–.05 .13; ≥ .05 .23 (+.18, −.05).
- By start origin: fixed pool .81, seeded archive .14, run-made archive .06.

**What the positive rows did.** Lineage class moves of trajectories with A > 0, weighted:
- joint offset only .56, material only .28, material + offset .12, any member-set change .05.
- Member-set moves carried twice as much negative weight as positive (53 k against 25 k token-weighted).
- Verbs of the positive turns: BUNDLE (radius bundles) .97, SET_RADIUS .02, SET_MATERIAL .01, REMOVE_MEMBER .00.

**Did training-side T3 progress carry signal.**
- Raw G+ of valued fixed-pool T3|improve sessions, mean over groups (se over groups), updates 1–7:
  .009 (.005), .007 (.003), .009 (.003), .014 (.005), .008 (.003), .013 (.005), .013 (.004).
  No step differs from update 1 by more than its se; there is no trend.
- The progress readout's T3 value (progress.jsonl) moved .007, .012, .029, .023, .018, .038, .020, .019, inside that noise.

**Held-out T3** (30 episodes per arm; mfr1 − fcr1 paired, se over problems):

| per episode | mfr1g7 | fcr1g17 | difference |
|---|---|---|---|
| class moves after first feasibility | 7.73 | 6.63 | +1.10 (.70) |
| … of them raw-feasible | 1.20 | 1.27 | −.07 (.39) |
| incumbent class changes | 2.00 | 1.70 | +.30 (.46) |
| episodes with an incumbent class change | 29 / 30 | 20 / 30 | |
| episodes ending in d_0's class | 0 | 5 | |
| think-budget ends after first feasibility | 4.63 | 2.87 | +1.77 (.44) |
| end mass, mfr1 / fcr1 | 1.014 (.014) | | |
| class moves by type (offset / material / member set) | 113 / 74 / 45 | 98 / 64 / 37 | |

**Cause.**
- The update paid for leaving d_0's class, and held-out behaviour followed: 29 of 30 episodes changed incumbent class,
  none ended in d_0's class.
- The classes it paid for were joint-offset and material moves (.96 of the positive move weight). Member-set moves, the
  type that separates the best-known T3 designs from d_0 (FCR1_CAUSE §3), were 5% of the positive weight and were net
  penalised. Held-out raw-feasible class moves did not rise (−.07), and the end mass did not move (1.014).
- Large gains (G+ ≥ .05) had .18 of the cell's positive weight; 41% of the cell's weight went to the length and validity
  term on long or budget-ended replies.
- The fixed-pool G+ the run trained on stayed flat (.007–.014, se .003–.005) for 7 updates: the training-side T3 readings
  never separated from their own noise.

## 2. T4: where the loss sits

**Held-out, by board.** The −.081 comes from two repair-start boards:

| board | mfr1g7 S_B (seeds 0–2) | fcr1g17 | first feasible call, mfr1 / fcr1 | share of the 10-board d |
|---|---|---|---|---|
| T4_board_0108 | 0, 0, 0 (never feasible) | .669, .545, .481 | none / 13, 1, 18 | −.057 |
| T4_board_0044 | .663, .367, .529 | .698, .790, .652 | 15, 25, 24 / 5, 5, 14 | −.019 |

The other 8 boards together: −.005.

**Repair-start episodes** (15 per arm):

| | mfr1g7 | fcr1g17 | cbr1g7 | cs3 |
|---|---|---|---|---|
| never feasible | 3 | 0 | 1 | 1 |
| decisions before first feasibility, per episode | 15.9 (3.7) | 7.1 (1.4) | 8.1 (2.7) | 11.8 (3.0) |
| … refused | 167 / 238 | 72 / 107 | 69 / 122 | 126 / 177 |
| … at the think budget | 103 / 238 (.43) | 36 / 107 (.34) | 52 / 122 (.43) | 62 / 177 (.35) |

Board 0108 alone holds 120 of mfr1's 238 pre-feasibility decisions (96 refused, 73 at the budget).

**What the refusals are.** Whole-board bundles (7 PLACE, spreaders, sinks) whose single edits are each applicable but whose
resulting design is refused by the board's layout rules. On 0108, mfr1 against fcr1: footprints closer than the minimum
spacing 60 against 21, keep-out overlap 16 against 12, edge clearance 11 against 5, cold-plate rail 7 against 2. The
training T4 refusals are of the same "bundle refused as a whole" form.

**Did training rows pay for long or refused pre-feasibility T4 decisions.** No. In T4|repair (all decisions are
pre-feasibility), share of the cell's weight:

| | valid | 6,400–8,000 tokens | at the budget | refused |
|---|---|---|---|---|
| positive A | .36 (128 rows) | .085 (7 rows) | none | none |
| negative A | .03 | .01 | .05 (9 rows) | .48 (66 rows) |

- Every refused or budget-ended T4 row was trained down. Refused rows took half of T4|repair's weight.
- The training refusal rate on T4|repair did not fall: 15/70, 20/71, 18/63, 17/62, 6/63, 25/62, 23/66 (10/57 at update 8).
- T4|repair had 5 start groups (40 members) per update, and its share of the update swung .06–.46 between updates.

**Did the think-rule rise come from T4 repair states.** No. Rows ending at the think budget per update (the rule's
numerator; the rates match progress.jsonl): 123, 145, 148, 140, 172, 187, 218, 223. From update 1 to update 7:

| T1pub\|repair | T3\|improve | T4\|repair | T4\|improve | T3\|repair |
|---|---|---|---|---|
| 74 → 126 | 31 → 62 | 6 → 10 | 5 → 10 | 7 → 10 |

Of the +95, T1pub|repair carries +52 and T3|improve +31; both T4 cells +9. T4|repair stayed at 0–11 budget rows of
57–71. In T1pub|repair, budget rows had .33 of the cell's weight, all negative.

**Cause.** The T4 loss is a repair-phase failure on one hard board (0108: never feasible in 3 of 3 seeds, against 0 of 3 for
fcr1g17 and 1 of 3 for cbr1g7) plus late feasibility on a second (0044): long thinking that ends in whole-board bundles
the layout rules refuse. The training signal pointed against these replies, but T4|repair's own refusal rate did not fall
under it (5 groups per update), and the think length rose across the policy through T1pub|repair and T3|improve. The
stored records do not separate the T4 change between those shared-weight drifts and seed spread on one board; 0108 is
where earlier arms also struggle (cbr1g7 1 of 3 never feasible, cs3 1 of 3).

## 3. Bearing on cbd1 (SFT_GEMINI.md with the coordinator gate)

**Start rule (§3.1).** Unchanged: mfr1 fails it (T3 (b) < 0 and no T4 separation from cs3), so M_RL = merged_fcr1g17.
Nothing in the readout argues for mfr1g7 as a start.

**T4 own target (§3.7: T4 (b) best-class finished S_40 against M_RL).** The one T4 regression measured in the last stage
sat in (a): −.073 of −.081, on repair boards that never or late reached feasibility. A (b)-only reading does not register
that kind of loss. Implied amendment: the T4 own target reads the paired finished S_40 total, (a) and (b) together, with
(b) printed beside it.

**What cbd1 trains on T4.** The failing state type (pre-feasibility repair states, whole-board re-layouts refused by
spacing, keep-out, edge and rail rules) is in Stream 1's training roots: 41 of its 88 T4 boards start in repair and run
in crossing mode, so the winning trajectories there are legal re-layouts that reach feasibility. On drc both T4 repair
roots that have finished a stage crossed in stage 1 (T4_board_0000, 0004). No amendment to Stream 1.

**KL anchor (§3.5 term 3, §3.6 (3)).** mfr1 trained with KL .05 to merged_fcr1g17 on every trained row plus 32 T2pub
anchor rows per update. Under it, the think-budget rate still rose .085 → .155 in 7 updates (T1pub|repair and T3|improve,
against all-negative advantage on budget rows), and T2pub fell −.033 (.018). The records show that a .05 anchor did not
hold think length or T2pub in mfr1; they do not show what weight would. No change to β_KL is implied; the live .15
think stop on the anchor replies is the mechanism that binds.

**T3.** On-policy RL from the 9B paid offset and material moves and net-penalised member-set moves (§1). This is the
support limit SFT_GEMINI §2 builds cbd1 on: T3 member-set classes reach the update only from targets outside the 9B's own
samples. The class-move mix of Stream 1's T3 winners is not measured yet.
