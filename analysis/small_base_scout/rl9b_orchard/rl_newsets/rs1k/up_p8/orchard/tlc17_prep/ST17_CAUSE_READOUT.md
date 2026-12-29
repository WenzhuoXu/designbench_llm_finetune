# Stage 17 (`tlc17b`): readout from stored records, 12-28

Scope: method and data only, from stored records (coordinator order 12-28 23:50). Paths: `R9` = Orchard `/project/community/wxu2/dopt_b1_9b`; `ST` = `R9/st17_cause` (scripts and outputs, copied to `st17_cause/` here).

Definitions. Update = trainer step 1-112 (the measured adapter is step 112; record 113 is left out). c = call index a slot stands at + 1. Paid level Lp = the L the trainer used: Q_FEAS (p - 1) infeasible, q_join feasible, -Q_FEAS for a reply without a new design or ended by the think budget. x = w(c) Lp, w(c) = .3 + .7 (41 - c)/40. Spread = max - min over the 8 replies of a slot. Percentiles are over slots.

## 1. Learning signal per update

Source: `R9/tlc17b/tlc17_records.jsonl`, `rows` (6,272 slots, 50,176 replies); computed by `ST/train_side.py`. The count of slots with identical Lp equals the trainer's own `on: false` count in all 112 updates.

Slots with 8 identical levels: 38 of 6,272 (0 in 78 updates, 1 in 30, 2 in 4). 31 of the 38 are slots where all 8 replies were feasible at one level.

Mean per update:

| updates | slots with identical L (of 56) | infeasible | feasible | floor -Q_FEAS | floor: no new design | floor: think budget reached, design simulated |
|---|---|---|---|---|---|---|
| 1-28 | .18 | 375.6 | 27.6 | 44.8 | 13.3 | 31.5 |
| 29-56 | .39 | 380.6 | 30.3 | 37.1 | 11.5 | 25.6 |
| 57-84 | .36 | 375.2 | 32.9 | 39.9 | 12.6 | 27.3 |
| 85-112 | .43 | 375.1 | 33.6 | 39.3 | 12.1 | 27.2 |

All 50,176 replies: 42,183 infeasible (.841), 3,482 feasible (.069), 4,511 floor (.090). Floor by kind: 3,127 designs simulated from budget-ended replies, 876 refused, 461 revisits, 47 malformed.

Spread inside a slot, by circuit, all updates:

| circuit | slots | identical | spread of L, median / p90 | spread of x, median / p90 | spread of L without floor replies, median / p90 | infeasible / feasible / floor share | slots with a feasible reply |
|---|---|---|---|---|---|---|---|
| Alfio_RAFFC | 602 | 8 | .144 / .499 | .131 / .437 | .062 / .283 | .880 / .036 / .084 | .111 |
| HoiLee_AFFC | 588 | 4 | .169 / .591 | .167 / .483 | .103 / .572 | .876 / .050 / .074 | .151 |
| Leung_DFCFC1 | 599 | 8 | .087 / .490 | .078 / .405 | .056 / .167 | .881 / .042 / .078 | .104 |
| Leung_DFCFC2 | 583 | 6 | .523 / .742 | .499 / .680 | .519 / .633 | .775 / .199 / .026 | .604 |
| Leung_NMCF | 586 | 6 | .152 / .557 | .144 / .480 | .091 / .548 | .867 / .093 / .040 | .244 |
| Leung_NMCNR | 592 | 2 | .066 / .497 | .053 / .386 | .052 / .253 | .924 / .034 / .042 | .098 |
| Qu2017_AZC | 635 | 1 | .383 / .468 | .172 / .367 | .050 / .116 | .886 / .000 / .114 | .002 |
| Ramos_PFC | 571 | 1 | .500 / .717 | .478 / .705 | .142 / .713 | .772 / .205 / .023 | .527 |
| Yan_AZ | 620 | 2 | .447 / .486 | .245 / .419 | .045 / .131 | .816 / .007 / .177 | .026 |
| **T1pub, all** | 5,376 | 38 | .356 / .583 | .177 / .546 | .066 / .573 | .854 / .072 / .074 | .203 |
| **T1s** | 896 | 0 | .447 / .758 | .416 / .723 | .077 / .728 | .764 / .053 / .184 | .150 |

The column without floor replies leaves out the replies paid -Q_FEAS and keeps slots with at least two replies left.

## 2. Where the slots sat

Source: same file, `c0` + 1; state held = the `chosen` reply of the update before. Per-update values (median, p10, p90, max of c; slots per circuit) in `st17_cause/ST17_PER_UPDATE.csv`.

| updates | T1pub c: p10 / median / p90 / max | c 1-5 | 6-10 | 11-20 | 21-40 | T1s c: p10 / median / p90 |
|---|---|---|---|---|---|---|
| 1-28 | 2 / 7 / 22 / 28 | .403 | .227 | .243 | .126 | 1 / 4 / 7 |
| 29-56 | 2 / 9 / 32 / 40 | .370 | .199 | .214 | .217 | 1 / 4 / 7 |
| 57-84 | 2 / 8 / 32 / 40 | .375 | .196 | .183 | .246 | 1 / 4 / 8 |
| 85-112 | 2 / 8 / 25 / 40 | .366 | .217 | .243 | .174 | 1 / 4 / 8 |

Slots whose state is already feasible: 0 of 6,272 (615 stand at c = 1, 5,657 on an infeasible design). A chain ends at its first feasible design.

| circuit | slots per update | slots in all | median c |
|---|---|---|---|
| Alfio_RAFFC | 5-6 | 602 | 10 |
| HoiLee_AFFC | 5-6 | 588 | 8 |
| Leung_DFCFC1 | 5-6 | 599 | 11 |
| Leung_DFCFC2 | 5-6 | 583 | 3 |
| Leung_NMCF | 5-6 | 586 | 6 |
| Leung_NMCNR | 5-6 | 592 | 13 |
| Qu2017_AZC | 5-6 | 635 | 19 |
| Ramos_PFC | 5-6 | 571 | 3 |
| Yan_AZ | 5-6 | 620 | 17 |
| T1s | 8 | 896 | 4 |

## 3. Update size

Source: `R9/tlc17b/logs/train_tlc.log`, the `step:N` lines (112 of 112), keys `actor/pg_loss`, `actor/kl_loss`, `actor/loss`, `actor/grad_norm`. pg_loss and kl_loss are sums over the micro-batches of the step; grad_norm is the norm before clipping (veRL `transformer_impl.py`:797, limit 1.0). Every update is in `ST17_PER_UPDATE.csv`.

| updates | policy term, mean (min, max) | KL term, all rows, mean (min, max) | gradient norm, mean (min, max) |
|---|---|---|---|
| 1-28 | -.0110 (-.0152, -.0060) | 8.0e-5 (2.6e-5, 1.09e-4) | .0089 (.0054, .0422) |
| 29-56 | -.0092 (-.0125, -.0037) | 9.1e-5 (8.3e-5, 9.9e-5) | .0073 (.0049, .0319) |
| 57-84 | -.0087 (-.0155, -.0031) | 8.1e-5 (7.4e-5, 8.9e-5) | .0054 (.0042, .0098) |
| 85-112 | -.0084 (-.0146, -.0034) | 8.3e-5 (7.6e-5, 9.1e-5) | .0073 (.0040, .0332) |

- Gradient norm: median .0057; above .015 at updates 10, 25, 34, 87, 101, 109 (largest .0422, update 25). The clip at 1.0 was reached in no update.
- KL term: .05 x (mean token KL on the paid rows + the mean token KL of each of the four anchor families). It is 2.6e-5 at update 1, where the adapter's B is 0, 6.7e-5 at update 5, 9.2e-5 at 28, 8.6e-5 at 56, 7.8e-5 at 84, 8.6e-5 at 112. Divided by .05, the sum of the five means at update 112 is 1.7e-3 per token.
- KL on the paid slots alone, KL on each anchor family, pooled KL to the start as its own number: **not stored** (one `kl_loss` per step).

Adapter norm (Frobenius, fp32, 248 modules, scale alpha/r = 2; `ST/adapter_norm.py`; steps 28, 56, 84 from the Drive backup of `ckpt_tlc`, step 112 on disk):

| step | norm of A | norm of B | norm of dW = 2 B A |
|---|---|---|---|
| 28 | 72.747 | .473 | .549 |
| 56 | 72.742 | .618 | .719 |
| 84 | 72.739 | .701 | .815 |
| 112 | 72.735 | .787 | .915 |

## 4. Sampler-side movement per training circuit

Source and script as in 1. p = mean line score over replies that produced a simulated design (a feasible design has p = 1). Feasible share = feasible designs over all replies, budget-ended ones included. The states differ between bins, so the mean c stands beside them. Each cell holds 1,120 to 1,344 replies (T1s 1,792).

| circuit | 1-28: p / feasible / c | 29-56 | 57-84 | 85-112 |
|---|---|---|---|---|
| Alfio_RAFFC | .871 / .021 / 12.2 | .844 / .042 / 12.7 | .834 / .041 / 12.5 | .887 / .041 / 11.0 |
| HoiLee_AFFC | .889 / .059 / 8.1 | .907 / .039 / 9.5 | .904 / .061 / 12.5 | .877 / .042 / 10.1 |
| Leung_DFCFC1 | .857 / .017 / 11.6 | .859 / .033 / 14.4 | .876 / .050 / 12.3 | .875 / .066 / 13.4 |
| Leung_DFCFC2 | .952 / .188 / 4.0 | .949 / .188 / 4.0 | .949 / .212 / 3.4 | .953 / .215 / 3.7 |
| Leung_NMCF | .854 / .076 / 7.4 | .878 / .101 / 8.5 | .882 / .100 / 7.0 | .874 / .100 / 6.2 |
| Leung_NMCNR | .914 / .035 / 10.5 | .901 / .023 / 16.4 | .905 / .046 / 17.0 | .905 / .033 / 16.2 |
| Qu2017_AZC | .835 / .000 / 14.5 | .851 / .000 / 20.8 | .874 / .000 / 23.7 | .895 / .001 / 19.0 |
| Ramos_PFC | .916 / .196 / 3.5 | .915 / .211 / 3.3 | .917 / .190 / 3.3 | .919 / .223 / 3.1 |
| Yan_AZ | .857 / .002 / 13.4 | .862 / .000 / 20.6 | .876 / .005 / 22.9 | .890 / .021 / 15.7 |
| **T1pub, all** | .882 / .064 / 9.6 | .885 / .069 / 12.4 | .891 / .078 / 12.7 | .897 / .080 / 11.1 |
| **T1s** | .785 / .054 / 4.1 | .794 / .067 / 4.0 | .777 / .050 / 4.3 | .778 / .047 / 4.2 |

Ended chains (`progress.ended`), feasible of ended, median call of the feasible ones:

| circuit | 1-28 | 29-56 | 57-84 | 85-112 |
|---|---|---|---|---|
| Alfio_RAFFC | 4/4, 19.5 | 6/6, 25.5 | 6/8, 13.5 | 9/9, 15 |
| HoiLee_AFFC | 8/8, 10 | 7/7, 18 | 9/9, 11 | 8/9, 14.5 |
| Leung_DFCFC1 | 2/2, 15.5 | 6/8, 21 | 7/7, 14 | 7/9, 16 |
| Leung_DFCFC2 | 24/24, 6 | 28/28, 4 | 37/37, 3 | 34/34, 3 |
| Leung_NMCF | 9/9, 10 | 16/17, 7.5 | 12/12, 10 | 14/14, 9.5 |
| Leung_NMCNR | 5/5, 11 | 3/4, 31 | 5/6, 26 | 4/5, 18.5 |
| Qu2017_AZC | 0/0 | 0/6 | 0/5 | 1/2, 31 |
| Ramos_PFC | 29/29, 4 | 33/33, 4 | 31/31, 4 | 32/32, 4 |
| Yan_AZ | 1/1, 25 | 0/5 | 1/6, 11 | 3/3, 21 |
| T1s (limit 8 calls) | 13/34, 3 | 15/33, 4 | 11/31, 7 | 10/33, 4 |

## 5. Held-out behaviour, `tlc17b` against `fcr1g17`

Source: 84 + 84 stored episodes, `R9/tlc17b_eval/meas/runs/sft/episodes_T1pub/tlc17b_qwen35_9b_g112/` and `R9/tlc17b_refs/T1pub/fcr1g17/`; `ST/heldout.py`.

First feasible call. The median counts a never-feasible episode as later than every call. Pairs are the same circuit and seed.

| circuit | median, tlc17b / fcr1g17 | never feasible | pairs both feasible: tlc17b earlier / same / later | feasible only in tlc17b / only in fcr1g17 |
|---|---|---|---|---|
| Fan_SMC | 8 / 6 | 0/21, 0/21 | 6 / 3 / 12 | 0 / 0 |
| Peng_ACBC | 14 / 15 | 2/21, 3/21 | 8 / 0 / 8 | 3 / 2 |
| Peng_IAC | 8 / 8 | 0/21, 0/21 | 10 / 3 / 8 | 0 / 0 |
| Sau_CFCC | never / never (31 over 2 / 35 over 3) | 19/21, 18/21 | 0 / 0 / 0 | 2 / 3 |
| all | 14 / 11 | 21/84, 21/84 | 24 / 6 / 28 | 5 / 5 |

Replies (valid = a new design was simulated). A reply that repeats an earlier design is answered "NO CALL" and costs no call.

| circuit | replies | valid | refused | malformed | repeats an earlier design | charged calls that repeat a design |
|---|---|---|---|---|---|---|
| Fan_SMC | 851 / 850 | .971 / .980 | 14 / 7 | 0 / 0 | 11 / 10 | 0 / 0 |
| Peng_ACBC | 843 / 856 | .992 / .973 | 3 / 7 | 1 / 0 | 3 / 16 | 0 / 0 |
| Peng_IAC | 845 / 845 | .970 / .974 | 20 / 16 | 0 / 1 | 5 / 5 | 0 / 0 |
| Sau_CFCC | 847 / 847 | .985 / .987 | 6 / 4 | 0 / 0 | 7 / 7 | 0 / 0 |
| all | 3,386 / 3,398 | .979 / .979 | 43 (.013) / 34 (.010) | 1 / 1 | 26 (.008) / 38 (.011) | 0 of 3,316 / 0 of 3,325 |

The most frequent refusals are values outside the parameter box (M above 100, resistor above 1,000 kohm, capacitor below 1 pF, W above 10 um), in both lines.

Verbs up to and including the first feasible design (all calls of a never-feasible episode), share of edits:

| circuit | line | SET_W | SET_L | SET_M | SET_BIAS | SET_CC | SET_RZ | edits per call |
|---|---|---|---|---|---|---|---|---|
| Fan_SMC | tlc17b | .358 | .058 | .395 | .033 | .156 | 0 | 2.48 |
| | fcr1g17 | .385 | .037 | .383 | .044 | .151 | 0 | 2.84 |
| Peng_ACBC | tlc17b | .358 | .123 | .298 | .079 | .142 | 0 | 3.08 |
| | fcr1g17 | .319 | .087 | .395 | .076 | .124 | 0 | 2.98 |
| Peng_IAC | tlc17b | .298 | .040 | .250 | .094 | .290 | .028 | 1.86 |
| | fcr1g17 | .139 | .006 | .449 | .090 | .271 | .045 | 1.64 |
| Sau_CFCC | tlc17b | .243 | .083 | .396 | .075 | .203 | 0 | 2.70 |
| | fcr1g17 | .293 | .081 | .378 | .063 | .185 | 0 | 3.22 |
| all | tlc17b | .293 | .086 | .358 | .072 | .188 | .002 | 2.65 |
| | fcr1g17 | .301 | .071 | .388 | .066 | .171 | .003 | 2.91 |

MATCH: .001 of the edits on Sau_CFCC in tlc17b, 0 elsewhere.

Sau_CFCC, limits violated at the best design of each of the 21 episodes. Best = the feasible incumbent, else the design with the highest mean line score p (item 1's p):

| limit | tlc17b | fcr1g17 |
|---|---|---|
| Ts | 16 | 15 |
| PM_max | 13 | 10 |
| vos_abs | 5 | 8 |
| PSRR_pos | 5 | 3 |
| gain | 1 | 3 |
| PSRR_neg | 1 | 1 |
| PM_min | 1 | 1 |
| CMRR | 0 | 1 |
| no limit violated | 2 | 3 |
| one / two / three / four / five limits violated | 4 / 9 / 5 / 0 / 1 | 4 / 7 / 5 / 1 / 1 |

Ts is violated with no settling value in the median case (reading "n/a", margin -1e6) in both lines. Most frequent set: PM_max + Ts (8 and 4 episodes).

## 6. T1pub verify: the differing text

Source: `ST/promptdiff.py`, the loop of `dopt/replay.py` `verify()`; output `ST/promptdiff.txt`.

- Prompts rebuilt with the readings taken from the log: 0 differences in 84 + 84 + 84 episodes (3,386 + 3,398 + 3,412 decisions; tlc17b, fcr1g17, cs3). The prompt builder reproduces every stored request.
- Prompts rebuilt with the solves run live: one line differs at the first differing decision of 11 of the 12 episodes replayed (cs3 Peng_ACBC has none), in the last user message, in the reading of the design just simulated: the last field of the TRANSIENT line, `output peak-to-peak 351-401 us ... mV`. The rest of that line and of the prompt is equal.

First differing decision, episode seed 1 of each circuit:

| line | circuit | decision t | stored | rebuilt |
|---|---|---|---|---|
| tlc17b | Fan_SMC | 1 | - mV | 95.42 mV |
| tlc17b | Peng_ACBC | 1 | - mV | 0 mV |
| tlc17b | Peng_IAC | 2 | 1e-05 mV | 55.11 mV |
| tlc17b | Sau_CFCC | 1 | 0 mV | .8547 mV |
| fcr1g17 | Fan_SMC | 1 | 0 mV | 306.1 mV |
| fcr1g17 | Peng_ACBC | 1 | - mV | 0 mV |
| fcr1g17 | Peng_IAC | 4 | 212.9 mV | 358.2 mV |
| fcr1g17 | Sau_CFCC | 2 | 136.4 mV | 87.45 mV |
| cs3 | Fan_SMC | 2 | - mV | 115 mV |
| cs3 | Peng_ACBC | none in 41 decisions | | |
| cs3 | Peng_IAC | 21 | 1e-05 mV | 232.9 mV |
| cs3 | Sau_CFCC | 7 | - mV | .8158 mV |

The same verify on drc (`/storage/wxu/done_c2/seeds_t1pub/meas_*/runs/.../verify_T1pub.json`) reports the same message and no other: cs3 2 of 84 ok, fcr1g17 1 of 84 ok, pkb1g18 3 of 84 ok. In the 20 episodes each file lists: cs3 522 of 814 decisions differ, fcr1g17 487 of 810, tlc17b 715 of 809.

Where the field comes from (code): `agfeas/obj/sor.py` keeps the last transient waveform in one module-level dictionary (`_LAST`, line 35), clears it at the start of every solve (line 74) and reads it after the solve (line 80). The held-out client runs its episodes as threads of one process (`dopt/cli.py`:175, `ThreadPoolExecutor`), so another episode's solve can clear or replace the waveform between the two lines. Verify runs one episode at a time in each process, and the trainer one harness process per session (`agent_loop.py`:234).

Stored readings whose field is `-` (`ST/ptp.py`):

| records | episodes at once | designs simulated | field printed `-` |
|---|---|---|---|
| tlc17b held-out, Orchard | 84 | 3,316 | 1,287 (.388) |
| fcr1g17 held-out, drc | 12 | 3,325 | 546 (.164) |
| cs3 held-out, drc | 12 | 3,273 | 533 (.163) |
| tlc17b training chains (482 T1pub episodes, last stored file) | one process per session | 5,424 | 0 |

- Numbers printed in the field can belong to another episode's design (rows Peng_IAC, Sau_CFCC, Fan_SMC above). How many of the printed numbers do is not stored.
- Objective, the 11 limits, feasibility and the scores do not use the field; verify reports no difference in any of them.
- The field is part of the prompt the model reads at the next call. Its effect on the held-out scores is not measured.
- `R9/lab27/t1op/stack/agfeas/obj/sor.py` (the t1op build, not installed) holds the same code.
