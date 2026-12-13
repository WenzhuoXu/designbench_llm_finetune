# T1pub family: AnalogGym amplifiers as published, 2026-12-13

## Results

- **What exists.** 13 problems, one per released AnalogGym amplifier:
  - module `dopt/families/t1pub_analog`, registry `T1pub_analog`, alias `T1pub`;
  - files on trace: `/trace/scratch/biosimmlab/wxu2/dopt/data/families/t1pub_v1/{heldout,train}.jsonl`.
- **Split.** 4 held-out (Sau_CFCC, Peng_ACBC, Peng_IAC, Fan_SMC) and 9 train, by the rule in section 2.
- **design0.** The repository's released sizing on all 13 circuits, clamped to the Eq. 7 box.
  - It is infeasible on all 13.
  - On the held-out four it meets 3 (CFCC), 5 (ACBC), 9 (IAC) and 5 (SMC) of the 11 limits.
- **ordinary.** One rule on all 13 (coordinator, 12-13): the Eq. 5 objective of the first design that meets all 11
  limits in the stored feasibility attempt A, re-solved on the solver of record.
  - It re-solves feasible on all 13 and lies below better on all 13.
  - The v4 sampling rule is not used. It had given a value on Fan_SMC (489.5) and Peng_IAC (6,986) only; section 4
    shows those for information.
- **better.** It exists on all 13.
  - On 7 circuits it is the stored finished or episode best as the EQ5 page reports it.
  - On 6 circuits stored values above it rest on a §4.5 reading and are not used: ACBC, IAC, AFFC, NMCNR, AZC and
    PFC (section 4).
  - On 3 of those 6 the label comes from a 9B episode design that passes the same rule:
    - Peng_IAC: cs3, seed 1, 12,130;
    - HoiLee_AFFC: step-4 train episode, seed 1, 6,702;
    - Leung_NMCNR: step-4 train episode, seed 2, 2,333.
  - The cs3 Sau_CFCC design (seed 2, 16,304) rests on the hover reading, so CFCC stays at 13,385.
  - The eight step-4 NMCNR designs from 3,296 down to 2,734 rest on the plateau reading.
- **Cost per call.** 23.3–40.0 CPU-s (mean per circuit, stored calls on the solver of record). A 40-call episode costs
  933–1,600 CPU-s, i.e. 0.26–0.44 CPU-h.

## 1. Problem (one per released circuit)

- **Source.** AnalogGym, arXiv 2409.08534v1, repository commit 0a9d1390.
- **Circuit.** The released netlist (`spice_netlist/<amp>.txt`) and design-variable file (`design_variables/<amp>.txt`).
  Song_DACFC stays out, so 13 circuits remain.
- **Load.** Paper Table 6:

  | Circuit | CL |
  |---|---|
  | NMCF, NMCNR, DFCFC1, DFCFC2 | 100 pF |
  | SMC, AFFC | 120 pF |
  | PFC | 130 pF |
  | IAC | 150 pF |
  | RAFFC, ACBC, CFCC | 500 pF |
  | AZ | 15,000 pF |
  | AZC | 18,000 pF |

- **Variables.** Every parameter of the design-variable file, inside the Eq. 7 box: W 0.2–10 µm, L 0.13–1 µm, M 1–100
  (integer), C 1–100 pF, R 0.1–1,000 kΩ, I 1–40 µA. The solver of record floors W at 0.42 µm and L at 0.15 µm, the
  sky130 model minimum.
- **Objective.** Paper Eq. 3, maximised: FOML + FOMS, where FOML = SR [V/µs] · CL [pF] / P [mW] and
  FOMS = GBW [MHz] · CL [pF] / P [mW].
- **Limits.** Paper Eq. 5, as the paper states them:
  - 45° ≤ PM ≤ 90°
  - gain > 100 dB
  - Ts < 1 µs
  - PSRR+ < −60 dB and PSRR− < −60 dB
  - CMRR < −60 dB
  - vn < 1 mVrms
  - |vos| < 0.5 mV
  - TC < 100 ppm/°C
  - area < 500
- **Feasible.** All 11 limits hold and the objective exists (SR, GBW and P > 0).
- **Solver of record.** `agfeas_20261211/obj/sor.py`, unchanged:
  - the repository's ACDC and transient benches and its `perf_extraction_amp.py`;
  - ngspice 44.2, sky130 tt.
- **Not applied.** No PVT, no limits of our own. The end-window ripple is shown in the reading, but it is not a limit.
- **Ends.** The v4 T1 generator problems (amplifiers and LDOs).

## 2. Split

**Rule.** Circuits are grouped by source paper, the first token of the name. Whole groups are held out, taken in
sha256("T1pub|" + group) order, until at least 4 circuits are held out.

**Order.** Sau, Peng, Fan, Yan, Leung, Qu2017, Alfio, HoiLee, Ramos. The first three groups give 4 circuits.

| Split | Circuits |
|---|---|
| held-out | Sau_CFCC, Peng_ACBC, Peng_IAC, Fan_SMC |
| train | Alfio_RAFFC, HoiLee_AFFC, Leung_DFCFC1, Leung_DFCFC2, Leung_NMCF, Leung_NMCNR, Qu2017_AZC, Ramos_PFC, Yan_AZ |

**Overlap with earlier training.** Per the coordinator (12-13), three of the four held-out circuits were among cs3's
old T1 training problems: Fan_SMC, Peng_IAC and Sau_CFCC.

- Those problems used the old objective, ranges and device grouping (v4 `t1_analog`).
- The same netlists sit in `dopt/families/t1_analog/topologies/amp/netlist/`.

## 3. design0

- **Source.** All 13 circuits have a released design-variable file, so design0 is the repository's released sizing
  everywhere. No circuit uses the box centre.
- **What the files hold.** The files size through the multipliers.
  - W is 1 µm on every transistor, except one DFCFC1 device at 2 µm.
  - L is 1 µm, except seven IAC devices at 0.35 µm.
  - M runs from 1 to 400 per file. Six files (AFFC, NMCF, NMCNR, ACBC, AZC, AZ) use M = 4 throughout.
  - Each file adds its own C, R and bias values.
- **Clamping.** Values outside the Eq. 7 box are clamped to it. The table names the clamped parameters per circuit:

  | Circuit | Released value(s) | Clamped to |
  |---|---|---|
  | DFCFC1 | M 200, 400, 400 | 100 |
  | PFC | M 400, 203, 148 | 100 |
  | SMC | bias 60 µA | 40 µA |
  | IAC | C 0.5 pF | 1 pF |
  | RAFFC | C 0.35 pF | 1 pF |
  | AZC | C 0.81, 0.404, 0.31 pF | 1 pF |
- **Same as the EQ5 episodes.** This is the episodes' call 0 ("clamped upstream default").

## 4. Labels

### ordinary

**Rule (coordinator, 12-13, one rule for all 13).** The Eq. 5 objective of the first design that meets all 11 limits
in the stored feasibility attempt A.

- **Source.** `agfeas_20261211/logs/A_<amp>.jsonl`: the first line in file order with n_met = 11.
- **Value.** The design is re-solved on the solver of record.
- **Check.** It re-solves feasible on all 13 and lies below better on all 13, so no circuit stops. The values equal the
  EQ5 page's step-2 re-solves of the same lines.

**For information only: the v4 sampling rule.** It is not used in this family.

- v4.1 keeps v4's ordinary (`dopt/families/REPORT.md`), and the v4 T1 rule is `t1_analog/env.py` `_make`:
  - the released sizing, plus 40 sizings log-uniform within ×/÷3 of it;
  - if none is feasible, 40 more within ×/÷2, with capacitors ×2–10;
  - the best feasible one.
- Under the published limits it gave a feasible sizing on Fan_SMC (489.5) and Peng_IAC (6,986) only.
- On the other 11, Ts < 1 µs failed in 77–81 of the 81 sizings.

### better

**Candidates.** Only what is already stored on the solver of record:

- the designer episode (`obj/logs/<amp>.jsonl`);
- the SLSQP finish (`obj/finish/<amp>_slsqp.jsonl`).

A candidate is a call that is feasible, with output peak-to-peak (351–401 µs) below 1e-3 mV. This is how the EQ5
page defines its episode and finished bests.

**Choice.** Take candidates from the highest down. The label is the first that re-solves feasible and rests on
neither EQ5 §4.5 reading:

- **(a) Gain plateau or hover near 0 dB around the crossing.** At f_c/10, f_c/3 or 1.5 f_c, the open-loop gain is
  nearer 0 dB than to the single-pole value (20, 9.54 and −3.52 dB). That is, below 10 dB, below 4.77 dB or above
  −1.76 dB. The reading is `obj/ac_cross.py` on a re-solve of the candidate.
- **(b) PM step.** One finite-difference step of the finisher moves PM by more than 45°, the width of the Eq. 5 PM band.
  - The step is H = 0.01 in its log-box coordinates, each continuous variable once (`finish.py` `_fd`).
  - It is flagged either way:
    - a stored FD batch the candidate belongs to, as base or probe, has such a step; or
    - the probes around the candidate do. Where the candidate never was a batch base, those probes were solved.

**Reproduces §4.5.** The rule flags every value §4.5 names:

| Circuit | Excluded value(s) | Reading |
|---|---|---|
| NMCNR | 6,969 and 3,029 | plateau; the 6,969 call's FD batch also has a 47.9° PM step |
| AFFC | 18,081 and 3,869 | plateau |
| PFC | 1,435 | plateau, f_c/3 at 4.58 dB |
| IAC | 17,091 | hover at 1.5 f_c |
| AZC | 134,310 | hover at 1.5 f_c |
| ACBC | 20,767 | the 59.9° step in its FD batch |

PFC's episode best (1,175; f_c/3 at 4.07 dB in Appendix B) would also be flagged, but it lies below the label, so the
walk never reached it.

**Beyond §4.5.** It also flags two values §4.5 does not name:

- the AZC episode best (134,170, at −0.82 dB at 1.5 f_c, the same shape as its finished best);
- the IAC episode best (7,721, at −1.733 dB, 0.03 dB above the −1.76 dB midpoint).

**Where it applied.** Six circuits. "Above the label" counts the distinct stored designs walked above it.

| Circuit | Stored designs above the label | Reading | Label |
|---|---|---|---|
| ACBC | 8 | FD batches with PM steps of 56.8–59.9° | finish call 787 at 20,334 (its own 23 FD probes: largest PM change 2.19°) |
| IAC | 11 | hover, 1.5 f_c above −1.76 dB | finish call 19 at 7,708 (1.5 f_c at −1.78 dB), now replaced by the cs3 design below |
| AFFC | 232 | plateau | episode line 124 at 3,452, now replaced by the step-4 design below |
| NMCNR | 147 | plateau | episode line 41 at 1,390, now replaced by the step-4 design below |
| AZC | 38 | hover | episode line 62 at 117,293 |
| PFC | 61 | plateau | finish call 451 at 1,396 |

**Where it did not apply.** On the other seven the label is the EQ5 page's finished best: CFCC, SMC, RAFFC, DFCFC1,
DFCFC2, NMCF and AZ.

### cs3 designs above better (held-out, coordinator 12-13)

**Source.** The cs3 9B episodes on the held-out set (drc `dopt_9b/t1pub/meas_cs3`) hold two designs above better.

**Reading.** Both were re-solved on the solver of record and read by the same rule as the stored designs:

- the AC shape;
- their own 20–22 finisher FD probes;
- output peak-to-peak below 1e-3 mV.

| Circuit | cs3 design | FOML+FOMS | Feasible | Gain at f_c/10 / f_c/3 / 1.5 f_c (dB) | PM (°) | Largest PM change over its FD probes | Ripple (mV) | Reading | better |
|---|---|---|---|---|---|---|---|---|---|
| Peng_IAC | seed 1, node 36 | 12,130 | yes | 16.9 / 6.73 / −2.76 | 45.4 | 7.3° (22 probes) | 1e-5 | passes | 12,130 (was 7,708) |
| Sau_CFCC | seed 2, node 40 | 16,304 | yes | 18.1 / 7.83 / −1.61 | 69.5 | 3.4° (20 probes) | 0 | hover: 1.5 f_c above the −1.76 dB midpoint | stays 13,385 |

### Step-4 train designs above better (coordinator 12-13)

**Source.** The step-4 9B model's train episodes (drc `dopt_9b/t1pub/meas_s4train`, 27 episodes, 9 circuits × 3
seeds) hold 26 distinct feasible designs above better:

- HoiLee_AFFC: 10 in seed 0 and 6 in seed 1;
- Leung_NMCNR: 10 in seed 2;
- no other circuit has one.

**Reading.** Each was re-solved and read by the same rule. Per circuit, from the highest down, the first that passes
is better. Every re-solve reproduced the episode's objective.

| Circuit | Designs above better | Reading | First passing design | Gain at f_c/10 / f_c/3 / 1.5 f_c (dB) | PM (°) | Largest PM change over its FD probes | better |
|---|---|---|---|---|---|---|---|
| HoiLee_AFFC | 16 (3,804–6,702) | all 16 pass | seed 1, node 31, 6,702 | 15.7 / 6.19 / −6.56 | 51.2 | 2.7° (23 probes) | 6,702 (was 3,452) |
| Leung_NMCNR | 10 (2,127–3,296) | 9 plateau (f_c/10 at 7.96–9.49 dB); node 13 passes | seed 2, node 13, 2,333 | 12.6 / 6.45 / −5.20 | 64.1 | 32° (16 probes) | 2,333 (was 1,390) |

## 5. Per-circuit table

design0 is read at the record build: FOML + FOMS, limits met out of 11, and the limits it violates.

CPU-s per call is the mean / median over every stored episode and finish call of the circuit, on the solver of
record. The 40-call episode cost is 40 × mean.

### Held-out

ordinary is attempt A's first 11/11 design (its A line in brackets). "v4 rule" is shown for information only.

| Circuit | CL (pF) | design0 FOML+FOMS | design0 limits met | design0 violates | ordinary | v4 rule (info) | better | better from | CPU-s per call (mean / median) | 40-call episode (CPU-s) |
|---|---|---|---|---|---|---|---|---|---|---|
| Sau_CFCC | 500 | 11,748 | 3/11 | PM_min, gain, Ts, PSRR+, PSRR−, CMRR, vn, vos | 2,170 (A 32) | none feasible | 13,385 | finish call 110 | 25.6 / 25.8 | 1,025 |
| Peng_ACBC | 500 | 982 | 5/11 | gain, Ts, PSRR+, PSRR−, CMRR, vos | 357.2 (A 13) | none feasible | 20,334 | finish call 787 | 29.7 / 29.4 | 1,187 |
| Peng_IAC | 150 | 10,008 | 9/11 | PM_min, vos | 596.5 (A 3) | 6,986 | 12,130 | cs3 seed 1, node 36 | 40.0 / 41.1 | 1,600 |
| Fan_SMC | 120 | 451 | 5/11 | gain, Ts, PSRR+, PSRR−, CMRR, vos | 416.1 (A 12) | 489.5 | 22,532 | finish call 1651 | 25.4 / 25.1 | 1,017 |

### Train

| Circuit | CL (pF) | design0 FOML+FOMS | design0 limits met | design0 violates | ordinary | v4 rule (info) | better | better from | CPU-s per call (mean / median) | 40-call episode (CPU-s) |
|---|---|---|---|---|---|---|---|---|---|---|
| Alfio_RAFFC | 500 | no objective | 2/11 | PM_min, PM_max, gain, Ts, PSRR+, PSRR−, CMRR, vos, TC | 870.1 (A 5) | none feasible | 6,694 | finish call 1546 | 28.4 / 28.7 | 1,137 |
| HoiLee_AFFC | 120 | 591 | 6/11 | PM_min, gain, Ts, PSRR+, CMRR | 1,497 (A 26) | none feasible | 6,702 | step-4 seed 1, node 31 | 30.4 / 29.7 | 1,215 |
| Leung_DFCFC1 | 100 | 1,044 | 5/11 | PM_min, Ts, PSRR+, PSRR−, CMRR, vos | 238.6 (A 1) | none feasible | 1,283 | finish call 16 | 26.7 / 28.8 | 1,066 |
| Leung_DFCFC2 | 100 | 446 | 10/11 | Ts | 487.9 (A 13) | none feasible | 3,627 | finish call 12 | 28.2 / 28.2 | 1,127 |
| Leung_NMCF | 100 | 614 | 4/11 | PM_min, gain, Ts, PSRR+, PSRR−, CMRR, vos | 205.8 (A 3) | none feasible | 1,646 | finish call 11 | 25.3 / 25.1 | 1,012 |
| Leung_NMCNR | 100 | 1,389 | 9/11 | PM_min, Ts | 128.2 (A 12) | none feasible | 2,333 | step-4 seed 2, node 13 | 27.6 / 27.6 | 1,104 |
| Qu2017_AZC | 18,000 | 84,022 | 6/11 | gain, Ts, PSRR+, PSRR−, vos | 48,408 (A 55) | none feasible | 117,293 | episode line 62 | 32.4 / 30.2 | 1,295 |
| Ramos_PFC | 130 | 617 | 9/11 | PM_min, Ts | 374.2 (A 5) | none feasible | 1,396 | finish call 451 | 25.4 / 25.9 | 1,017 |
| Yan_AZ | 15,000 | 193,854 | 9/11 | PM_min, Ts | 91,900 (A 14) | none feasible | 306,744 | finish call 1167 | 23.3 / 23.6 | 933 |

**v4 rule, for information.**

- **Fan_SMC.** Round 1 gave none; round 2 gave 1 of 40 feasible (489.5).
- **Peng_IAC.** Round 1 gave 1 of 41 feasible (6,986).
- **The other 11.** Neither round gave a feasible sizing (81 each). The best sizing met:

  | Circuit | Most limits met | Limits most often missed (count of 81) |
  |---|---|---|
  | CFCC | 9/11 | Ts 80, PSRR+ 79, vos 79, CMRR 74 |
  | ACBC | 9/11 | Ts 81, PSRR+ 79, vos 78, CMRR 72 |
  | RAFFC | 5/11 | gain, Ts, PSRR+ and CMRR 81 each |
  | AFFC | 9/11 | Ts 81, PSRR+ 77, vos 76, CMRR 68 |
  | DFCFC1 | 10/11 | vos 80, Ts 79, PSRR+ 71, PSRR− 54 |
  | DFCFC2 | 10/11 | Ts 77, PSRR+ 60, vos 59, PSRR− 49 |
  | NMCF | 9/11 | Ts 81, PSRR+ 79, CMRR 75, vos 74 |
  | NMCNR | 10/11 | Ts 81, PM_min 47, PM_max 20, PSRR+ 14 |
  | AZC | 10/11 | Ts 81, PSRR+ 73, PSRR− 73, vos 71 |
  | PFC | 10/11 | Ts 79, PM_min 76 |
  | AZ | 9/11 | Ts 81, PM_min 69, vos 33, PSRR+ 22 |

## 6. Cost per call

**Per call.** Every stored episode and finish call of the circuit on the solver of record (CPU-s as `sor.py` records
them, ngspice included):

- mean per circuit 23.3 (AZ) to 40.0 (IAC) CPU-s;
- median per circuit 23.6 to 41.1 CPU-s;
- the longest stored call is 250 s wall (AZC finish).

**Per 40-call episode.** 40 × mean = 933–1,600 CPU-s per circuit, i.e. 0.26–0.44 CPU-h.

| Split | 40-call episodes, sum over the split | Per episode on average |
|---|---|---|
| held-out | 4,829 CPU-s (1.34 CPU-h) | 1,207 CPU-s |
| train | 9,906 CPU-s (2.75 CPU-h) | 1,101 CPU-s |

**Wall time.** A call runs its ngspice decks partly in parallel. Over the 26,787 stored calls, the median call takes
20.6 s wall for 28.5 CPU-s (CPU/wall 1.34).

## 7. Module

- **Code.** `dopt/families/t1pub_analog/env.py`, registry `T1pub_analog`, alias `T1pub`. It replaces `T1_analog` and
  uses the same `FamilyEnv` interface.
- **Solve.** `_solve` calls `sor.solve(A, P, CL)` unchanged. The constraints are the 11 Eq. 5 limits; the objective is
  FOML + FOMS, direction max.
- **Verbs.** SET_W, SET_L and SET_M (per transistor), SET_BIAS (µA), SET_CC (pF), SET_RZ (kΩ) and MATCH. A value
  outside the Eq. 7 box is refused, never clipped.
- **Prompt text.** The v4 T1 brief template: brief, netlist, device groups, bias/capacitors/resistors, ranges,
  testbench, objective, requirements, solver. The objective and the requirements are written as the paper states
  Eq. 3 and Eq. 5.
- **Reading.** The operating point of the unity buffer, the DC/AC/noise/transient metrics, the objective, and each
  limit with its margin.

## 8. Files and compute

### Records

- **Problems.** `/trace/scratch/biosimmlab/wxu2/dopt/data/families/t1pub_v1/heldout.jsonl` (4) and `train.jsonl` (9).
- **Fields.** Every record carries:
  - `reading0`, `design0_rule` and `design0_clamped`;
  - `witnesses_private.{ordinary,better}` and `ordinary_rule`;
  - `ordinary_v4_rule`, for information.

  Three records also carry `better_previous`: Peng_IAC (7,708), HoiLee_AFFC (3,452) and Leung_NMCNR (1,390).
- **Earlier copies.**
  - before the ordinary change: `{heldout,train}.v4ord.jsonl`;
  - train before the step-4 designs: `train.pre_s4.jsonl`.
- **Relabel reports.**
  - `relabel_report.json`: the cs3 readings and the per-circuit ordinary;
  - `s4relabel_report.json`: the 26 step-4 readings.
- **Relabel code.** In `t1pub_build/`:
  - `t1_relabel.py`, with the two cs3 designs in `cs3_best_two.json`;
  - `t1_s4relabel.py`, with the 26 step-4 designs in `s4train_above.json`.
- **Per-circuit walk.** Every walked candidate with its reading (AC shape, PM step), and the ordinary pools:
  `{heldout,train}_build.json` in the same folder.

### Builder

- **Code.** `t1pub_build/t1_build.py`, with `t1_page.py` (tables) and `show_walk.py` (walk listing). The trace copy is
  `/trace/scratch/biosimmlab/wxu2/dopt/t1pubfam_20261213/`.
- **Stored designs read.** `agfeas_20261211/obj/logs/<amp>.jsonl` and `obj/finish/<amp>_slsqp.jsonl`.
- **No new search.** New solves only re-read stored designs: AC shapes, FD probes around candidates that never were a
  batch base, design0, and the ordinary pools.

### Compute

- **Where.** trace, inside our T2 label allocations, as overlap steps: no extra cores.
- **held-out.** 40 processes in job 787020, 01:51–02:04.
- **train.** 48 processes in job 787019, 02:11–02:45, 1,516 solves.
