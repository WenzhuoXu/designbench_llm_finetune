# T1pub family: AnalogGym amplifiers as published, 2026-12-13

## Results

- **What exists.** 13 problems, one per released AnalogGym amplifier:
  - module `dopt/families/t1pub_analog`, registry `T1pub_analog`, alias `T1pub`;
  - files on trace: `/trace/scratch/biosimmlab/wxu2/dopt/data/families/t1pub_v1/{heldout,train}.jsonl`.
- **Split.** 4 held-out (Sau_CFCC, Peng_ACBC, Peng_IAC, Fan_SMC) and 9 train, by the rule in section 2.
- **design0.** The repository's released sizing on all 13 circuits, clamped to the Eq. 7 box. It is infeasible on all
  13.
- **better.** It exists on all 13.
  - On 7 circuits it is the stored finished or episode best as the EQ5 page reports it.
  - On 6 circuits the stored values above it rest on a §4.5 reading and are not used: ACBC, IAC, AFFC, NMCNR, AZC, PFC
    (section 4).
- **ordinary.** The v4 T1 rule that v4.1 keeps gives a feasible sizing on 2 of 13 circuits only: Fan_SMC (489.5) and
  Peng_IAC (6,986).
  - On the other 11, none of the 81 sizings meets all 11 limits. Ts < 1 µs fails in 77–81 of the 81 on every one.
  - Those 11 records carry no `ordinary` witness, so `dopt/score.py` (which reads `witnesses_private["ordinary"]`)
    cannot score them as written.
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

**Rule.** v4.1 keeps v4's ordinary witness (`dopt/families/REPORT.md`, "Problem set v4.1"). The v4 T1 rule is
`t1_analog/env.py` `_make`:

1. **Round 1.** The released sizing, plus 40 sizings log-uniform within ×/÷3 of it (L within ×/÷√3), clipped to the
   box. Values are kept to 4 significant figures, and integers are rounded.
2. **Round 2.** Only if no round-1 sizing is feasible: 40 more within ×/÷2, with every capacitor multiplied by 2–10.
3. **Choice.** The best feasible sizing under Eq. 5, ranked by FOML + FOMS.

**Seed.** The sampling seed is sha256("T1pub|ordinary|" + circuit).

**Change from v4.** v4 set the specification inside the chosen sizing's performance. With the published limits fixed,
that step does not apply, and the rule can return no feasible sizing.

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
| IAC | 11 | hover, 1.5 f_c above −1.76 dB | finish call 19 at 7,708 (1.5 f_c at −1.78 dB) |
| AFFC | 232 | plateau | episode line 124 at 3,452 |
| NMCNR | 147 | plateau | episode line 41 at 1,390 |
| AZC | 38 | hover | episode line 62 at 117,293 |
| PFC | 61 | plateau | finish call 451 at 1,396 |

**Where it did not apply.** On the other seven the label is the EQ5 page's finished best: CFCC, SMC, RAFFC, DFCFC1,
DFCFC2, NMCF and AZ.
## 5. Per-circuit table

design0 is read at the record build: FOML + FOMS, limits met out of 11, and the limits it violates.

CPU-s per call is the mean / median over every stored episode and finish call of the circuit, on the solver of
record. The 40-call episode cost is 40 × mean.

### Held-out

| Circuit | CL (pF) | design0 FOML+FOMS | design0 limits met | design0 violates | ordinary | better | better from | CPU-s per call (mean / median) | 40-call episode (CPU-s) |
|---|---|---|---|---|---|---|---|---|---|
| Sau_CFCC | 500 | 11,748 | 3/11 | PM_min, gain, Ts, PSRR+, PSRR−, CMRR, vn, vos | none feasible | 13,385 | finish call 110 | 25.6 / 25.8 | 1,025 |
| Peng_ACBC | 500 | 982 | 5/11 | gain, Ts, PSRR+, PSRR−, CMRR, vos | none feasible | 20,334 | finish call 787 | 29.7 / 29.4 | 1,187 |
| Peng_IAC | 150 | 10,008 | 9/11 | PM_min, vos | 6,986 | 7,708 | finish call 19 | 40.0 / 41.1 | 1,600 |
| Fan_SMC | 120 | 451 | 5/11 | gain, Ts, PSRR+, PSRR−, CMRR, vos | 489.5 | 22,532 | finish call 1651 | 25.4 / 25.1 | 1,017 |

### Train

| Circuit | CL (pF) | design0 FOML+FOMS | design0 limits met | design0 violates | ordinary | better | better from | CPU-s per call (mean / median) | 40-call episode (CPU-s) |
|---|---|---|---|---|---|---|---|---|---|
| Alfio_RAFFC | 500 | no objective | 2/11 | PM_min, PM_max, gain, Ts, PSRR+, PSRR−, CMRR, vos, TC | none feasible | 6,694 | finish call 1546 | 28.4 / 28.7 | 1,137 |
| HoiLee_AFFC | 120 | 591 | 6/11 | PM_min, gain, Ts, PSRR+, CMRR | none feasible | 3,452 | episode line 124 | 30.4 / 29.7 | 1,215 |
| Leung_DFCFC1 | 100 | 1,044 | 5/11 | PM_min, Ts, PSRR+, PSRR−, CMRR, vos | none feasible | 1,283 | finish call 16 | 26.7 / 28.8 | 1,066 |
| Leung_DFCFC2 | 100 | 446 | 10/11 | Ts | none feasible | 3,627 | finish call 12 | 28.2 / 28.2 | 1,127 |
| Leung_NMCF | 100 | 614 | 4/11 | PM_min, gain, Ts, PSRR+, PSRR−, CMRR, vos | none feasible | 1,646 | finish call 11 | 25.3 / 25.1 | 1,012 |
| Leung_NMCNR | 100 | 1,389 | 9/11 | PM_min, Ts | none feasible | 1,390 | episode line 41 | 27.6 / 27.6 | 1,104 |
| Qu2017_AZC | 18,000 | 84,022 | 6/11 | gain, Ts, PSRR+, PSRR−, vos | none feasible | 117,293 | episode line 62 | 32.4 / 30.2 | 1,295 |
| Ramos_PFC | 130 | 617 | 9/11 | PM_min, Ts | none feasible | 1,396 | finish call 451 | 25.4 / 25.9 | 1,017 |
| Yan_AZ | 15,000 | 193,854 | 9/11 | PM_min, Ts | none feasible | 306,744 | finish call 1167 | 23.3 / 23.6 | 933 |

**ordinary, per circuit.**

- **Fan_SMC.** Round 1 gave none; round 2 gave 1 of 40 feasible (489.5).
- **Peng_IAC.** Round 1 gave 1 of 41 feasible (6,986).
- **The other 11.** Neither round gives a feasible sizing (81 each). Ts fails in 77–81 of 81 on every circuit. The
  best sizing meets:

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
- **Fields.** Each record carries `reading0`, `design0_rule`, `design0_clamped` and `witnesses_private.better`.
  `witnesses_private.ordinary` is there on Fan_SMC and Peng_IAC only.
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
