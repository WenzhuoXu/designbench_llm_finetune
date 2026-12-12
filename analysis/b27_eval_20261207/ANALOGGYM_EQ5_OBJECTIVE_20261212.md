# AnalogGym Eq. 5 objective (FOML + FOMS) on the T1 solver of record, 2026-12-12

Order: coordinator, 12-11 22:30, five steps. All five are done; this is the report after step 4, with the step-5
numbers. The file sits beside `ANALOGGYM_FEASIBILITY_20261211.md` at the worktree path. Logs are on trace under
`/trace/scratch/biosimmlab/wxu2/dopt/agfeas_20261211/obj/`. Limits, loads and the variable box are those of the
feasibility report, unchanged.

## Results

FOML + FOMS per stage. A design counts only if it meets all 11 limits, has an objective, and its output does not
oscillate (peak-to-peak over 351–401 µs < 1e-3 mV). "On record" is the best design on record before this work
(section 2); none of those was searched for the objective. The 11 limits at every stage are in Appendix A.

| Circuit | CL pF | Clamped default (infeasible) | First feasible (calls from call 0) | Episode best | Finished best | Finished / episode | On record | Finished / Table 6 sum |
|---|---|---|---|---|---|---|---|---|
| NMCF | 100 | 614 | 206 (3) | 1,645 | 1,646 | 1.00 | 402 | 6.33 |
| NMCNR | 100 | 1,389 | 129 (2) | 3,029 | 6,969 | 2.30 | 336 | 31.7 |
| DFCFC1 | 100 | 1,044 | 810 (4) | 1,283 | 1,283 | 1.00 | 427 | 2.57 |
| DFCFC2 | 100 | 446 | 749 (2) | 3,616 | 3,627 | 1.00 | 488 | 2.59 |
| RAFFC | 500 | none (no SR, no GBW) | 870 (8) | 4,957 | 6,694 | 1.35 | 2,325 | 3.35 |
| SMC | 120 | 451 | 459 (2) | 8,825 | 22,532 | 2.55 | 2,420 | 37.6 |
| AFFC | 120 | 591 | 1,704 (4) | 3,869 | 18,081 | 4.67 | 4,377 | 13.9 |
| ACBC | 500 | 982 | 730 (2) | 4,973 | 20,767 | 4.18 | 1,552 | 51.9 |
| IAC | 150 | 10,008 | 769 (2) | 7,721 | 17,091 | 2.21 | 1,381 | 8.55 |
| PFC | 130 | 617 | 374 (2) | 1,175 | 1,435 | 1.22 | 1,161 | 9.57 |
| CFCC | 500 | 11,748 | 2,801 (3) | 11,429 | 13,385 | 1.17 | 4,538 | 2.23 |
| AZ | 15,000 | 193,854 | 100,706 (2) | 165,244 | 306,744 | 1.86 | 96,930 | 3.05 |
| AZC | 18,000 | 84,022 | 46,517 (2) | 134,170 | 134,310 | 1.00 | 48,410 | 2.07 |

- The clamped defaults fail limits. Their objectives are large where they run at very low power (IAC, AZ, AZC), and
  they are not design results.
- **Table 6 sum** is the paper's FOML + FOMS baseline for the circuit. The paper gives it at worst-case PVT under
  other limits (Ts 5 µs, vos 0.1 mV), so the ratio shows scale only.
- Round 1 of every episode started from the feasibility study's attempt-A design (3.1). So the default →
  first-feasible part takes 2 to 8 calls here.

Calls, CPU time, and how the local finish ended:

| Circuit | Episode calls | Episode CPU-h | Finish calls | Finish CPU-h | SLSQP end (iterations) | End point: objective, limits met | End ripple mV | Box edges at finished best |
|---|---|---|---|---|---|---|---|---|
| NMCF | 360 | 2.62 | 2,230 | 15.57 | 9, iteration limit (100) | 2,327, 9/11 | 0 | 7 |
| NMCNR | 282 | 2.19 | 654 | 4.99 | 0, converged (34) | 6,848, 11/11 | 0 | 0 |
| DFCFC1 | 103 | 0.66 | 2,744 | 20.42 | 9, iteration limit (100) | 3,056, 8/11 | 0 | 12 (+1 M) |
| DFCFC2 | 225 | 1.71 | 2,460 | 19.30 | 9, iteration limit (100) | 10,097, 8/11 | 1e-05 | 7 (+1 M) |
| RAFFC | 152 | 1.12 | 1,709 | 13.57 | 8, line search (66) | 6,938, 9/11 | 0 | 1 (+2 M) |
| SMC | 470 | 3.53 | 1,678 | 11.64 | 0, converged (83) | 22,532, 11/11 | 0 | 4 |
| AFFC | 356 | 3.32 | 2,728 | 22.70 | 9, iteration limit (100) | 31,154, 8/11 | 0 | 0 |
| ACBC | 417 | 3.67 | 2,672 | 21.80 | 8, line search (91) | 35,679, 10/11 | 2e-05 | 2 |
| IAC | 157 | 1.60 | 1,047 | 11.77 | 8, line search (40) | 21,455, 9/11 | 2.9 | 0 |
| PFC | 154 | 1.00 | 548 | 3.96 | 0, converged (23) | 1,424, 11/11 | 1e-05 | 0 (+2 M) |
| CFCC | 171 | 1.15 | 1,435 | 10.29 | 8, line search (57) | 40,248, 8/11 | 0 | 7 (+2 M) |
| AZ | 301 | 1.87 | 1,237 | 8.10 | 8, line search (41) | 409,088, 9/11 | 0.092 | 0 |
| AZC | 160 | 1.26 | 2,337 | 21.21 | 8, line search (72) | 808,222, 9/11 | 0.16 | 1 (+1 M) |
| all | 3,308 | 25.70 | 23,479 | 185.32 | | | | |

How to read this table:
- **SLSQP end:** status 8 is scipy's "positive directional derivative for linesearch".
- **End point:** where SLSQP stopped, which is not the finished best. The finished best is the best non-oscillating
  feasible call of the run.
- **End ripple:** the end point's peak-to-peak over 351–401 µs. Every finished best has at most 6e-05 mV.
- **Box edges:** continuous variables at an edge of the Eq. 7 box. "+M" counts held integer multipliers at an edge.

Findings:
- **The local finish raised the objective on 9 of 13 circuits.** It reached 1.17× to 4.67× the episode best. On NMCF,
  DFCFC1, DFCFC2 and AZC its best is one FD probe from the start, a gain of 0.3 % or less (4.4).
- **SR does not stop SLSQP anywhere.** Ts does. It moves in steps, and PM and GBW jump on several circuits. So
  SLSQP's linearised limits do not predict the next point. Almost no iterate is feasible, and 10 of 13 runs end at
  status 8 or 9 (4.4).
- **Some gains rest on AC readings near 0 dB.**
  - NMCNR, AFFC and PFC: the open-loop gain sits on a plateau just above 0 dB before the crossing.
  - IAC and AZC: the gain hovers just below 0 dB after the crossing.
  - The values stand as the solver of record defines them. 4.5 shows where each rests.
- **CPU-hours on 72 cores**, at the median CPU-s per call measured here:
  - (a) 30 runs × 2,500·D calls: 224,499 CPU-h, 129.9 days.
  - (b) 800,000 calls per problem: 82,020 CPU-h, 47.5 days.
  - That search was not started (section 5).

## 1. Solver of record (step 1)

### 1.1 Definition

`obj/sor.py` wraps `agfeas_eval.evaluate`, the same benches as the feasibility report (AnalogGym commit 0a9d1390,
ngspice 44.2, sky130 tt from the repository's zip). Per call it runs four decks:

| Deck | Setting |
|---|---|
| DC | Temperature sweep −40 to 125 °C at 1 °C. Only the xop5 buffer is in the deck. Power and vos are read at 25 °C. |
| AC | `ac dec 10 0.1 1G`. Gain, CMRR, PSRR+ and PSRR− at 0.1 Hz; GBW and PM at the first 0 dB crossing. |
| Noise | vn = `onoise_total` of xop5 over 0.1 Hz to 1 GHz, the output-noise reading. |
| Transient | `TB_Amplifier_Tran.cir` unchanged (0.3 → 0.5 V at 1 µs, back at 201 µs, stop at 401 µs), run as `tran 2n 4.01e-4 0 2n`. That is a 2 ns maximum internal step with every internal point written, the `osc_check.py` setting; about 200,500 points per call. |

Further rules:
- **Area:** the formula at `perf_extraction_amp.py` lines 196–220.
- **Variable box:** paper Eq. 7, with W ≥ 0.42 µm and L ≥ 0.15 µm.
- **Limits:** paper Eq. 5, 11 of them.
- **Objective:** FOML + FOMS, with FOML = SR [V/µs] · CL [pF] / P [mW] and FOMS = GBW [MHz] · CL [pF] / P [mW].
- **Feasibility:** a call is feasible when all 11 limits hold and the objective exists, which needs SR, GBW and P > 0.
- **Logged on every call:** the output's peak-to-peak over 351–401 µs (the ripple reading), the number of
  duplicated time points, and the call's CPU seconds (children's rusage). A 151–201 µs window is logged too; it
  ends at the 201 µs input edge and is not a ripple reading.

### 1.2 Slew rate and settling time: the upstream definition

The source is `AnalogGym/Amplifier/perf_extraction_amp.py` at 0a9d1390.

`analyze_amplifier_performance`, lines 10–82:
- **Step edges** (lines 16–25): t0 and t1 are the samples just before the input's rising and falling steps.
- **Segments** (lines 75–79): the rising segment is [t0, t1], the falling segment is [t1, end].
- **Per-segment slope** (lines 49–54): the target is the step midpoint, 0.4 V. The slope is `np.gradient(vout, t)`
  at the first sample of the segment whose vout is ≥ the target. If no such sample exists the slope is NaN.
- **Per-segment settling** (lines 34–38, 57–68): the first sample after which |vout / v_final − 1| < d0 holds to the
  end of the segment. d0 = 0.01, set at line 120.

`get_tran_stable_meas`, lines 118–169:
- Absolute values of both slopes (lines 133–134).
- **SR = min(SR_rise, SR_fall)** (line 156). If either slope is NaN, SR = −d_settle, a penalty value (lines
  153–154).
- **Ts = max(rise, fall)** (line 162).

**The bench's own `.meas` defines a different quantity.** `TB_Amplifier_Tran.cir` lines 55–63 define
sr = 0.1 V divided by the time from the 1 µs edge to the 0.4 V crossing: an average over the delay plus half the
swing. The extraction script is the source here, and the `.meas` value is not used.

**What the script's rule does on the falling edge.** The test `vout ≥ midpoint` (line 50) is not mirrored for the
falling edge. So it is already true at the first sample of the falling segment, where the output still sits at
0.5 V. SR_fall is therefore the forward difference between the sample at the input's falling instant and the next
sample. ngspice writes that breakpoint twice: every call in step 2 has 10 duplicated time points. So SR_fall comes
out as:
- **±inf** when the output differs between the two copies. Then the minimum returns the rising-edge slope.
- **NaN** when the two copies are equal. Then upstream returns its penalty value. Here that call has no slew rate,
  so no objective, so it is infeasible.

Count in the 58 step-2 calls:

| SR_fall | Calls |
|---|---|
| inf | 56 |
| NaN | 1: RAFFC's default, which has no 0 dB crossing and no slew rate at all |
| finite | 1: PFC's default, which oscillates |

**So, in practice, FOML on this solver uses the rising-edge slope at the 0.4 V crossing.** This is taken
unchanged from the upstream code.

**Peng_ACBC B on the 1 µs bench.** That bench is the feasibility study's. There, the two output samples at the
input's falling instant were equal. The fall slope was 0/0 = NaN, so the design had no slew rate and no objective.
On the solver of record the same design's fall term is inf. SR is then the rise slope, 0.916 V/µs, and the
objective is 1,552.

**One-call reference:** NMCF attempt-A design (obj log line 0), 13.1 s wall and 17.6 s CPU. At 2 ns, SR is
0.789 V/µs; the 1 µs bench gave 0.725.

## 2. Re-solves on the solver of record (step 2)

Best objective on record per circuit before this work, against the paper's Table 6 FOML + FOMS baseline. None of
these designs was searched for the objective.

| Circuit | Best on record (design) | Ratio to Table 6 sum |
|---|---|---|
| NMCF | 402 (B call 585) | 1.55 |
| NMCNR | 336 (B best) | 1.53 |
| DFCFC1 | 427 (B call 861) | 0.85 |
| DFCFC2 | 488 (A) | 0.35 |
| RAFFC | 2,325 (B best) | 1.16 |
| SMC | 2,420 (B call 288) | 4.03 |
| AFFC | 4,377 (B best) | 3.37 |
| ACBC | 1,552 (B best) | 3.88 |
| IAC | 1,381 (B call 526) | 0.69 |
| AZC | 48,410 (A) | 0.74 |
| PFC | 1,161 (B best) | 7.74 |
| CFCC | 4,538 (B best) | 0.76 |
| AZ | 96,930 (A line 17) | 0.96 |

58 calls:
- the 13 clamped defaults;
- 22 distinct feasible attempt-A parameter sets from `logs/A_<amp>.jsonl`;
- 23 distinct feasible attempt-B calls from `B/<amp>/calls.jsonl`, which include each B best.

The calls ran 20 at a time on 24 cores of trace123. Script: `obj/resolve_all.py`. Records:
`obj/resolve/resolve.jsonl`. Tables: `obj/resolve/step2_tables.md`.

**Per design: limits, objective factors, objective.** "Limits failed" lists each failed limit once (PM covers both PM limits). "/ T6 sum" is the objective divided by the paper's Table 6 FOML + FOMS baseline. An infeasible default can carry a large objective because it runs at very low power while failing settling or PM.

| Circuit | CL | Design | Feasible | Limits failed | SR V/us (edge) | GBW MHz | P mW | FOML | FOMS | FOML+FOMS | / T6 sum |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Leung_NMCF | 100 pF | default (clamped) | no | CMRR, PM, PSRR+, PSRR-, Ts, gain, vos | 0.6382 (rise) | 1.74 | 0.3873 | 164.8 | 449.4 | 614.2 | 2.36 |
| Leung_NMCF | 100 pF | A line 3 | yes | none | 0.789 (rise) | 2.572 | 1.633 | 48.31 | 157.5 | 205.8 | 0.792 |
| Leung_NMCF | 100 pF | B call 585 | yes | none | 2.915 (rise) | 4.866 | 1.937 | 150.5 | 251.2 | 401.7 | 1.55 |
| Leung_NMCF | 100 pF | B call 68 (B best) | yes | none | 1.856 (rise) | 3.813 | 2.626 | 70.69 | 145.2 | 215.9 | 0.83 |
| Leung_NMCNR | 100 pF | default (clamped) | no | PM, Ts | 0.2639 (rise) | 1.28 | 0.1111 | 237.5 | 1152 | 1389 | 6.31 |
| Leung_NMCNR | 100 pF | A line 12 | yes | none | 0.4326 (rise) | 1.473 | 1.487 | 29.09 | 99.09 | 128.2 | 0.583 |
| Leung_NMCNR | 100 pF | B call 43 (B best) | yes | none | 0.623 (rise) | 1.349 | 0.5863 | 106.3 | 230.1 | 336.4 | 1.53 |
| Leung_DFCFC1 | 100 pF | default (clamped) | no | CMRR, PM, PSRR+, PSRR-, Ts, vos | 0.9377 (rise) | 3.197 | 0.396 | 236.8 | 807.3 | 1044 | 2.09 |
| Leung_DFCFC1 | 100 pF | A line 1 | yes | none | 1.527 (rise) | 2.472 | 1.675 | 91.12 | 147.5 | 238.6 | 0.477 |
| Leung_DFCFC1 | 100 pF | A line 2 | yes | none | 2.433 (rise) | 4.217 | 1.648 | 147.6 | 255.9 | 403.6 | 0.807 |
| Leung_DFCFC1 | 100 pF | A line 3 | yes | none | 1.398 (rise) | 2.417 | 1.648 | 84.87 | 146.7 | 231.5 | 0.463 |
| Leung_DFCFC1 | 100 pF | A line 4 | yes | none | 1.345 (rise) | 2.329 | 1.648 | 81.62 | 141.3 | 222.9 | 0.446 |
| Leung_DFCFC1 | 100 pF | B call 140 (B best) | yes | none | 0.9578 (rise) | 1.683 | 1.793 | 53.43 | 93.86 | 147.3 | 0.295 |
| Leung_DFCFC1 | 100 pF | B call 861 | yes | none | 0.8097 (rise) | 1.383 | 0.5131 | 157.8 | 269.5 | 427.3 | 0.855 |
| Leung_DFCFC2 | 100 pF | default (clamped) | no | Ts | 0.3229 (rise) | 1.59 | 0.4285 | 75.34 | 371.1 | 446.4 | 0.319 |
| Leung_DFCFC2 | 100 pF | A line 13 | yes | none | 0.7935 (rise) | 1.76 | 0.5233 | 151.6 | 336.3 | 487.9 | 0.349 |
| Leung_DFCFC2 | 100 pF | B call 547 (B best) | yes | none | 0.8779 (rise) | 1.562 | 0.8517 | 103.1 | 183.5 | 286.5 | 0.205 |
| Alfio_RAFFC | 500 pF | default (clamped) | no | CMRR, PM, PSRR+, PSRR-, TC, Ts, gain, vos, objective: no slew rate, no GBW | - (-) | - | 0.3176 | - | - | - | - |
| Alfio_RAFFC | 500 pF | A line 5 | yes | none | 0.7683 (rise) | 2.03 | 1.608 | 238.9 | 631.2 | 870.1 | 0.435 |
| Alfio_RAFFC | 500 pF | B call 1346 (B best) | yes | none | 1.173 (rise) | 1.077 | 0.4839 | 1212 | 1112 | 2325 | 1.16 |
| Fan_SMC | 120 pF | default (clamped) | no | CMRR, PSRR+, PSRR-, Ts, gain, vos | 1.607 (rise) | 2.073 | 0.9795 | 196.9 | 254 | 450.9 | 0.751 |
| Fan_SMC | 120 pF | A line 12 | yes | none | 0.7831 (rise) | 2.862 | 1.051 | 89.39 | 326.7 | 416.1 | 0.694 |
| Fan_SMC | 120 pF | B call 196 (B best) | yes | none | 1.511 (rise) | 3.274 | 0.4264 | 425.3 | 921.2 | 1346 | 2.24 |
| Fan_SMC | 120 pF | B call 283 | yes | none | 0.631 (rise) | 1.432 | 0.8893 | 85.15 | 193.2 | 278.4 | 0.464 |
| Fan_SMC | 120 pF | B call 288 | yes | none | 3.324 (rise) | 14.78 | 0.8976 | 444.4 | 1976 | 2420 | 4.03 |
| Fan_SMC | 120 pF | B call 519 | yes | none | 2.353 (rise) | 4.829 | 2.246 | 125.7 | 257.9 | 383.6 | 0.639 |
| Fan_SMC | 120 pF | B call 687 | yes | none | 0.9325 (rise) | 3.934 | 0.4247 | 263.5 | 1112 | 1375 | 2.29 |
| HoiLee_AFFC | 120 pF | default (clamped) | no | CMRR, PM, PSRR+, Ts, gain | 0.4175 (rise) | 1.669 | 0.4235 | 118.3 | 473 | 591.3 | 0.455 |
| HoiLee_AFFC | 120 pF | A line 26 | yes | none | 6.694 (rise) | 5.958 | 1.014 | 792.1 | 705 | 1497 | 1.15 |
| HoiLee_AFFC | 120 pF | A line 28 | yes | none | 6.513 (rise) | 5.462 | 1.014 | 770.7 | 646.3 | 1417 | 1.09 |
| HoiLee_AFFC | 120 pF | B call 5656 (B best) | yes | none | 6.564 (rise) | 22.11 | 0.786 | 1002 | 3375 | 4377 | 3.37 |
| Peng_ACBC | 500 pF | default (clamped) | no | CMRR, PSRR+, PSRR-, Ts, gain, vos | 0.1331 (rise) | 0.688 | 0.418 | 159.2 | 823 | 982.2 | 2.46 |
| Peng_ACBC | 500 pF | A line 13 | yes | none | 0.7598 (rise) | 1.684 | 3.42 | 111.1 | 246.1 | 357.2 | 0.893 |
| Peng_ACBC | 500 pF | A line 14 | yes | none | 0.54 (rise) | 0.9899 | 3.42 | 78.94 | 144.7 | 223.7 | 0.559 |
| Peng_ACBC | 500 pF | A line 15 | yes | none | 0.5376 (rise) | 0.9899 | 3.42 | 78.6 | 144.7 | 223.3 | 0.558 |
| Peng_ACBC | 500 pF | B call 2409 (B best) | yes | none | 0.9163 (rise) | 1.244 | 0.6961 | 658.1 | 893.7 | 1552 | 3.88 |
| Peng_IAC | 150 pF | default (clamped) | no | PM, vos | 0.8762 (rise) | 1.381 | 0.03384 | 3885 | 6123 | 1.001e+04 | 5 |
| Peng_IAC | 150 pF | A line 3 | yes | none | 0.9854 (rise) | 1.762 | 0.6909 | 213.9 | 382.6 | 596.5 | 0.298 |
| Peng_IAC | 150 pF | A line 4 | yes | none | 0.4625 (rise) | 0.8786 | 0.8683 | 79.89 | 151.8 | 231.7 | 0.116 |
| Peng_IAC | 150 pF | B call 197 (B best) | yes | none | 2.561 (rise) | 3.554 | 1.177 | 326.3 | 452.7 | 779 | 0.39 |
| Peng_IAC | 150 pF | B call 526 | yes | none | 2.052 (rise) | 4.494 | 0.711 | 432.9 | 948.2 | 1381 | 0.691 |
| Peng_IAC | 150 pF | B call 642 | yes | none | 0.919 (rise) | 1.483 | 0.8799 | 156.7 | 252.8 | 409.5 | 0.205 |
| Peng_IAC | 150 pF | B call 880 | yes | none | 1.275 (rise) | 3.029 | 0.5799 | 329.8 | 783.4 | 1113 | 0.557 |
| Qu2017_AZC | 18000 pF | default (clamped) | no | PSRR+, PSRR-, Ts, gain, vos | 0.004733 (rise) | 0.3501 | 0.07601 | 1121 | 8.29e+04 | 8.402e+04 | 1.29 |
| Qu2017_AZC | 18000 pF | A line 55 | yes | none | 0.9823 (rise) | 9.906 | 4.049 | 4367 | 4.404e+04 | 4.841e+04 | 0.745 |
| Ramos_PFC | 130 pF | default (clamped) | no | PM, Ts | 0.469 (fall) | 1.987 | 0.5172 | 117.9 | 499.3 | 617.2 | 4.11 |
| Ramos_PFC | 130 pF | A line 5 | yes | none | 0.8314 (rise) | 2.366 | 1.111 | 97.29 | 276.9 | 374.2 | 2.49 |
| Ramos_PFC | 130 pF | B call 112 | yes | none | 0.6095 (rise) | 1.521 | 1.292 | 61.31 | 153 | 214.3 | 1.43 |
| Ramos_PFC | 130 pF | B call 13 (B best) | yes | none | 1.463 (rise) | 3.145 | 0.5158 | 368.7 | 792.6 | 1161 | 7.74 |
| Ramos_PFC | 130 pF | B call 284 | yes | none | 1.581 (rise) | 3.347 | 1.525 | 134.8 | 285.3 | 420.1 | 2.8 |
| Ramos_PFC | 130 pF | B call 402 | yes | none | 2.345 (rise) | 6.057 | 1.563 | 195.1 | 503.8 | 698.8 | 4.66 |
| Sau_CFCC | 500 pF | default (clamped) | no | CMRR, PM, PSRR+, PSRR-, Ts, gain, vn, vos | 0.2756 (rise) | 5.846 | 0.2605 | 528.9 | 1.122e+04 | 1.175e+04 | 1.96 |
| Sau_CFCC | 500 pF | A line 32 | yes | none | 6.674 (rise) | 6.391 | 3.01 | 1109 | 1062 | 2170 | 0.362 |
| Sau_CFCC | 500 pF | B call 2516 (B best) | yes | none | 0.3555 (rise) | 2.911 | 0.36 | 493.8 | 4044 | 4538 | 0.756 |
| Yan_AZ | 15000 pF | default (clamped) | no | PM, Ts | 0.00508 (rise) | 0.6986 | 0.05445 | 1400 | 1.925e+05 | 1.939e+05 | 1.93 |
| Yan_AZ | 15000 pF | A line 14 | yes | none | 0.8651 (rise) | 1.283 | 0.3506 | 3.702e+04 | 5.488e+04 | 9.19e+04 | 0.914 |
| Yan_AZ | 15000 pF | A line 17 | yes | none | 1.054 (rise) | 1.229 | 0.3533 | 4.477e+04 | 5.216e+04 | 9.693e+04 | 0.964 |
| Yan_AZ | 15000 pF | A line 18 | yes | none | 0.9093 (rise) | 1.252 | 0.3741 | 3.646e+04 | 5.022e+04 | 8.668e+04 | 0.863 |

**Seconds per call, wall and CPU.** Wall time is with 20 calls in parallel on 24 cores. CPU is the sum over the four ngspice processes of a call; the 2 ns transient dominates.

| Circuit | calls | wall s median | p90 | max | CPU s median | p90 | max |
|---|---|---|---|---|---|---|---|
| Leung_NMCF | 4 | 16.1 | 20.7 | 22.5 | 16.3 | 16.5 | 16.6 |
| Leung_NMCNR | 3 | 16.8 | 22.0 | 23.3 | 17.5 | 17.7 | 17.7 |
| Leung_DFCFC1 | 7 | 16.5 | 19.6 | 20.9 | 17.6 | 17.7 | 17.9 |
| Leung_DFCFC2 | 3 | 18.3 | 18.8 | 18.9 | 17.8 | 18.9 | 19.2 |
| Alfio_RAFFC | 3 | 18.1 | 21.7 | 22.6 | 16.9 | 17.2 | 17.2 |
| Fan_SMC | 7 | 15.9 | 17.6 | 19.7 | 16.4 | 17.1 | 17.5 |
| HoiLee_AFFC | 4 | 19.7 | 21.2 | 21.5 | 20.3 | 20.4 | 20.4 |
| Peng_ACBC | 5 | 16.7 | 18.6 | 19.9 | 19.4 | 19.4 | 19.4 |
| Peng_IAC | 7 | 20.0 | 20.4 | 20.7 | 24.0 | 24.3 | 24.3 |
| Qu2017_AZC | 2 | 20.5 | 24.7 | 25.8 | 23.5 | 26.5 | 27.3 |
| Ramos_PFC | 6 | 13.7 | 15.3 | 16.5 | 16.3 | 17.0 | 17.3 |
| Sau_CFCC | 3 | 14.1 | 17.0 | 17.8 | 15.6 | 16.0 | 16.1 |
| Yan_AZ | 4 | 11.2 | 12.2 | 12.7 | 14.4 | 15.6 | 16.1 |
| all | 58 | 16.5 | 20.8 | 25.8 | 17.5 | 22.9 | 27.3 |

**Full metrics.** Ts is in µs; "ripple mV" is the output's peak-to-peak over 351–401 µs; "dup t" counts duplicated time points.

| Circuit | Design | PM | gain | Ts (rise/fall) us | PSRR+/- | CMRR | vn | vos | TC | area | ripple mV | dup t |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Leung_NMCF | default (clamped) | -60.08 | 96.63 | - (-/-) | -35.9/-59.15 | -36.51 | 0.264 | 0.923 | 25.4 | 93.32 | 358 | 10 |
| Leung_NMCF | A line 3 | 50.89 | 127.6 | 0.4406 (0.4226/0.4406) | -74.51/-79.13 | -82.26 | 0.139 | -0.29 | 1.13 | 175.7 | 0 | 10 |
| Leung_NMCF | B call 585 | 50.84 | 107.4 | 0.2546 (0.1606/0.2546) | -73.98/-94.83 | -73.06 | 0.0849 | 0.102 | 1.08 | 146.9 | 0 | 10 |
| Leung_NMCF | B call 68 (B best) | 64.05 | 107.3 | 0.5386 (0.3686/0.5386) | -62.04/-69.53 | -66.88 | 0.0734 | -0.403 | 0.215 | 159.3 | 0 | 10 |
| Leung_NMCNR | default (clamped) | -18.7 | 122.4 | - (-/-) | -78.57/-82.21 | -88.05 | 0.221 | -0.155 | 0.963 | 93.56 | 596 | 10 |
| Leung_NMCNR | A line 12 | 80.04 | 134.2 | 0.586 (0.5586/0.586) | -85.73/-87.92 | -98.9 | 0.0533 | -0.0946 | 0.577 | 346.1 | 0 | 10 |
| Leung_NMCNR | B call 43 (B best) | 87.72 | 116.4 | 0.6578 (0.5705/0.6578) | -73.43/-91.96 | -74.46 | 0.187 | 0.232 | 1.87 | 202.6 | 0 | 10 |
| Leung_DFCFC1 | default (clamped) | 10.16 | 122.9 | - (-/6.673) | -47.55/-53.21 | -53.95 | 0.182 | 2.58 | 20 | 152.3 | 1e-05 | 10 |
| Leung_DFCFC1 | A line 1 | 82.93 | 119.6 | 0.3425 (0.3226/0.3425) | -75.21/-77.26 | -88.99 | 0.224 | -0.498 | 5.29 | 175.7 | 0 | 10 |
| Leung_DFCFC1 | A line 2 | 68.95 | 119.7 | 0.2305 (0.2266/0.2305) | -75.21/-77.26 | -88.99 | 0.218 | -0.498 | 5.29 | 145.2 | 0 | 10 |
| Leung_DFCFC1 | A line 3 | 82.42 | 119.6 | 0.3405 (0.3266/0.3405) | -75.21/-77.26 | -88.99 | 0.213 | -0.498 | 5.29 | 175.6 | 0 | 10 |
| Leung_DFCFC1 | A line 4 | 85.72 | 119.6 | 0.3325 (0.3206/0.3325) | -75.21/-77.26 | -88.99 | 0.267 | -0.498 | 5.29 | 169.3 | 0 | 10 |
| Leung_DFCFC1 | B call 140 (B best) | 81.65 | 102.2 | 0.3906 (0.3686/0.3906) | -74.81/-74.29 | -94.41 | 0.162 | -0.108 | 5.55 | 118.1 | 1e-05 | 10 |
| Leung_DFCFC1 | B call 861 | 70.75 | 114.2 | 0.3686 (0.3686/0.3546) | -77.64/-78.43 | -100.5 | 0.147 | -0.259 | 1.82 | 233.6 | 0 | 10 |
| Leung_DFCFC2 | default (clamped) | 77.2 | 108.4 | 2.806 (2.806/0.3374) | -70.63/-79.25 | -67.81 | 0.281 | 0.0294 | 0.467 | 192.4 | 0 | 10 |
| Leung_DFCFC2 | A line 13 | 84.45 | 106.5 | 0.7376 (0.7376/0.3674) | -70.16/-80.41 | -67.73 | 0.42 | 0.0354 | 0.391 | 192.5 | 0 | 10 |
| Leung_DFCFC2 | B call 547 (B best) | 87.32 | 103.5 | 0.4646 (0.4066/0.4646) | -104.2/-78.95 | -78.01 | 0.689 | 0.228 | 1.07 | 103.8 | 1e-05 | 10 |
| Alfio_RAFFC | default (clamped) | - | -15.37 | - (-/-) | -12/-3.537 | -24.12 | 0.104 | -343 | 1.39e+03 | 114.2 | 0 | 10 |
| Alfio_RAFFC | A line 5 | 55.51 | 116.7 | 0.5806 (0.5806/0.3006) | -67.24/-89.34 | -67.91 | 0.139 | -0.00978 | 0.905 | 152.4 | 0 | 10 |
| Alfio_RAFFC | B call 1346 (B best) | 89.1 | 110 | 0.8426 (0.8426/0.7646) | -95.96/-106.6 | -101.9 | 0.125 | -0.209 | 1.37 | 187.7 | 0 | 10 |
| Fan_SMC | default (clamped) | 87.38 | 86.79 | - (-/-) | -34.8/-38.42 | -44.21 | 0.527 | -4.67 | 10.2 | 74.22 | 0 | 10 |
| Fan_SMC | A line 12 | 83.3 | 123.8 | 0.336 (0.3106/0.336) | -73.56/-77.9 | -81.73 | 0.434 | -0.267 | 1.37 | 233.4 | 0 | 10 |
| Fan_SMC | B call 196 (B best) | 80.32 | 100.8 | 0.2426 (0.2006/0.2426) | -90.94/-76.83 | -78.08 | 0.447 | 0.038 | 0.115 | 84.23 | 0 | 10 |
| Fan_SMC | B call 283 | 81.87 | 118 | 0.5366 (0.5186/0.5366) | -95.98/-89.96 | -95.33 | 0.446 | -0.0694 | 0.473 | 164.3 | 0 | 10 |
| Fan_SMC | B call 288 | 46 | 109.4 | 0.3924 (0.3026/0.3924) | -82.71/-82.55 | -106.3 | 0.245 | -0.176 | 1.69 | 86.72 | 0 | 10 |
| Fan_SMC | B call 519 | 57.33 | 104.3 | 0.1846 (0.1846/0.1686) | -66.69/-65.96 | -86.65 | 0.367 | -0.26 | 2.54 | 102.8 | 1e-05 | 10 |
| Fan_SMC | B call 687 | 84.98 | 126 | 0.4697 (0.4697/0.2573) | -66.98/-85.59 | -68.06 | 0.27 | 0.365 | 4.07 | 129.5 | 0 | 10 |
| HoiLee_AFFC | default (clamped) | 14.41 | 90.08 | 3.839 (2.851/3.839) | -39.24/-71.4 | -39.01 | 0.529 | -0.0163 | 20.3 | 151.1 | 0 | 10 |
| HoiLee_AFFC | A line 26 | 54.06 | 121.3 | 0.4026 (0.1686/0.4026) | -98.63/-102.8 | -94.04 | 0.131 | 0.0955 | 0.802 | 178.7 | 0 | 10 |
| HoiLee_AFFC | A line 28 | 65.96 | 121.3 | 0.3986 (0.1606/0.3986) | -98.63/-102.8 | -94.04 | 0.123 | 0.0955 | 0.802 | 184.7 | 0 | 10 |
| HoiLee_AFFC | B call 5656 (B best) | 63.51 | 102.4 | 0.3619 (0.1416/0.3619) | -68.23/-65.83 | -77.66 | 0.219 | -0.0779 | 1.94 | 252.9 | 0 | 10 |
| Peng_ACBC | default (clamped) | 62.02 | 94.16 | 3.309 (3.309/2.001) | -34.31/-48.18 | -36.26 | 0.279 | 2.31 | 18.3 | 118.9 | 0 | 10 |
| Peng_ACBC | A line 13 | 85.64 | 127.6 | 0.4406 (0.3926/0.4406) | -97.21/-107.9 | -94.8 | 0.143 | 0.0692 | 0.56 | 193.7 | 0 | 10 |
| Peng_ACBC | A line 14 | 87.58 | 127.4 | 0.7386 (0.6586/0.7386) | -97.21/-107.9 | -94.8 | 0.129 | 0.0692 | 0.56 | 250 | 0 | 10 |
| Peng_ACBC | A line 15 | 87.51 | 127.4 | 0.7386 (0.6586/0.7386) | -97.21/-107.9 | -94.8 | 0.128 | 0.0692 | 0.56 | 243.4 | 0 | 10 |
| Peng_ACBC | B call 2409 (B best) | 73.65 | 104.7 | 0.4726 (0.2986/0.4726) | -97.2/-98.75 | -90.12 | 0.286 | 0.414 | 5.97 | 178.4 | 0 | 10 |
| Peng_IAC | default (clamped) | 17.97 | 114 | 0.8746 (0.8746/0.1926) | -76.11/-80.05 | -84.56 | 0.357 | 0.56 | 3.39 | 77.87 | 0 | 10 |
| Peng_IAC | A line 3 | 87.06 | 131.5 | 0.4104 (0.2826/0.4104) | -99.56/-92.74 | -97.85 | 0.176 | 0.0101 | 0.705 | 195 | 1e-05 | 10 |
| Peng_IAC | A line 4 | 88.6 | 130.9 | 0.8324 (0.7466/0.8324) | -99.56/-92.74 | -97.85 | 0.169 | 0.0101 | 0.705 | 265.9 | 1e-05 | 10 |
| Peng_IAC | B call 197 (B best) | 84.72 | 106.8 | 0.2063 (0.1964/0.2063) | -72.16/-72.77 | -98.46 | 0.25 | -0.235 | 3.38 | 125.7 | 0 | 10 |
| Peng_IAC | B call 526 | 65.28 | 107.7 | 0.3246 (0.3246/0.1026) | -74.43/-72.98 | -88.3 | 0.141 | 0.0342 | 3.93 | 131.5 | 1e-05 | 10 |
| Peng_IAC | B call 642 | 69.57 | 105.8 | 0.3586 (0.3166/0.3586) | -91.18/-91.17 | -105.8 | 0.142 | -0.0958 | 1.35 | 139.7 | 0 | 10 |
| Peng_IAC | B call 880 | 87.72 | 127.8 | 0.4946 (0.4946/0.2286) | -82.19/-78.91 | -88.86 | 0.289 | -0.152 | 0.0881 | 93.27 | 0 | 10 |
| Qu2017_AZC | default (clamped) | 53.54 | 97.94 | - (-/15.32) | -28.45/-28.46 | -96.25 | 0.255 | -2.34 | 42.6 | 74.8 | 0 | 10 |
| Qu2017_AZC | A line 55 | 61.47 | 103.9 | 0.7115 (0.7115/0.6542) | -68.94/-70.13 | -85.67 | 0.374 | -0.242 | 28.7 | 143.9 | 0 | 10 |
| Ramos_PFC | default (clamped) | -53.39 | 133.7 | - (-/-) | -87.26/-88.08 | -108.6 | 0.0531 | -0.0846 | 0.749 | 309.8 | 323 | 10 |
| Ramos_PFC | A line 5 | 73.12 | 128 | 0.5846 (0.5426/0.5846) | -83.91/-85.19 | -101.6 | 0.0612 | -0.108 | 1.03 | 311.3 | 1e-05 | 10 |
| Ramos_PFC | B call 112 | 82.36 | 108 | 0.5006 (0.4446/0.5006) | -91.4/-82.35 | -85.45 | 0.156 | -0.0291 | 1.18 | 116.8 | 0 | 10 |
| Ramos_PFC | B call 13 (B best) | 45.38 | 106.5 | 0.3306 (0.3086/0.3306) | -90.08/-85.37 | -91.29 | 0.158 | -0.0285 | 0.827 | 233.2 | 0 | 10 |
| Ramos_PFC | B call 284 | 64.93 | 112.8 | 0.2606 (0.2606/0.2506) | -98.57/-86.52 | -88.47 | 0.0854 | -0.0399 | 0.294 | 222.3 | 0 | 10 |
| Ramos_PFC | B call 402 | 54.15 | 110.3 | 0.1426 (0.1426/0.1426) | -79.15/-104.6 | -79.88 | 0.218 | -0.299 | 1.83 | 83.62 | 1e-05 | 10 |
| Sau_CFCC | default (clamped) | 12.68 | 99.64 | - (-/-) | -26.83/-41.17 | -28.68 | 1.41 | 13 | 10.6 | 36.11 | 0.509 | 10 |
| Sau_CFCC | A line 32 | 53.68 | 112 | 0.2406 (0.1866/0.2406) | -89.46/-95.32 | -94.42 | 0.188 | 0.0364 | 0.217 | 96.3 | 0 | 10 |
| Sau_CFCC | B call 2516 (B best) | 76.36 | 103.9 | 0.6486 (0.6486/0.2543) | -72.73/-75.38 | -83.47 | 0.347 | 0.328 | 5.36 | 121.3 | 0 | 10 |
| Yan_AZ | default (clamped) | -32.49 | 149.1 | 39.66 (39.66/17.03) | -153.7/-149.8 | -153.9 | 0.186 | 0 | 0.000808 | 70.9 | 2.27 | 10 |
| Yan_AZ | A line 14 | 47.22 | 103 | 0.8394 (0.8394/0.833) | -80.12/-73.6 | -70.05 | 0.0962 | -0.293 | 8.4 | 123.2 | 0 | 10 |
| Yan_AZ | A line 17 | 48.43 | 101.4 | 0.9629 (0.9629/0.8612) | -78.35/-72.12 | -68.47 | 0.111 | -0.308 | 9.76 | 109.2 | 0 | 10 |
| Yan_AZ | A line 18 | 52.69 | 101.3 | 0.8696 (0.8646/0.8696) | -78.02/-72.07 | -68.33 | 0.11 | -0.314 | 10 | 123.2 | 0 | 10 |

## 3. Designer episodes (step 3)

### 3.1 How the episodes ran

- One episode per circuit on the solver of record, at the published load, in the Eq. 7 box, multipliers M integer.
  Records: `obj/logs/<amp>.jsonl` (phase `episode`); the moves of each round with their reasons are in
  `obj/moves/rNN.txt` and in each call's `note` field.
- **Call 0** is the clamped upstream default. It is infeasible on all 13 circuits.
- **Round 1 started from the feasibility study's attempt-A design**, not from the bare default: the attempt-A
  design itself (`A:N`, line N of `logs/A_<amp>.jsonl`) and variants of it (bias halved, output stage halved, Miller
  capacitors ×0.6 or ×0.4). Attempt A had reached that design from the clamped default by reasoned changes. So the
  default → first-feasible step of this episode takes 1 to 7 calls; the calls attempt A needed from the clamped
  default are in the table below.
- **AZ and AZC start from a feasible design reached through attempt B.** From the clamped default, both stalled in
  the feasibility study (AZ: a large-signal limit cycle of about 100 µs period; AZC: a 74 ns oscillation). Attempt A
  then started from B's best designs and closed the gain by reasoning. The episodes start from those A designs
  (A line 17 for AZ, A line 55 for AZC), as the order allows.
- **Each later round** is one batch of about 8 reasoned moves from the best non-oscillating feasible design so far.
  A feasible call whose output peak-to-peak over 351–401 µs is ≥ 1e-3 mV counts as oscillating and is never taken as
  a base or as the best.
- **The designer knew these circuits before the episodes.** The same designer built attempt A in the feasibility
  study and read every netlist then. That knowledge shaped round 1 and the moves.

| Circuit | Attempt A: calls from the clamped default to its first feasible design | Episode round 1 base |
|---|---|---|
| NMCF | 4 (A line 3) | A line 3 |
| NMCNR | 13 (A line 12) | A line 12 |
| DFCFC1 | 2 (A line 1) | A line 2 |
| DFCFC2 | 14 (A line 13) | A line 13 |
| RAFFC | 6 (A line 5) | A line 5 |
| SMC | 13 (A line 12) | A line 12 |
| AFFC | 27 (A line 26) | A line 26 |
| ACBC | 14 (A line 13) | A line 13 |
| IAC | 4 (A line 3) | A line 3 |
| PFC | 6 (A line 5) | A line 5 |
| CFCC | 33 (A line 32) | A line 32 |
| AZ | not from the default: A started from B's best | A line 17 |
| AZC | not from the default: A started from B's best | A line 55 |

### 3.2 Stop rule: two readings

The order: "stop a circuit when three successive reasoned changes fail to raise the objective".

- **Round reading (used):** one round is one reasoned change. A circuit stops after three successive rounds that do
  not raise the best objective. Any raise counts: the solver is deterministic.
- **Single-change reading:** each call is a change. The episodes would then have stopped much earlier, as below
  (`obj/seq3.py`).

| Circuit | Stop line, single-change reading | Best objective then | Episode best, round reading | Rounds |
|---|---|---|---|---|
| NMCF | 13 | 482 | 1,645 | 49 |
| NMCNR | 6 | 373 | 3,029 | 36 |
| DFCFC1 | 6 | 810 | 1,283 | 12 |
| DFCFC2 | 4 | 749 | 3,616 | 30 |
| RAFFC | 11 | 969 | 4,957 | 19 |
| SMC | 12 | 2,705 | 8,825 | 64 |
| AFFC | 6 | 1,704 | 3,869 | 47 |
| ACBC | 5 | 1,178 | 4,973 | 53 |
| IAC | 5 | 1,288 | 7,721 | 22 |
| PFC | 4 | 374 | 1,175 | 19 |
| CFCC | 5 | 2,801 | 11,429 | 22 |
| AZ | 4 | 100,706 | 165,244 | 37 |
| AZC | 6 | 65,235 | 134,170 | 19 |

### 3.3 Episode ends: active limits and why the objective cannot rise further

FOML + FOMS = (SR + GBW) · CL / P. At a fixed load, raising it needs more slew rate or bandwidth per unit of power.
The moves that do that lower the bias or output-stage current at a fixed Miller capacitance, or shrink the Miller
capacitance. Both move the non-dominant pole towards the crossover, which lowers PM, and both lengthen the settling
tail, which raises Ts. At every episode end, every move of the last three rounds that raised the objective broke
PM ≥ 45° or Ts < 1 µs (on AZ also |vos| < 0.5 mV, on AZC also vn < 1 mVrms).

"Last three rounds" counts the calls of the three rounds that did not raise the objective: how many of them came out
above the best objective, and which limits those calls failed (`obj/ep_notes.py`, `obj/out/ep_notes.md`).

| Circuit | Episode best | Limits at their bound at the best | Last three rounds: calls / above the best | Limits failed by the calls above the best |
|---|---|---|---|---|
| NMCF | 1,645 | PM 45.09°, Ts 0.975 µs | 23 / 9 | Ts 9, PM 6 |
| NMCNR | 3,029 | PM 45.02°, Ts 0.989 µs | 20 / 14 | PM 13, Ts 5 |
| DFCFC1 | 1,283 | Ts 0.957 µs (PM 46.1°) | 23 / 12 | Ts 12, PM 4 |
| DFCFC2 | 3,616 | PM 45.05°, Ts 0.999 µs | 23 / 9 | PM 8, Ts 3 |
| RAFFC | 4,957 | Ts 0.991 µs (PM 47.6°) | 22 / 15 | Ts 15 |
| SMC | 8,825 | PM 45.10° (Ts 0.42 µs) | 19 / 9 | PM 9 |
| AFFC | 3,869 | Ts 0.993 µs, PM 45.6° | 17 / 8 | Ts 8, PM 3 |
| ACBC | 4,973 | PM 45.01°, |vos| 0.46 mV | 23 / 5 | PM 5 |
| IAC | 7,721 | PM 45.28° | 16 / 11 | PM 11 |
| PFC | 1,175 | PM 45.19° | 22 / 8 | PM 8 |
| CFCC | 11,429 | Ts 0.985 µs (PM 47.2°) | 15 / 4 | Ts 4, PM 1 |
| AZ | 165,244 | PM 45.16°, |vos| 0.4998 mV, gain 100.3 dB | 24 / 19 | |vos| 18, PM 9 |
| AZC | 134,170 | PM 45.28°, Ts 0.997 µs, vn 0.93 mVrms | 23 / 7 (3 feasible but oscillating) | Ts 3, PM 2, vn 2 |

Per circuit, what the last rounds showed:
- **NMCF:** lower bias or a smaller Miller capacitor raises the objective but Ts goes to 1.13–1.26 µs; CAPACITOR_1 already
  sits at its lower box edge.
- **NMCNR:** PM and Ts bind together: higher points give PM 42–44.9° or Ts 1.37–1.41 µs.
- **DFCFC1:** Ts binds; all 12 higher calls failed Ts.
- **DFCFC2:** PM and Ts together.
- **RAFFC:** Ts alone; CAPACITOR_1 at its lower box edge.
- **SMC:** PM. In round 65, LOAD2 multiplier ×0.9 alone gave PM 48.4° at objective 8,615; LOAD2 ×0.9 with Miller ×0.97
  gave 9,064 at PM 44.9°. LOAD2 is an integer M, so the local finish cannot follow that direction.
- **AFFC:** Ts at 1.04–1.05 µs on the higher points, PM near 45.5°.
- **ACBC:** PM 45.0°; a shorter output L buys PM but lowers the objective.
- **IAC:** PM falls below 45° for Miller below ×1.0; CAPACITOR_1 at its lower box edge.
- **PFC:** PM.
- **CFCC:** Ts at 1.04–1.09 µs on the higher points.
- **AZ:** PM and |vos|: zero-nulling R or Miller ×1.1 reaches 168,000–170,000 but fails |vos|. No variable on a box
  edge.
- **AZC:** PM, Ts and vn; three higher calls were feasible but oscillating.

Box edges at the episode bests (variables at an edge of the Eq. 7 box; full lists in `obj/out/ep_notes.md`): most are
channel lengths at the 1 µm upper edge on bias mirrors, loads and output devices, and widths at the 10 µm upper edge.
Counts: NMCF 8, NMCNR 7, DFCFC1 13, DFCFC2 8, RAFFC 15, SMC 7, AFFC 14, ACBC 14, IAC 15, PFC 10, CFCC 17, AZ 0, AZC 2.
CAPACITOR_1 is at its lower box edge on NMCF, RAFFC and IAC.

## 4. Local finish (step 4)

### 4.1 Method

`obj/finish.py` runs once per circuit, starting from the episode best.

- **Optimiser:** scipy SLSQP, run to its own stop: `maxiter` 100 (the scipy default) and `ftol` 1e-6.
- **Variables:** the continuous variables (W, L, C, R, Ibias), in log-scaled box coordinates
  x = log(v / lo) / log(hi / lo) ∈ [0, 1]. The box is Eq. 7. The integer multipliers M stay at the episode best's
  values.
- **Constraints:** all 11 Eq. 5 limits, as explicit inequalities. Each is normalised by its limit value, so g ≥ 0
  when it is met. A missing reading counts as g = −1.
- **Objective:** −(FOML + FOMS) / (start objective). A call with no objective counts as +1.
- **Gradients:** forward differences with step H = 0.01 in x, 21 calls in parallel. In the variables' own units one
  step is:

  | Variable | One step |
  |---|---|
  | Width | +3.2 % |
  | Length | +1.9 % |
  | Capacitor | +4.7 % |
  | Resistor | +9.7 % |
  | Bias current | +3.8 % |

  The step is −H when +H would leave the box.
- **Finished best:** the best feasible call of the whole run whose 351–401 µs ripple is below 1e-3 mV. It can be an
  iterate, a line-search trial or an FD probe.
- **Records:**
  - every call: `obj/finish/<amp>_slsqp.jsonl`;
  - summary: `obj/finish/<amp>_slsqp_summary.json`;
  - notes: `obj/fin_notes.py` → `obj/out/fin_notes_final.md`;
  - tables: `obj/report_tables.py slsqp` → `obj/out/report_tables_final.md`.
- **Restarts:** some runs were restarted after their allocation was released. A restarted run replays its logged
  calls and continues on the same SLSQP path at no solver cost. The replayed iterates match the originals.

### 4.2 Results per circuit

The Results tables above give the end status, calls, CPU, end point, end ripple and box-edge counts. Appendix A
gives the 11 limits at the finished best and at the end point. These are the finished bests:

| Circuit | Finished best: call, role | Objective | P mW | SR V/µs | GBW MHz | PM ° | Ts µs | What changed from the episode best |
|---|---|---|---|---|---|---|---|---|
| NMCF | 11, FD probe of iteration 0 | 1,646 | 0.111 | 0.268 | 1.56 | 45.1 | 0.977 | nothing material |
| NMCNR | 634, FD probe of iteration 30 | 6,969 | 1.112 | 2.67 | 74.8 | 51.6 | 0.711 | GBW 10.9 → 74.8 MHz at 2.8× the power (4.5) |
| DFCFC1 | 16, FD probe of iteration 0 | 1,283 | 0.248 | 1.02 | 2.17 | 46.1 | 0.957 | nothing material |
| DFCFC2 | 12, FD probe of iteration 0 | 3,627 | 0.138 | 0.650 | 4.37 | 45.2 | 0.989 | nothing material |
| RAFFC | 1546, FD probe of iteration 56 | 6,694 | 0.271 | 2.04 | 1.58 | 47.0 | 0.959 | P 0.368 → 0.271 mW, SR 1.58 → 2.04 V/µs |
| SMC | 1651, accepted iterate 78 (the end point) | 22,532 | 0.0326 | 0.771 | 5.35 | 45.1 | 0.975 | P 0.190 → 0.033 mW, with CURRENT_0_BIAS at its lower box edge |
| AFFC | 1567, FD probe of iteration 54 | 18,081 | 0.100 | 9.26 | 5.83 | 45.4 | 0.999 | P 0.341 → 0.100 mW, SR 5.39 → 9.26 V/µs |
| ACBC | 454, FD probe of iteration 15 | 20,767 | 0.137 | 1.09 | 4.62 | 45.0 | 0.653 | P 0.427 → 0.137 mW, GBW 2.96 → 4.62 MHz |
| IAC | 687, line-search trial not accepted | 17,091 | 0.274 | 6.46 | 24.7 | 56.6 | 0.330 | GBW 5.0 → 24.7 MHz, SR 1.41 → 6.46 V/µs at 2.2× the power |
| PFC | 527, FD probe of iteration 20 | 1,435 | 0.543 | 0.956 | 5.04 | 48.9 | 0.407 | GBW 3.31 → 5.04 MHz, SR 0.54 → 0.96 V/µs |
| CFCC | 110, FD probe of iteration 4 | 13,385 | 0.221 | 3.14 | 2.77 | 46.9 | 0.997 | P 0.271 → 0.221 mW |
| AZ | 1167, line-search trial not accepted | 306,744 | 0.114 | 0.372 | 1.97 | 50.5 | 0.966 | P 0.227 → 0.114 mW |
| AZC | 26, FD probe of iteration 0 | 134,310 | 2.01 | 0.397 | 14.6 | 45.3 | 0.997 | nothing material |

**Oscillating calls excluded.** Two runs had a higher feasible call whose output rings over 351–401 µs: AZ at
362,702 (0.13 mV) and AZC at 143,665 (0.67 mV). Both are listed in Appendix A and are not counted.

### 4.3 Active limits and box edges at the finished bests

**Margin** is the distance of a limit's value from its bound at the finished best, in the limit's own units.

**When a limit is listed:** when a single FD step taken around the finished best changed that limit by more than its
margin. "Around" means from the finished best itself, or from the base of the probe that is the finished best.

**Median / max** are the median and the largest of those one-step changes.

Full box-edge lists are in Appendix A and in `obj/out/fin_notes_final.md`.

| Circuit | Active limits: margin (median / max one-step change) | Box edges, continuous (held M) |
|---|---|---|
| NMCF | PM 0.11° (0.62 / 8.45); Ts 0.023 µs (0.157 / 0.30) | CAPACITOR_1 lower; L of BIASCM_PMOS, gm2, gmf2, LOAD2 and W of gmf2, gm1 at upper |
| NMCNR | PM 6.56° (0.28 / 47.9); Ts 0.289 µs (0.0013 / 5.8); PSRR+ 0.69 dB (0.14 / 0.83) | none |
| DFCFC1 | PM 1.10° (0.14 / 3.53); Ts 0.043 µs (0.002 / 0.15) | 12 at upper (L or W of the bias mirrors, gm1–gm4, gmf2, LOAD2) (gm4 M lower) |
| DFCFC2 | PM 0.16° (0.26 / 1.87); Ts 0.011 µs (0.002 / 0.028) | 7 L at upper (BIASCM, gm2, gm3, gm4, gmf2, LOAD2) (gm1 M upper) |
| RAFFC | PM 1.96° (0.07 / 2.44) | CAPACITOR_1 lower (two BIASCM M lower) |
| SMC | PM 0.14° (1.43 / 15.3); Ts 0.025 µs (0.004 / 0.078); vn 0.023 mVrms (0.011 / 0.32); \|vos\| 0.0007 mV (0.0009 / 0.019) | CAPACITOR_0, CURRENT_0_BIAS, gmf2 L, gm3 L, all lower |
| AFFC | PM 0.42° (0.22 / 1.92); gain 0.14 dB (0.047 / 0.20); Ts 0.0014 µs (0.002 / 0.074); \|vos\| 0.049 mV (0.003 / 0.095) | none |
| ACBC | PM 0.038° (0.63 / 59.9); Ts 0.347 µs (0.004 / 199) | gm3 L, ma1 W, both lower |
| IAC | no FD probes around it (a line-search trial). Smallest margins: \|vos\| 0.055 mV, gain 2.1 dB, PSRR− 3.2 dB | none |
| PFC | PM 3.86° (0.31 / 15.8) | none (gm1 M, gmf1 M upper) |
| CFCC | PM 1.92° (0.27 / 2.54); Ts 0.0034 µs (0.008 / 0.04) | 7: gm2 W lower; W of BIASCM, gmf2, gm3, gm1 and L of gmc, gm3 at upper (gm2 M lower, gm3 M upper) |
| AZ | no FD probes around it (a line-search trial). Smallest margins: Ts 0.034 µs, \|vos\| 0.18 mV, PM 5.5° | none |
| AZC | PM 0.26° (0.12 / 3.22); Ts 0.003 µs (0.0033 / 0.085); vn 0.072 mVrms (0.067 / 0.46) | BIASCM_PMOS W upper (BIASCM_NMOS M lower) |

On NMCNR, PM and Ts are listed only because of the largest jump; their median changes are far below the margin.

### 4.4 Where finite-difference noise stops SLSQP

**How the probes are compared.** Over all FD probes of a run, each probe is compared with the call it was taken
from: one variable moved by one step, which is 1.9–9.7 % in that variable's units. A smooth reading changes a little
on every probe. A step reading stays the same on many probes and jumps on the rest.

| Circuit | Probes | Ts unchanged | Ts change p90 | SR change median | SR change p90 | PM change p90 ° | GBW change p90 | Feasible SLSQP iterates |
|---|---|---|---|---|---|---|---|---|
| NMCF | 1,666 | 23 % | 13.8 % | 0.15 % | 3.3 % | 5.3 | 3.9 % | 1 / 98 |
| NMCNR | 496 | 0 % | 32.1 % | 0.14 % | 3.0 % | 16.2 | 5.8 % | 0 / 31 |
| DFCFC1 | 2,058 | 21 % | 9.7 % | 0.06 % | 1.4 % | 2.9 | 2.4 % | 0 / 98 |
| DFCFC2 | 1,843 | 28 % | 10.8 % | 0.04 % | 2.8 % | 3.7 | 2.8 % | 0 / 97 |
| RAFFC | 1,178 | 24 % | 3.6 % | 0.23 % | 2.0 % | 1.6 | 2.7 % | 11 / 62 |
| SMC | 1,264 | 26 % | 6.5 % | 0.23 % | 3.1 % | 8.8 | 5.7 % | 1 / 79 |
| AFFC | 2,208 | 41 % | 4.8 % | 0.18 % | 3.3 % | 1.5 | 2.9 % | 0 / 96 |
| ACBC | 2,001 | 12 % | 22.8 % | 0.05 % | 1.4 % | 5.7 | 6.3 % | 0 / 87 |
| IAC | 792 | 7 % | 9.5 % | 0.09 % | 3.3 % | 15.6 | 14.5 % | 0 / 36 |
| PFC | 357 | 43 % | 30.8 % | 0.20 % | 3.2 % | 8.8 | 5.3 % | 7 / 21 |
| CFCC | 1,060 | 11 % | 3.4 % | 0.13 % | 4.1 % | 1.8 | 1.9 % | 0 / 53 |
| AZ | 962 | 17 % | 1.4 % | 0.09 % | 1.5 % | 47.6 | 36.5 % | 0 / 37 |
| AZC | 1,904 | 1 % | 1.9 % | 0.02 % | 0.4 % | 47.9 | 32.7 % | 0 / 68 |

"Ts change p90" is taken over the probes where Ts changed. The iterate counts come from SLSQP's iteration lines; the
final point is counted separately in the Results table.

- **SR is smooth.** It changes on almost every probe, with a median change of 0.02–0.23 % and a p90 of at most 4.1 %.
  It does not stop SLSQP on any circuit.
- **Ts is a step reading.**
  - It is unchanged on up to 43 % of the probes, and the p90 of the changes that do occur reaches 1.4–32 %.
  - The cause: Ts is the first sample after which the output stays inside the 1 % band, so it jumps whenever a
    ringing peak enters or leaves the band.
  - Its FD derivative is therefore zero or a jump.
- **PM and GBW jump on four circuits.** On AZ, AZC, NMCNR and IAC, single steps move PM by a p90 of 16–48° and GBW by
  a p90 of 5.8–37 %. The largest single PM change exceeds 40° on 9 circuits, and reaches 333° on IAC, where the
  phase wraps.
- **Effect:** SLSQP's linearised limits do not predict the next point, so almost no iterate is feasible.
  - 9 of 13 runs have no feasible iterate at all; NMCF and SMC have 1, PFC 7 of 21 and RAFFC 11 of 62.
  - 10 runs end at status 8 or 9.
  - NMCNR, SMC and PFC meet the `ftol` test at a feasible point.

Where each run stopped:
- **No gain; Ts and PM within one FD step of their bounds at the start.** NMCF, DFCFC1, DFCFC2 and AZC. Their finished
  best is one probe from the episode best, after 2,230–2,744 calls.
  - NMCF: the Ts margin is 0.023 µs against a median one-step change of 0.157 µs; the PM margin is 0.11° against
    0.62°.
  - DFCFC2: PM 0.16° against 0.26°; Ts 0.011 µs against a largest change of 0.028 µs.
  - DFCFC1: Ts 0.043 µs against a largest change of 0.15 µs.
  - AZC: Ts 0.003 µs against a median of 0.003 µs; vn 0.07 against 0.07 mVrms; PM p90 47.9°.

  So at these starts the FD gradients of Ts and PM are dominated by the jumps. **This is where FD noise on Ts, together
  with PM, stops SLSQP.**
- **Gain first, then stopped with Ts within one FD step.** AFFC (Ts margin 0.0014 µs against a median change of
  0.002 µs) and CFCC (0.0034 against 0.008 µs).
- **Gain first, then stopped with PM within one FD step.**
  - ACBC: PM margin 0.038° against a median change of 0.63° and a largest of 59.9°.
  - RAFFC: 1.96° against a largest change of 2.44°.
  - SMC: converged with PM 0.14° against 1.43°.
- **Gain first, then lost at a line-search trial.** IAC and AZ: the finished best is a line-search trial that SLSQP
  did not accept. PM jumps throughout both runs (p90 15.6° on IAC, 47.6° on AZ), and both end points oscillate
  (IAC 2.9 mV, AZ 0.092 mV).
- **Converged at a feasible point.** NMCNR (status 0, on the GBW plateau of 4.5) and PFC (status 0).

### 4.5 What the gains rest on: AC readings at the finished bests

**The reading.** GBW is read at the first 0 dB crossing of the open-loop gain, and PM is the phase there: the bench's
rule. The AC grid has 10 points per decade, with linear interpolation between points. Every episode best and finished
best has exactly one 0 dB crossing (Appendix B).

**The reference.** The shape around the crossing shows what the reading measures. For a single-pole roll-off the gain
is 20 dB at f_c/10, 9.5 dB at f_c/3 and −3.5 dB at 1.5 f_c.

- **NMCNR, 6,969.**
  - The gain is below 6 dB from 2 MHz on: 4.2 dB at f_c/10 (7.5 MHz) and 4.9 dB at f_c/3 (25 MHz). It crosses 0 dB at
    74.8 MHz.
  - The GBW reading slides along that plateau as the plateau's height changes. It carries FOMS = 6,726 of the 6,969.
  - The episode best (3,029) has the same shape: 6.5 dB at f_c/10, 3.4 dB at f_c/3, crossing at 10.9 MHz.
- **AFFC, 18,081.** The gain at f_c/3 is 1.2 dB at the episode best and 0.8 dB at the finished best, against 9.5 dB
  for a single pole. Its gain over the episode best comes from power (0.341 → 0.100 mW) and SR (5.39 → 9.26 V/µs);
  GBW barely moved (5.60 → 5.83 MHz).
- **PFC, 1,435.** 4.1 dB (episode best) and 4.6 dB (finished best) at f_c/3.
- **IAC, 17,091 and AZC, 134,310.** The gain is −0.84 dB (IAC) and −0.83 dB (AZC) at 1.5 f_c, so it hovers just below
  0 dB above the crossing. SLSQP's IAC end point reads GBW 44.3 MHz and PM 36.7°, and oscillates (2.9 mV).
- **ACBC, 20,767.** The shape is near single-pole: 7.9 dB at f_c/3, −3.3 dB at 1.5 f_c. PM, however, is on a knife
  edge. A single FD step moves it by up to 59.9° (median 0.63°). In the ACBC calls, a 3 % change of gm4's width
  switched PM between about 23° and 46°.
- **SMC, AZ, RAFFC and CFCC.** The shape is close to single-pole: 6.7–10.3 dB at f_c/3. Their gains come from lower
  power:

  | Circuit | P at episode best → finished best |
  |---|---|
  | SMC | 0.190 → 0.033 mW, with the bias current at its lower box edge |
  | AZ | 0.227 → 0.114 mW |
  | RAFFC | 0.368 → 0.271 mW |
  | CFCC | 0.271 → 0.221 mW |

**Status of these values.** These readings are the solver of record's, unchanged, so the objective values stand as
defined. The shape facts show which values rest on a plateau or a knife edge.

## 5. Search cost on 72 cores (step 5)

**Basis.** The cost per call is the median CPU-s per solver call over all episode and finish calls of the circuit.
It is converted to CPU-hours, then to wall time on 72 cores at one call per core. The search was not started.

| Circuit | D | Median CPU-s/call (n) | (a) 30 × 2,500·D calls | (a) CPU-h | (b) 800,000 calls | (b) CPU-h |
|---|---|---|---|---|---|---|
| NMCF | 24 | 25.1 (2,590) | 1,800,000 | 12,537 | 800,000 | 5,572 |
| NMCNR | 22 | 27.6 (936) | 1,650,000 | 12,630 | 800,000 | 6,124 |
| DFCFC1 | 30 | 28.8 (2,847) | 2,250,000 | 18,011 | 800,000 | 6,404 |
| DFCFC2 | 27 | 28.2 (2,685) | 2,025,000 | 15,874 | 800,000 | 6,271 |
| RAFFC | 27 | 28.7 (1,861) | 2,025,000 | 16,151 | 800,000 | 6,380 |
| SMC | 23 | 25.1 (2,148) | 1,725,000 | 12,018 | 800,000 | 5,574 |
| AFFC | 33 | 29.7 (3,084) | 2,475,000 | 20,444 | 800,000 | 6,608 |
| ACBC | 33 | 29.4 (3,089) | 2,475,000 | 20,212 | 800,000 | 6,533 |
| IAC | 31 | 41.1 (1,204) | 2,325,000 | 26,532 | 800,000 | 9,129 |
| PFC | 24 | 25.9 (702) | 1,800,000 | 12,938 | 800,000 | 5,750 |
| CFCC | 29 | 25.8 (1,606) | 2,175,000 | 15,569 | 800,000 | 5,726 |
| AZ | 36 | 23.6 (1,538) | 2,700,000 | 17,681 | 800,000 | 5,239 |
| AZC | 38 | 30.2 (2,497) | 2,850,000 | 23,903 | 800,000 | 6,710 |
| total | 377 | | 28,275,000 | 224,499 | 10,400,000 | 82,020 |

**On 72 cores:**
- (a) 3,118 h wall, 129.9 days.
- (b) 1,139 h wall, 47.5 days.

**Load affects these figures.**
- The episode and finish calls ran 21 at a time per circuit, with several circuits sharing each 96-core allocation.
- Step 2 ran 20 calls on 24 cores of trace123 and measured a median of 17.5 CPU-s per call (14.4–24.0 per circuit,
  2–7 calls each).
- At the step-2 medians per circuit the totals would be (a) 144,321 CPU-h, 83.5 days, and (b) 52,444 CPU-h,
  30.4 days.
- A 72-core search runs fully loaded, which matches the conditions of the main table.

## 6. Solver artefacts

1. **SR is the rising-edge slope in practice.** The upstream falling-edge term is a slope taken at the input's falling
   instant, which ngspice writes twice. So that term is ±inf (and then the rise slope wins the minimum) or NaN (and
   then there is no slew rate and no objective). Details in 1.2.
2. **Ts moves in steps.** It is the first sample after which the output stays in the 1 % band. It is unchanged on up
   to 43 % of FD probes and jumps on the rest. This is what stops SLSQP where it gained nothing (4.4).
3. **GBW and PM follow the first 0 dB crossing on a 10-points-per-decade grid.**
   - Where the gain has a plateau near 0 dB, the crossing slides a long way for a small change: NMCNR 10.9 → 74.8 MHz;
     also AFFC and PFC.
   - Where the gain hovers just below 0 dB after the crossing (IAC, AZC), a step can create or move a crossing.
   - The p90 of one-step PM changes is 16–48° on NMCNR, IAC, AZ and AZC. The largest single change exceeds 40° on
     9 circuits and reaches 333° on IAC (a phase wrap).
4. **Feasible but oscillating.** All 11 limits can hold while the output rings over 351–401 µs (AZ 362,702 at
   0.13 mV; AZC 143,665 at 0.67 mV). Such calls are excluded from every "best" here. The 151–201 µs window ends at the
   201 µs input edge, so it is logged but is not a ripple reading.
5. **Infeasible defaults with large objectives.** A failing design at very low power has a large FOML + FOMS: IAC
   default 10,008 at 0.034 mW, AZ default 193,854 at 0.054 mW.
6. **Outlier probes.** Single steps that leave a transient unsettled read very large Ts and SR changes: NMCNR's
   largest SR change is 4.68e4 % and its largest Ts change 2.11e4 %; ACBC's largest Ts change is 3.68e4 %.

## 7. Run notes

- **Allocations.** Everything ran on trace (account biosimmlab, qos normal), with no Orchard. The finishers moved
  between allocations when allocations were consolidated or released:
  - a3458 and a3459 were released when idle;
  - runs moved a3460 → a3464, a3462 → a3461 and a3461 → a3464.

  Each move was a kill and a resume from the call log, and the replayed SLSQP path matched the original. All
  allocations are released.
- **Wall time in Appendix A** ("SLSQP: ... s wall") covers only the last segment after a restart; for example, AZC
  shows 165 s. CPU-h counts every call of the run.
- **SMC, integer direction.** In episode round 65, LOAD2's multiplier at ×0.9 alone gave PM 48.4° at 8,615. With
  Miller ×0.97 added it gave 9,064 at PM 44.9°. LOAD2 is an integer M, held in the finish, so SLSQP could not follow
  that direction.
- **Prior knowledge.** The designer of the episodes had built attempt A and read every netlist (3.1).
- **Fixed settings.**
  - FD step H = 0.01, 1 % of the log-box width, was set in `finish.py` before the runs. It does not come from a rule
    on records.
  - `maxiter` 100 is scipy's default.

## Appendix A. The 11 limits at every stage, per circuit

From `obj/report_tables.py slsqp` (`obj/out/report_tables_final.md`).

- **line:** the episode log line, or f<call> for a finisher call.
- **met:** limits met out of 11. Ts "NS" means the output did not settle.
- **ripple:** the output's peak-to-peak over 351–401 µs.
- **calls / CPU-h:** the calls up to and including that stage, within its part (episode or finish).
- **finish best, oscillating:** the best feasible call whose ripple is ≥ 1e-3 mV, shown and not counted.
- **SLSQP wall time:** covers only the last segment after a restart (section 7).

### A. Leung_NMCF_Pin_3 (D = 24, 17 continuous; M held in the finish: 7)

| stage | line | FOML+FOMS | P mW | SR V/µs | GBW MHz | PM ° | Gain dB | Ts µs | PSRR+ | PSRR− | CMRR | vn mVrms | |vos| mV | TC ppm/°C | Area | met | ripple mV | calls | CPU-h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default (call 0) | 1 | 614 | 0.387 | 0.638 | 1.74 | -60.1 | 96.6 | NS | -35.9 | -59.1 | -36.5 | 0.264 | 0.923 | 25.4 | 93.3 | 4/11 | 358 | 1 | 0.00 |
| first feasible | 3 | 206 | 1.63 | 0.789 | 2.57 | 50.9 | 128 | 0.441 | -74.5 | -79.1 | -82.3 | 0.139 | 0.29 | 1.13 | 176 | 11/11 | 0 | 3 | 0.01 |
| episode best | 331 | 1645 | 0.111 | 0.268 | 1.56 | 45.1 | 134 | 0.975 | -96.5 | -93.7 | -104 | 0.292 | 0.039 | 0.022 | 124 | 11/11 | 1e-05 | 360 | 2.62 |
| finished best | f11 | 1646 | 0.111 | 0.268 | 1.56 | 45.1 | 134 | 0.977 | -96.6 | -93.7 | -105 | 0.292 | 0.0388 | 0.0216 | 124 | 11/11 | 1e-05 | 2230 | 15.57 |
| finish end point | f | 2327 | 0.231 | 1.32 | 4.06 | 45 | 99.8 | 1.16 | -82.5 | -60.5 | -61.1 | 0.264 | 0.246 | 8.91 | 81.3 | 9/11 | 0 | – | – |

SLSQP: status 9 (Iteration limit reached), 100 iterations, 2230 calls, 11540 s wall. Box edges at the finished best: CAPACITOR_1, MOSFET_0_8_L_BIASCM_PMOS, MOSFET_10_1_L_gm2_PMOS, MOSFET_11_1_L_gmf2_PMOS, MOSFET_11_1_W_gmf2_PMOS, MOSFET_21_2_L_LOAD2_NMOS, MOSFET_8_2_W_gm1_PMOS.

### A. Leung_NMCNR_Pin_3 (D = 22, 16 continuous; M held in the finish: 6)

| stage | line | FOML+FOMS | P mW | SR V/µs | GBW MHz | PM ° | Gain dB | Ts µs | PSRR+ | PSRR− | CMRR | vn mVrms | |vos| mV | TC ppm/°C | Area | met | ripple mV | calls | CPU-h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default (call 0) | 0 | 1389 | 0.111 | 0.264 | 1.28 | -18.7 | 122 | NS | -78.6 | -82.2 | -88.1 | 0.221 | 0.155 | 0.963 | 93.6 | 9/11 | 596 | 1 | 0.01 |
| first feasible | 1 | 129 | 1.49 | 0.433 | 1.49 | 79.8 | 134 | 0.586 | -85.8 | -88 | -99.1 | 0.0542 | 0.0941 | 0.57 | 346 | 11/11 | 0 | 2 | 0.01 |
| episode best | 257 | 3029 | 0.392 | 0.92 | 10.9 | 45 | 135 | 0.989 | -101 | -98.4 | -93.7 | 0.121 | 0.0001 | 0.195 | 169 | 11/11 | 0 | 282 | 2.19 |
| finished best | f634 | 6969 | 1.11 | 2.67 | 74.8 | 51.6 | 111 | 0.711 | -60.7 | -94.5 | -60.8 | 0.173 | 0.459 | 2.46 | 247 | 11/11 | 0 | 654 | 4.99 |
| finish end point | f | 6848 | 1.11 | 2.72 | 73.4 | 54.7 | 111 | 0.71 | -60.7 | -94.5 | -60.9 | 0.17 | 0.456 | 2.43 | 247 | 11/11 | 0 | – | – |

SLSQP: status 0 (Optimization terminated successfully), 34 iterations, 654 calls, 1040 s wall. Box edges at the finished best: none.

### A. Leung_DFCFC1_Pin_3 (D = 30, 21 continuous; M held in the finish: 9)

| stage | line | FOML+FOMS | P mW | SR V/µs | GBW MHz | PM ° | Gain dB | Ts µs | PSRR+ | PSRR− | CMRR | vn mVrms | |vos| mV | TC ppm/°C | Area | met | ripple mV | calls | CPU-h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default (call 0) | 0 | 1044 | 0.396 | 0.938 | 3.2 | 10.2 | 123 | NS | -47.6 | -53.2 | -53.9 | 0.182 | 2.58 | 20 | 152 | 5/11 | 1e-05 | 1 | 0.01 |
| first feasible | 3 | 810 | 0.459 | 1.25 | 2.47 | 54.4 | 122 | 0.583 | -83.8 | -87.4 | -93.5 | 0.207 | 0.354 | 3.64 | 145 | 11/11 | 0 | 4 | 0.02 |
| episode best | 76 | 1283 | 0.248 | 1.02 | 2.17 | 46.1 | 123 | 0.957 | -87.3 | -92 | -95.2 | 0.261 | 0.331 | 3.03 | 103 | 11/11 | 0 | 103 | 0.66 |
| finished best | f16 | 1283 | 0.248 | 1.02 | 2.17 | 46.1 | 123 | 0.957 | -87.3 | -92 | -95.2 | 0.26 | 0.331 | 3.03 | 103 | 11/11 | 0 | 2744 | 20.42 |
| finish end point | f | 3056 | 0.121 | 1.02 | 2.67 | 44.9 | 113 | 2.12 | -76.4 | -79.1 | -87.6 | 0.303 | 0.531 | 6.68 | 63.7 | 8/11 | 0 | – | – |

SLSQP: status 9 (Iteration limit reached), 100 iterations, 2744 calls, 3228 s wall. Box edges at the finished best: MOSFET_0_8_L_BIASCM_PMOS, MOSFET_0_8_W_BIASCM_PMOS, MOSFET_11_1_L_gm2_PMOS, MOSFET_12_1_L_gmf2_PMOS, MOSFET_12_1_W_gmf2_PMOS, MOSFET_17_7_L_BIASCM_NMOS, MOSFET_17_7_W_BIASCM_NMOS, MOSFET_18_7_L_BIASCM_NMOS, MOSFET_22_2_L_LOAD2_NMOS, MOSFET_24_1_L_gm4_NMOS, MOSFET_25_1_W_gm3_NMOS, MOSFET_9_2_W_gm1_PMOS.

### A. Leung_DFCFC2_Pin_3 (D = 27, 19 continuous; M held in the finish: 8)

| stage | line | FOML+FOMS | P mW | SR V/µs | GBW MHz | PM ° | Gain dB | Ts µs | PSRR+ | PSRR− | CMRR | vn mVrms | |vos| mV | TC ppm/°C | Area | met | ripple mV | calls | CPU-h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default (call 0) | 0 | 446 | 0.429 | 0.323 | 1.59 | 77.2 | 108 | 2.81 | -70.6 | -79.2 | -67.8 | 0.281 | 0.0294 | 0.467 | 192 | 10/11 | 0 | 1 | 0.01 |
| first feasible | 1 | 749 | 0.523 | 0.972 | 2.95 | 80.3 | 106 | 0.732 | -70.2 | -80.4 | -67.7 | 0.435 | 0.0354 | 0.391 | 149 | 11/11 | 0 | 2 | 0.01 |
| episode best | 199 | 3616 | 0.138 | 0.645 | 4.34 | 45 | 120 | 0.999 | -84.1 | -91.1 | -88.9 | 0.486 | 0.15 | 0.75 | 80.3 | 11/11 | 1e-05 | 225 | 1.71 |
| finished best | f12 | 3627 | 0.138 | 0.65 | 4.37 | 45.2 | 120 | 0.989 | -84.1 | -91 | -88.9 | 0.488 | 0.15 | 0.752 | 80.3 | 11/11 | 0 | 2460 | 19.30 |
| finish end point | f | 1.01e+04 | 0.0444 | 0.542 | 3.94 | 44.9 | 106 | 1.03 | -83.7 | -115 | -83.2 | 0.874 | 0.51 | 3.13 | 47.7 | 8/11 | 1e-05 | – | – |

SLSQP: status 9 (Iteration limit reached), 100 iterations, 2460 calls, 10292 s wall. Box edges at the finished best: MOSFET_0_8_L_BIASCM_PMOS, MOSFET_10_1_L_gm4_PMOS, MOSFET_11_1_L_gm2_PMOS, MOSFET_12_1_L_gmf2_PMOS, MOSFET_18_7_L_BIASCM_NMOS, MOSFET_23_2_L_LOAD2_NMOS, MOSFET_25_1_L_gm3_NMOS.

### A. Alfio_RAFFC_Pin_3 (D = 27, 19 continuous; M held in the finish: 8)

| stage | line | FOML+FOMS | P mW | SR V/µs | GBW MHz | PM ° | Gain dB | Ts µs | PSRR+ | PSRR− | CMRR | vn mVrms | |vos| mV | TC ppm/°C | Area | met | ripple mV | calls | CPU-h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default (call 0) | 0 | – | 0.318 | – | – | – | -15.4 | NS | -12 | -3.54 | -24.1 | 0.104 | 343 | 1391 | 114 | 2/11 | 0 | 1 | 0.00 |
| first feasible | 7 | 870 | 1.61 | 0.768 | 2.03 | 55.5 | 117 | 0.581 | -67.2 | -89.3 | -67.9 | 0.139 | 0.00978 | 0.905 | 152 | 11/11 | 0 | 8 | 0.04 |
| episode best | 127 | 4957 | 0.368 | 1.58 | 2.07 | 47.6 | 124 | 0.99 | -89.9 | -94.2 | -97.7 | 0.146 | 0.00277 | 0.0939 | 131 | 11/11 | 0 | 152 | 1.12 |
| finished best | f1546 | 6694 | 0.271 | 2.04 | 1.58 | 47 | 110 | 0.959 | -79 | -86.7 | -83.2 | 0.156 | 0.481 | 4.79 | 114 | 11/11 | 1e-05 | 1709 | 13.57 |
| finish end point | f | 6938 | 0.261 | 2.07 | 1.54 | 44.9 | 110 | 0.997 | -78.8 | -86.5 | -82.9 | 0.154 | 0.502 | 4.96 | 114 | 9/11 | 0 | – | – |

SLSQP: status 8 (Positive directional derivative for linesearch), 66 iterations, 1709 calls, 8016 s wall. Box edges at the finished best: CAPACITOR_1.

### A. Fan_SMC_Pin_3 (D = 23, 16 continuous; M held in the finish: 7)

| stage | line | FOML+FOMS | P mW | SR V/µs | GBW MHz | PM ° | Gain dB | Ts µs | PSRR+ | PSRR− | CMRR | vn mVrms | |vos| mV | TC ppm/°C | Area | met | ripple mV | calls | CPU-h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default (call 0) | 0 | 451 | 0.98 | 1.61 | 2.07 | 87.4 | 86.8 | NS | -34.8 | -38.4 | -44.2 | 0.527 | 4.67 | 10.2 | 74.2 | 5/11 | 0 | 1 | 0.00 |
| first feasible | 1 | 459 | 0.906 | 0.603 | 2.87 | 80.5 | 124 | 0.515 | -73.6 | -77.9 | -81.7 | 0.315 | 0.267 | 1.37 | 233 | 11/11 | 0 | 2 | 0.01 |
| episode best | 450 | 8825 | 0.19 | 1.12 | 12.8 | 45.1 | 121 | 0.42 | -100 | -90.6 | -93.8 | 0.549 | 0.0347 | 0.252 | 58.9 | 11/11 | 0 | 470 | 3.53 |
| finished best | f1651 | 2.253e+04 | 0.0326 | 0.771 | 5.35 | 45.1 | 110 | 0.975 | -83 | -85.7 | -78 | 0.977 | 0.499 | 4.1 | 33.2 | 11/11 | 0 | 1678 | 11.64 |
| finish end point | f | 2.253e+04 | 0.0326 | 0.771 | 5.35 | 45.1 | 110 | 0.975 | -83 | -85.7 | -78 | 0.977 | 0.499 | 4.1 | 33.2 | 11/11 | 0 | – | – |

SLSQP: status 0 (Optimization terminated successfully), 83 iterations, 1678 calls, 9581 s wall. Box edges at the finished best: CAPACITOR_0, CURRENT_0_BIAS, MOSFET_11_1_L_gmf2_PMOS, MOSFET_23_1_L_gm3_NMOS.

### A. HoiLee_AFFC_Pin_3 (D = 33, 23 continuous; M held in the finish: 10)

| stage | line | FOML+FOMS | P mW | SR V/µs | GBW MHz | PM ° | Gain dB | Ts µs | PSRR+ | PSRR− | CMRR | vn mVrms | |vos| mV | TC ppm/°C | Area | met | ripple mV | calls | CPU-h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default (call 0) | 0 | 591 | 0.424 | 0.418 | 1.67 | 14.4 | 90.1 | 3.84 | -39.2 | -71.4 | -39 | 0.529 | 0.0163 | 20.3 | 151 | 6/11 | 0 | 1 | 0.01 |
| first feasible | 3 | 1704 | 0.507 | 4.03 | 3.17 | 58.3 | 122 | 0.775 | -106 | -100 | -96.3 | 0.13 | 0.0813 | 0.556 | 179 | 11/11 | 0 | 4 | 0.02 |
| episode best | 336 | 3869 | 0.341 | 5.39 | 5.6 | 45.6 | 120 | 0.993 | -81.6 | -87.7 | -87.3 | 0.168 | 0.357 | 2.82 | 183 | 11/11 | 0 | 356 | 3.32 |
| finished best | f1567 | 1.808e+04 | 0.1 | 9.26 | 5.83 | 45.4 | 100 | 0.999 | -72.6 | -68.3 | -76 | 0.239 | 0.451 | 2.38 | 138 | 11/11 | 1e-05 | 2728 | 22.70 |
| finish end point | f | 3.115e+04 | 0.0695 | 13.3 | 4.71 | 54.5 | 98.7 | 1.22 | -64.1 | -62.3 | -76.2 | 0.251 | 0.618 | 15 | 116 | 8/11 | 0 | – | – |

SLSQP: status 9 (Iteration limit reached), 100 iterations, 2728 calls, 15754 s wall. Box edges at the finished best: none.

### A. Peng_ACBC_Pin_3 (D = 33, 23 continuous; M held in the finish: 10)

| stage | line | FOML+FOMS | P mW | SR V/µs | GBW MHz | PM ° | Gain dB | Ts µs | PSRR+ | PSRR− | CMRR | vn mVrms | |vos| mV | TC ppm/°C | Area | met | ripple mV | calls | CPU-h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default (call 0) | 0 | 982 | 0.418 | 0.133 | 0.688 | 62 | 94.2 | 3.31 | -34.3 | -48.2 | -36.3 | 0.279 | 2.31 | 18.3 | 119 | 5/11 | 0 | 1 | 0.01 |
| first feasible | 1 | 730 | 3.42 | 2.02 | 2.97 | 81.3 | 128 | 0.265 | -97.2 | -108 | -94.8 | 0.173 | 0.0692 | 0.56 | 152 | 11/11 | 0 | 2 | 0.01 |
| episode best | 390 | 4973 | 0.427 | 1.29 | 2.96 | 45 | 131 | 0.624 | -70.4 | -72.1 | -85.5 | 0.146 | 0.46 | 4.94 | 217 | 11/11 | 0 | 417 | 3.67 |
| finished best | f454 | 2.077e+04 | 0.137 | 1.09 | 4.62 | 45 | 113 | 0.653 | -82.6 | -86.8 | -90.3 | 0.443 | 0.338 | 4.21 | 328 | 11/11 | 6e-05 | 2672 | 21.80 |
| finish end point | f | 3.568e+04 | 0.106 | 1.38 | 6.19 | 18.1 | 114 | 0.851 | -80.5 | -84.4 | -88.9 | 0.517 | 0.482 | 6.93 | 313 | 10/11 | 2e-05 | – | – |

SLSQP: status 8 (Positive directional derivative for linesearch), 91 iterations, 2672 calls, 16981 s wall. Box edges at the finished best: MOSFET_25_1_L_gm3_NMOS, MOSFET_59_1_W_ma1_PMOS.

### A. Peng_IAC_Pin_3 (D = 31, 22 continuous; M held in the finish: 9)

| stage | line | FOML+FOMS | P mW | SR V/µs | GBW MHz | PM ° | Gain dB | Ts µs | PSRR+ | PSRR− | CMRR | vn mVrms | |vos| mV | TC ppm/°C | Area | met | ripple mV | calls | CPU-h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default (call 0) | 0 | 1.001e+04 | 0.0338 | 0.876 | 1.38 | 18 | 114 | 0.875 | -76.1 | -80.1 | -84.6 | 0.357 | 0.56 | 3.39 | 77.9 | 9/11 | 0 | 1 | 0.01 |
| first feasible | 1 | 769 | 0.523 | 0.912 | 1.77 | 86.3 | 131 | 0.609 | -97.4 | -103 | -93.5 | 0.161 | 0.0819 | 1.38 | 195 | 11/11 | 0 | 2 | 0.01 |
| episode best | 138 | 7721 | 0.125 | 1.41 | 5 | 45.3 | 131 | 0.536 | -95.6 | -110 | -94 | 0.307 | 0.118 | 1.27 | 97.5 | 11/11 | 0 | 157 | 1.60 |
| finished best | f687 | 1.709e+04 | 0.274 | 6.46 | 24.7 | 56.6 | 102 | 0.33 | -71.5 | -63.2 | -67.2 | 0.586 | 0.445 | 9.15 | 85.4 | 11/11 | 0 | 1047 | 11.77 |
| finish end point | f | 2.145e+04 | 0.368 | 8.4 | 44.3 | 36.7 | 103 | 0.389 | -68.1 | -63.4 | -70.8 | 0.604 | 0.629 | 8.53 | 85.4 | 9/11 | 2.9 | – | – |

SLSQP: status 8 (Positive directional derivative for linesearch), 40 iterations, 1047 calls, 7550 s wall. Box edges at the finished best: none.

### A. Ramos_PFC_Pin_3 (D = 24, 17 continuous; M held in the finish: 7)

| stage | line | FOML+FOMS | P mW | SR V/µs | GBW MHz | PM ° | Gain dB | Ts µs | PSRR+ | PSRR− | CMRR | vn mVrms | |vos| mV | TC ppm/°C | Area | met | ripple mV | calls | CPU-h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default (call 0) | 0 | 617 | 0.517 | 0.469 | 1.99 | -53.4 | 134 | NS | -87.3 | -88.1 | -109 | 0.0531 | 0.0846 | 0.749 | 310 | 9/11 | 323 | 1 | 0.00 |
| first feasible | 1 | 374 | 1.11 | 0.831 | 2.37 | 73.1 | 128 | 0.585 | -83.9 | -85.2 | -102 | 0.0612 | 0.108 | 1.03 | 311 | 11/11 | 1e-05 | 2 | 0.01 |
| episode best | 128 | 1175 | 0.426 | 0.54 | 3.31 | 45.2 | 137 | 0.805 | -93.9 | -92.6 | -109 | 0.167 | 0.0445 | 0.357 | 208 | 11/11 | 2e-05 | 154 | 1.00 |
| finished best | f527 | 1435 | 0.543 | 0.956 | 5.04 | 48.9 | 136 | 0.407 | -92.7 | -91.7 | -110 | 0.18 | 0.0528 | 0.371 | 162 | 11/11 | 1e-05 | 548 | 3.96 |
| finish end point | f | 1424 | 0.545 | 0.954 | 5.01 | 49.5 | 136 | 0.407 | -92.6 | -91.6 | -111 | 0.179 | 0.0532 | 0.387 | 162 | 11/11 | 1e-05 | – | – |

SLSQP: status 0 (Optimization terminated successfully), 23 iterations, 548 calls, 827 s wall. Box edges at the finished best: none.

### A. Sau_CFCC_Pin_3 (D = 29, 20 continuous; M held in the finish: 9)

| stage | line | FOML+FOMS | P mW | SR V/µs | GBW MHz | PM ° | Gain dB | Ts µs | PSRR+ | PSRR− | CMRR | vn mVrms | |vos| mV | TC ppm/°C | Area | met | ripple mV | calls | CPU-h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default (call 0) | 0 | 1.175e+04 | 0.261 | 0.276 | 5.85 | 12.7 | 99.6 | NS | -26.8 | -41.2 | -28.7 | 1.41 | 13 | 10.6 | 36.1 | 3/11 | 0.51 | 1 | 0.00 |
| first feasible | 2 | 2801 | 1.64 | 4.33 | 4.84 | 46.8 | 116 | 0.569 | -98.3 | -101 | -107 | 0.208 | 0.0228 | 0.177 | 96.3 | 11/11 | 0 | 3 | 0.01 |
| episode best | 152 | 1.143e+04 | 0.271 | 3.22 | 2.99 | 47.2 | 116 | 0.985 | -104 | -105 | -113 | 0.153 | 0.0131 | 0.148 | 103 | 11/11 | 0 | 171 | 1.15 |
| finished best | f110 | 1.338e+04 | 0.221 | 3.14 | 2.77 | 46.9 | 111 | 0.997 | -89 | -91.2 | -99.2 | 0.201 | 0.0873 | 0.444 | 69.9 | 11/11 | 0 | 1435 | 10.29 |
| finish end point | f | 4.025e+04 | 0.0599 | 2.12 | 2.7 | 43.7 | 102 | 1.22 | -77.1 | -83.2 | -82 | 0.302 | 0.613 | 3.9 | 56.1 | 8/11 | 0 | – | – |

SLSQP: status 8 (Positive directional derivative for linesearch), 57 iterations, 1435 calls, 5539 s wall. Box edges at the finished best: MOSFET_0_8_W_BIASCM_PMOS, MOSFET_10_1_W_gm2_PMOS, MOSFET_11_1_W_gmf2_PMOS, MOSFET_15_2_L_gmc_NMOS, MOSFET_23_1_L_gm3_NMOS, MOSFET_23_1_W_gm3_NMOS, MOSFET_8_2_W_gm1_PMOS.

### A. Yan_AZ_Pin_3 (D = 36, 26 continuous; M held in the finish: 10)

| stage | line | FOML+FOMS | P mW | SR V/µs | GBW MHz | PM ° | Gain dB | Ts µs | PSRR+ | PSRR− | CMRR | vn mVrms | |vos| mV | TC ppm/°C | Area | met | ripple mV | calls | CPU-h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default (call 0) | 0 | 1.939e+05 | 0.0544 | 0.00508 | 0.699 | -32.5 | 149 | 39.7 | -154 | -150 | -154 | 0.186 | 0 | 0.000808 | 70.9 | 9/11 | 2.3 | 1 | 0.00 |
| first feasible | 1 | 1.007e+05 | 0.353 | 1.12 | 1.25 | 46.9 | 101 | 0.936 | -78.3 | -72.1 | -68.5 | 0.111 | 0.308 | 9.76 | 104 | 11/11 | 0 | 2 | 0.01 |
| episode best | 275 | 1.652e+05 | 0.227 | 0.728 | 1.77 | 45.2 | 100 | 0.61 | -87.9 | -83.4 | -95 | 0.123 | 0.5 | 9.04 | 118 | 11/11 | 0 | 301 | 1.87 |
| finished best | f1167 | 3.067e+05 | 0.114 | 0.372 | 1.97 | 50.5 | 107 | 0.966 | -88.4 | -95.6 | -91.8 | 0.136 | 0.322 | 4.24 | 116 | 11/11 | 0 | 1237 | 8.10 |
| finish best, oscillating | f | 3.627e+05 | 0.119 | 0.351 | 2.52 | 58.1 | 108 | 0.938 | -90 | -89 | -124 | 0.193 | 0.343 | 4.49 | 125 | 11/11 | 0.13 | – | – |
| finish end point | f | 4.091e+05 | 0.104 | 0.329 | 2.5 | 42.2 | 108 | 1.08 | -87.4 | -86.1 | -111 | 0.199 | 0.399 | 4.54 | 122 | 9/11 | 0.092 | – | – |

SLSQP: status 8 (Positive directional derivative for linesearch), 41 iterations, 1237 calls, 2659 s wall. Box edges at the finished best: none.

### A. Qu2017_AZC_Pin_3 (D = 38, 28 continuous; M held in the finish: 10)

| stage | line | FOML+FOMS | P mW | SR V/µs | GBW MHz | PM ° | Gain dB | Ts µs | PSRR+ | PSRR− | CMRR | vn mVrms | |vos| mV | TC ppm/°C | Area | met | ripple mV | calls | CPU-h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default (call 0) | 0 | 8.402e+04 | 0.076 | 0.00473 | 0.35 | 53.5 | 97.9 | NS | -28.4 | -28.5 | -96.2 | 0.255 | 2.34 | 42.6 | 74.8 | 6/11 | 0 | 1 | 0.01 |
| first feasible | 1 | 4.652e+04 | 3.39 | 0.932 | 7.83 | 61.1 | 105 | 0.903 | -72.1 | -73.7 | -86.5 | 0.413 | 0.259 | 21 | 144 | 11/11 | 0 | 2 | 0.01 |
| episode best | 135 | 1.342e+05 | 2.02 | 0.397 | 14.6 | 45.3 | 108 | 0.997 | -69.3 | -70.5 | -86.1 | 0.929 | 0.249 | 27.9 | 140 | 11/11 | 0.00012 | 160 | 1.26 |
| finished best | f26 | 1.343e+05 | 2.01 | 0.397 | 14.6 | 45.3 | 108 | 0.997 | -70.7 | -72.1 | -86 | 0.928 | 0.113 | 24.7 | 140 | 11/11 | 0 | 2337 | 21.21 |
| finish best, oscillating | f | 1.437e+05 | 2.02 | 0.397 | 15.7 | 46 | 108 | 0.912 | -69.3 | -70.5 | -86.1 | 0.53 | 0.249 | 27.9 | 140 | 11/11 | 0.67 | – | – |
| finish end point | f | 8.082e+05 | 0.198 | 0.434 | 8.45 | -32.4 | 102 | 1.36 | -77.5 | -67.1 | -69.9 | 0.399 | 0.157 | 10.7 | 122 | 9/11 | 0.16 | – | – |

SLSQP: status 8 (Positive directional derivative for linesearch), 72 iterations, 2337 calls, 165 s wall. Box edges at the finished best: MOSFET_0_14_W_BIASCM_PMOS.

## Appendix B. AC readings at the episode and finished bests

From `obj/ac_cross.py` (`obj/ac/final/table.md`). Every design was re-solved, and each re-solve reproduced its
logged objective.

- **design:** line:N is the episode best; fin:N is the finisher's best call.
- **f_c:** the first 0 dB crossing.
- **Single-pole reference:** 20 dB at f_c/10, 9.5 dB at f_c/3 and −3.5 dB at 1.5 f_c.

| circuit | design | objective | GBW MHz (first 0 dB crossing) | PM deg | 0 dB crossings | gain at fc/10 dB | gain at fc/3 dB | gain first below 6 dB at MHz | gain at 1.5 fc dB | ripple 351-401 us mV |
|---|---|---|---|---|---|---|---|---|---|---|
| Alfio_RAFFC | line:127 | 4956.61 | 2.071 | 47.59 | 1 | 19.354 | 9.01 | 1.0 | -4.199 | 0 |
| Fan_SMC | line:450 | 8825.42 | 12.819 | 45.10 | 1 | 18.118 | 7.862 | 6.30957 | -2.195 | 0 |
| HoiLee_AFFC | line:336 | 3868.98 | 5.601 | 45.60 | 1 | 9.658 | 1.184 | 1.0 | -9.061 | 0 |
| Leung_DFCFC1 | line:76 | 1282.74 | 2.167 | 46.12 | 1 | 16.774 | 7.016 | 1.0 | -5.828 | 0 |
| Leung_DFCFC2 | line:199 | 3615.74 | 4.344 | 45.05 | 1 | 21.287 | 9.684 | 2.51189 | -3.96 | 1e-05 |
| Leung_NMCF | line:331 | 1645.43 | 1.560 | 45.09 | 1 | 16.208 | 6.18 | 0.63096 | -4.25 | 1e-05 |
| Leung_NMCNR | line:257 | 3028.51 | 10.937 | 45.02 | 1 | 6.547 | 3.41 | 1.25893 | -7.102 | 0 |
| Peng_ACBC | line:390 | 4972.87 | 2.957 | 45.01 | 1 | 21.391 | 10.787 | 1.99526 | -4.898 | 0 |
| Peng_IAC | line:138 | 7720.86 | 5.003 | 45.28 | 1 | 17.266 | 7.075 | 1.99526 | -1.733 | 0 |
| Qu2017_AZC | line:135 | 134170 | 14.633 | 45.28 | 1 | 19.804 | 9.048 | 7.94328 | -0.822 | 0.00012 |
| Ramos_PFC | line:128 | 1174.82 | 3.312 | 45.19 | 1 | 13.621 | 4.066 | 1.0 | -6.209 | 2e-05 |
| Sau_CFCC | line:152 | 11429 | 2.987 | 47.21 | 1 | 16.931 | 7.421 | 1.58489 | -5.361 | 0 |
| Yan_AZ | line:275 | 165244 | 1.774 | 45.16 | 1 | 18.997 | 9.497 | 1.0 | -4.332 | 0 |
| Alfio_RAFFC | fin:1546 | 6694.36 | 1.584 | 46.96 | 1 | 20.196 | 9.755 | 1.0 | -4.733 | 1e-05 |
| Fan_SMC | fin:1651 | 22532.3 | 5.353 | 45.14 | 1 | 16.815 | 6.675 | 1.99526 | -1.978 | 0 |
| HoiLee_AFFC | fin:1567 | 18081.2 | 5.828 | 45.42 | 1 | 7.085 | 0.772 | 0.79433 | -9.158 | 1e-05 |
| Leung_DFCFC1 | fin:16 | 1283.24 | 2.167 | 46.10 | 1 | 16.772 | 7.015 | 1.0 | -5.83 | 0 |
| Leung_DFCFC2 | fin:12 | 3626.69 | 4.373 | 45.16 | 1 | 21.235 | 9.655 | 2.51189 | -3.953 | 0 |
| Leung_NMCF | fin:11 | 1645.62 | 1.561 | 45.11 | 1 | 16.204 | 6.177 | 0.63096 | -4.259 | 1e-05 |
| Leung_NMCNR | fin:634 | 6968.91 | 74.794 | 51.56 | 1 | 4.153 | 4.904 | 1.99526 | -6.981 | 0 |
| Peng_ACBC | fin:454 | 20767.1 | 4.621 | 45.04 | 1 | 18.119 | 7.877 | 1.99526 | -3.319 | 6e-05 |
| Peng_IAC | fin:687 | 17090.6 | 24.708 | 56.61 | 1 | 18.137 | 7.857 | 12.58925 | -0.844 | 0 |
| Qu2017_AZC | fin:26 | 134310 | 14.629 | 45.26 | 1 | 19.806 | 9.052 | 7.94328 | -0.833 | 0 |
| Ramos_PFC | fin:527 | 1434.76 | 5.039 | 48.86 | 1 | 14.214 | 4.575 | 1.58489 | -6.148 | 1e-05 |
| Sau_CFCC | fin:110 | 13384.7 | 2.766 | 46.92 | 1 | 19.405 | 10.307 | 1.99526 | -4.283 | 0 |
| Yan_AZ | fin:1167 | 306744 | 1.968 | 50.54 | 1 | 20.338 | 9.354 | 1.0 | -2.847 | 0 |
