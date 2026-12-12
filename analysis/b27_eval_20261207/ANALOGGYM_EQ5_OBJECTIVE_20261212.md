# AnalogGym Eq. 5 objective (FOML + FOMS) on the T1 solver of record, 2026-12-12

Order: coordinator, 12-11 22:30, five steps. This file is at the checkpoint after step 2. Steps 3 to 5 are running.

It sits beside `ANALOGGYM_FEASIBILITY_20261211.md` at the worktree path, because the hook blocks writes in the main
checkout. Logs are under `/trace/scratch/biosimmlab/wxu2/dopt/agfeas_20261211/obj/` on trace.

## Checkpoint after step 2

- **Solver of record:** built as `obj/sor.py`. One call takes a median of 17.5 CPU-s; p90 is 22.9 and the maximum
  27.3 (58 calls).
- **Slew rate:** settled from `perf_extraction_amp.py`, the extraction script; see 1.2.
  - The upstream rule makes the falling-edge term a slope taken at the input's falling instant. ngspice writes that
    instant twice, so the term is ±inf or NaN.
  - In practice SR is therefore the slope of the rising edge at its midpoint.
  - When the falling term is NaN there is no slew rate. That was the cause on Peng_ACBC B on the 1 µs bench.
- **All 45 feasible designs on record are feasible on the solver of record.** These are every distinct feasible
  parameter set of attempt A and attempt B. Each now has an objective.
- **All 13 clamped upstream defaults are infeasible.**

Best objective on record per circuit, against the paper's Table 6 FOML + FOMS baseline:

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

None of these designs was searched for the objective.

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
- **Logged on every call:** the end-window peak-to-peak of the output over 151–201 µs and 351–401 µs, the number of
  duplicated time points, and the call's CPU seconds (children's rusage).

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

**Full metrics.** Ts is in µs; "ripple end" is the output's peak-to-peak over 151–201 µs and 351–401 µs; "dup t" counts duplicated time points.

| Circuit | Design | PM | gain | Ts (rise/fall) us | PSRR+/- | CMRR | vn | vos | TC | area | ripple end mV | dup t |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Leung_NMCF | default (clamped) | -60.08 | 96.63 | - (-/-) | -35.9/-59.15 | -36.51 | 0.264 | 0.923 | 25.4 | 93.32 | 369/358 | 10 |
| Leung_NMCF | A line 3 | 50.89 | 127.6 | 0.4406 (0.4226/0.4406) | -74.51/-79.13 | -82.26 | 0.139 | -0.29 | 1.13 | 175.7 | 0.317/0 | 10 |
| Leung_NMCF | B call 585 | 50.84 | 107.4 | 0.2546 (0.1606/0.2546) | -73.98/-94.83 | -73.06 | 0.0849 | 0.102 | 1.08 | 146.9 | 0.179/0 | 10 |
| Leung_NMCF | B call 68 (B best) | 64.05 | 107.3 | 0.5386 (0.3686/0.5386) | -62.04/-69.53 | -66.88 | 0.0734 | -0.403 | 0.215 | 159.3 | 0.0504/0 | 10 |
| Leung_NMCNR | default (clamped) | -18.7 | 122.4 | - (-/-) | -78.57/-82.21 | -88.05 | 0.221 | -0.155 | 0.963 | 93.56 | 810/596 | 10 |
| Leung_NMCNR | A line 12 | 80.04 | 134.2 | 0.586 (0.5586/0.586) | -85.73/-87.92 | -98.9 | 0.0533 | -0.0946 | 0.577 | 346.1 | 0.378/0 | 10 |
| Leung_NMCNR | B call 43 (B best) | 87.72 | 116.4 | 0.6578 (0.5705/0.6578) | -73.43/-91.96 | -74.46 | 0.187 | 0.232 | 1.87 | 202.6 | 0.128/0 | 10 |
| Leung_DFCFC1 | default (clamped) | 10.16 | 122.9 | - (-/6.673) | -47.55/-53.21 | -53.95 | 0.182 | 2.58 | 20 | 152.3 | 98.1/1e-05 | 10 |
| Leung_DFCFC1 | A line 1 | 82.93 | 119.6 | 0.3425 (0.3226/0.3425) | -75.21/-77.26 | -88.99 | 0.224 | -0.498 | 5.29 | 175.7 | 0.271/0 | 10 |
| Leung_DFCFC1 | A line 2 | 68.95 | 119.7 | 0.2305 (0.2266/0.2305) | -75.21/-77.26 | -88.99 | 0.218 | -0.498 | 5.29 | 145.2 | 0.272/0 | 10 |
| Leung_DFCFC1 | A line 3 | 82.42 | 119.6 | 0.3405 (0.3266/0.3405) | -75.21/-77.26 | -88.99 | 0.213 | -0.498 | 5.29 | 175.6 | 0.271/0 | 10 |
| Leung_DFCFC1 | A line 4 | 85.72 | 119.6 | 0.3325 (0.3206/0.3325) | -75.21/-77.26 | -88.99 | 0.267 | -0.498 | 5.29 | 169.3 | 0.271/0 | 10 |
| Leung_DFCFC1 | B call 140 (B best) | 81.65 | 102.2 | 0.3906 (0.3686/0.3906) | -74.81/-74.29 | -94.41 | 0.162 | -0.108 | 5.55 | 118.1 | 0.00115/1e-05 | 10 |
| Leung_DFCFC1 | B call 861 | 70.75 | 114.2 | 0.3686 (0.3686/0.3546) | -77.64/-78.43 | -100.5 | 0.147 | -0.259 | 1.82 | 233.6 | 0.055/0 | 10 |
| Leung_DFCFC2 | default (clamped) | 77.2 | 108.4 | 2.806 (2.806/0.3374) | -70.63/-79.25 | -67.81 | 0.281 | 0.0294 | 0.467 | 192.4 | 0.365/0 | 10 |
| Leung_DFCFC2 | A line 13 | 84.45 | 106.5 | 0.7376 (0.7376/0.3674) | -70.16/-80.41 | -67.73 | 0.42 | 0.0354 | 0.391 | 192.5 | 0.365/0 | 10 |
| Leung_DFCFC2 | B call 547 (B best) | 87.32 | 103.5 | 0.4646 (0.4066/0.4646) | -104.2/-78.95 | -78.01 | 0.689 | 0.228 | 1.07 | 103.8 | 0.017/1e-05 | 10 |
| Alfio_RAFFC | default (clamped) | - | -15.37 | - (-/-) | -12/-3.537 | -24.12 | 0.104 | -343 | 1.39e+03 | 114.2 | 0.00118/0 | 10 |
| Alfio_RAFFC | A line 5 | 55.51 | 116.7 | 0.5806 (0.5806/0.3006) | -67.24/-89.34 | -67.91 | 0.139 | -0.00978 | 0.905 | 152.4 | 0.0241/0 | 10 |
| Alfio_RAFFC | B call 1346 (B best) | 89.1 | 110 | 0.8426 (0.8426/0.7646) | -95.96/-106.6 | -101.9 | 0.125 | -0.209 | 1.37 | 187.7 | 0.0448/0 | 10 |
| Fan_SMC | default (clamped) | 87.38 | 86.79 | - (-/-) | -34.8/-38.42 | -44.21 | 0.527 | -4.67 | 10.2 | 74.22 | 0.00118/0 | 10 |
| Fan_SMC | A line 12 | 83.3 | 123.8 | 0.336 (0.3106/0.336) | -73.56/-77.9 | -81.73 | 0.434 | -0.267 | 1.37 | 233.4 | 0.289/0 | 10 |
| Fan_SMC | B call 196 (B best) | 80.32 | 100.8 | 0.2426 (0.2006/0.2426) | -90.94/-76.83 | -78.08 | 0.447 | 0.038 | 0.115 | 84.23 | 0.193/0 | 10 |
| Fan_SMC | B call 283 | 81.87 | 118 | 0.5366 (0.5186/0.5366) | -95.98/-89.96 | -95.33 | 0.446 | -0.0694 | 0.473 | 164.3 | 0.395/0 | 10 |
| Fan_SMC | B call 288 | 46 | 109.4 | 0.3924 (0.3026/0.3924) | -82.71/-82.55 | -106.3 | 0.245 | -0.176 | 1.69 | 86.72 | 0.00176/0 | 10 |
| Fan_SMC | B call 519 | 57.33 | 104.3 | 0.1846 (0.1846/0.1686) | -66.69/-65.96 | -86.65 | 0.367 | -0.26 | 2.54 | 102.8 | 0.0722/1e-05 | 10 |
| Fan_SMC | B call 687 | 84.98 | 126 | 0.4697 (0.4697/0.2573) | -66.98/-85.59 | -68.06 | 0.27 | 0.365 | 4.07 | 129.5 | 0.0385/0 | 10 |
| HoiLee_AFFC | default (clamped) | 14.41 | 90.08 | 3.839 (2.851/3.839) | -39.24/-71.4 | -39.01 | 0.529 | -0.0163 | 20.3 | 151.1 | 0.0113/0 | 10 |
| HoiLee_AFFC | A line 26 | 54.06 | 121.3 | 0.4026 (0.1686/0.4026) | -98.63/-102.8 | -94.04 | 0.131 | 0.0955 | 0.802 | 178.7 | 0.276/0 | 10 |
| HoiLee_AFFC | A line 28 | 65.96 | 121.3 | 0.3986 (0.1606/0.3986) | -98.63/-102.8 | -94.04 | 0.123 | 0.0955 | 0.802 | 184.7 | 0.277/0 | 10 |
| HoiLee_AFFC | B call 5656 (B best) | 63.51 | 102.4 | 0.3619 (0.1416/0.3619) | -68.23/-65.83 | -77.66 | 0.219 | -0.0779 | 1.94 | 252.9 | 0.0322/0 | 10 |
| Peng_ACBC | default (clamped) | 62.02 | 94.16 | 3.309 (3.309/2.001) | -34.31/-48.18 | -36.26 | 0.279 | 2.31 | 18.3 | 118.9 | 0.00211/0 | 10 |
| Peng_ACBC | A line 13 | 85.64 | 127.6 | 0.4406 (0.3926/0.4406) | -97.21/-107.9 | -94.8 | 0.143 | 0.0692 | 0.56 | 193.7 | 0.0552/0 | 10 |
| Peng_ACBC | A line 14 | 87.58 | 127.4 | 0.7386 (0.6586/0.7386) | -97.21/-107.9 | -94.8 | 0.129 | 0.0692 | 0.56 | 250 | 0.0549/0 | 10 |
| Peng_ACBC | A line 15 | 87.51 | 127.4 | 0.7386 (0.6586/0.7386) | -97.21/-107.9 | -94.8 | 0.128 | 0.0692 | 0.56 | 243.4 | 0.0549/0 | 10 |
| Peng_ACBC | B call 2409 (B best) | 73.65 | 104.7 | 0.4726 (0.2986/0.4726) | -97.2/-98.75 | -90.12 | 0.286 | 0.414 | 5.97 | 178.4 | 2e-05/0 | 10 |
| Peng_IAC | default (clamped) | 17.97 | 114 | 0.8746 (0.8746/0.1926) | -76.11/-80.05 | -84.56 | 0.357 | 0.56 | 3.39 | 77.87 | 0.00117/0 | 10 |
| Peng_IAC | A line 3 | 87.06 | 131.5 | 0.4104 (0.2826/0.4104) | -99.56/-92.74 | -97.85 | 0.176 | 0.0101 | 0.705 | 195 | 0.176/1e-05 | 10 |
| Peng_IAC | A line 4 | 88.6 | 130.9 | 0.8324 (0.7466/0.8324) | -99.56/-92.74 | -97.85 | 0.169 | 0.0101 | 0.705 | 265.9 | 0.176/1e-05 | 10 |
| Peng_IAC | B call 197 (B best) | 84.72 | 106.8 | 0.2063 (0.1964/0.2063) | -72.16/-72.77 | -98.46 | 0.25 | -0.235 | 3.38 | 125.7 | 0.0806/0 | 10 |
| Peng_IAC | B call 526 | 65.28 | 107.7 | 0.3246 (0.3246/0.1026) | -74.43/-72.98 | -88.3 | 0.141 | 0.0342 | 3.93 | 131.5 | 0.0397/1e-05 | 10 |
| Peng_IAC | B call 642 | 69.57 | 105.8 | 0.3586 (0.3166/0.3586) | -91.18/-91.17 | -105.8 | 0.142 | -0.0958 | 1.35 | 139.7 | 0.00026/0 | 10 |
| Peng_IAC | B call 880 | 87.72 | 127.8 | 0.4946 (0.4946/0.2286) | -82.19/-78.91 | -88.86 | 0.289 | -0.152 | 0.0881 | 93.27 | 0.00051/0 | 10 |
| Qu2017_AZC | default (clamped) | 53.54 | 97.94 | - (-/15.32) | -28.45/-28.46 | -96.25 | 0.255 | -2.34 | 42.6 | 74.8 | 1.54/0 | 10 |
| Qu2017_AZC | A line 55 | 61.47 | 103.9 | 0.7115 (0.7115/0.6542) | -68.94/-70.13 | -85.67 | 0.374 | -0.242 | 28.7 | 143.9 | 0.00124/0 | 10 |
| Ramos_PFC | default (clamped) | -53.39 | 133.7 | - (-/-) | -87.26/-88.08 | -108.6 | 0.0531 | -0.0846 | 0.749 | 309.8 | 327/323 | 10 |
| Ramos_PFC | A line 5 | 73.12 | 128 | 0.5846 (0.5426/0.5846) | -83.91/-85.19 | -101.6 | 0.0612 | -0.108 | 1.03 | 311.3 | 0.271/1e-05 | 10 |
| Ramos_PFC | B call 112 | 82.36 | 108 | 0.5006 (0.4446/0.5006) | -91.4/-82.35 | -85.45 | 0.156 | -0.0291 | 1.18 | 116.8 | 0.00316/0 | 10 |
| Ramos_PFC | B call 13 (B best) | 45.38 | 106.5 | 0.3306 (0.3086/0.3306) | -90.08/-85.37 | -91.29 | 0.158 | -0.0285 | 0.827 | 233.2 | 0.0106/0 | 10 |
| Ramos_PFC | B call 284 | 64.93 | 112.8 | 0.2606 (0.2606/0.2506) | -98.57/-86.52 | -88.47 | 0.0854 | -0.0399 | 0.294 | 222.3 | 0.0843/0 | 10 |
| Ramos_PFC | B call 402 | 54.15 | 110.3 | 0.1426 (0.1426/0.1426) | -79.15/-104.6 | -79.88 | 0.218 | -0.299 | 1.83 | 83.62 | 0.198/1e-05 | 10 |
| Sau_CFCC | default (clamped) | 12.68 | 99.64 | - (-/-) | -26.83/-41.17 | -28.68 | 1.41 | 13 | 10.6 | 36.11 | 0.00434/0.509 | 10 |
| Sau_CFCC | A line 32 | 53.68 | 112 | 0.2406 (0.1866/0.2406) | -89.46/-95.32 | -94.42 | 0.188 | 0.0364 | 0.217 | 96.3 | 0.021/0 | 10 |
| Sau_CFCC | B call 2516 (B best) | 76.36 | 103.9 | 0.6486 (0.6486/0.2543) | -72.73/-75.38 | -83.47 | 0.347 | 0.328 | 5.36 | 121.3 | 0.00279/0 | 10 |
| Yan_AZ | default (clamped) | -32.49 | 149.1 | 39.66 (39.66/17.03) | -153.7/-149.8 | -153.9 | 0.186 | 0 | 0.000808 | 70.9 | 0.477/2.27 | 10 |
| Yan_AZ | A line 14 | 47.22 | 103 | 0.8394 (0.8394/0.833) | -80.12/-73.6 | -70.05 | 0.0962 | -0.293 | 8.4 | 123.2 | 0.0003/0 | 10 |
| Yan_AZ | A line 17 | 48.43 | 101.4 | 0.9629 (0.9629/0.8612) | -78.35/-72.12 | -68.47 | 0.111 | -0.308 | 9.76 | 109.2 | 0.0002/0 | 10 |
| Yan_AZ | A line 18 | 52.69 | 101.3 | 0.8696 (0.8646/0.8696) | -78.02/-72.07 | -68.33 | 0.11 | -0.314 | 10 | 123.2 | 0.0002/0 | 10 |

