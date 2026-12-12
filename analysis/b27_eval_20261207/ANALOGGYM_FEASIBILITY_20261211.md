# AnalogGym amplifier specification (paper Eq. 5): measured feasibility, 2026-12-11

The question, in the owner's words (12-11): "analoggym他们不行不代表我们不行 你有测过比如你自己行不行吗". It was answered
by doing it, in two ways on AnalogGym's own benches:

- **Attempt A:** Claude sized each circuit by circuit reasoning, reading the full bench output after every call.
- **Attempt B:** differential evolution minimising the summed normalised violation, at most 10,000 solver calls per
  circuit, starting from the upstream default sizing.

Everything ran on trace CPU nodes (ngspice 44.2, sky130 tt). Logs are in `/trace/scratch/biosimmlab/wxu2/dopt/agfeas_20261211`.
This file is written at the worktree path, because the hook blocks writes in the main checkout. A copy is in the
coordinator's notes folder.

## Result

**The four Table 7 amplifiers (Leung NMCF, NMCNR, DFCFC1, DFCFC2) at the Eq. 5 load of 100 pF.**
- Both attempts met all 11 Eq. 5 limits on all four circuits.
- Each feasible design was re-solved once on the exact bench from a fresh process, and was still feasible.
- Attempt A used 6 to 16 calls per circuit, counting the exact re-solves.
- Attempt B found its first feasible design at call 44 to 548.
- None of the paper's 12 Table 7 rows meets Eq. 5. Settling time is 3.6 to 39.4 µs in every row, against a limit of 1 µs.

**Noise reading (all results in this file).** vn is read as the total output noise of the bench's unity-gain buffer.
This reading is **set here**, because the upstream extraction code computes no noise at all; see "Noise limit: two
readings". Read the other way, as input-referred noise, the same designs give a different picture: attempt A meets
vn on PFC only, and attempt B on no circuit. Neither attempt searched under that reading.

**The other ten vendored amplifiers, each at its Table 6 load.**

Attempt A met all limits on nine of the ten. Each design was re-solved exactly from a fresh process and was still
feasible.

| Circuit | Load |
|---|---|
| RAFFC | 500 pF |
| SMC | 120 pF |
| AFFC | 120 pF |
| ACBC | 500 pF |
| IAC | 150 pF |
| PFC | 130 pF |
| CFCC | 500 pF |
| AZ | 15 nF |
| AZC | 18 nF |

How AZ and AZC were reached:
- Sizing from the upstream default stalled. Their output never settled: AZ went into a large-signal limit cycle, and
  AZC carried a real 74 ns oscillation.
- Attempt B's best designs settled, but fell short on gain: AZ 96.7 dB, AZC 88.3 dB.
- Attempt A then started from B's best designs and closed the gain by circuit reasoning. The steps are under
  "Circuits closed from attempt B's designs". Those calls are logged as attempt-A calls, with B's design file as
  their base.

Attempt B met all limits on seven of the ten: RAFFC, SMC, AFFC, ACBC, IAC, PFC and CFCC. Each exact re-solve was
feasible.

**Not met by either attempt: Song_DACFC (800 pF).**

| Attempt | Best design | Limits met | Gap |
|---|---|---|---|
| A, from the upstream default | f1 | 8/11 | PM 112.7°, oscillation, \|vos\| 0.557 mV; gain 104.9 dB |
| A, from B's design | k1 | 10/11 | gain 65.4 dB |
| B | best | 9/11 | gain 66.3 dB; bench Ts 1.09 µs, which is 0.42 µs at a 2 ns step |

DACFC is **not shown infeasible**. The mechanisms found are under "Circuit not met".

**Attempt B overall: 11 of 14 circuits met.** These are the Table 7 four and seven of the others. Job 784527 ran
6.4 h with 24 worker processes.

| Circuit | Limits met | Gap | Calls |
|---|---|---|---|
| AZC | 10/11 | gain 88.3 dB | 9,690 |
| AZ | 10/11 | gain 96.7 dB | 9,720 |
| DACFC | 9/11 | gain 66.3 dB; bench Ts 1.09 µs | 9,900 |

The three runs above used the whole budget: 10,000 calls rounded down to whole generations.

**Attempt A overall: 13 of 14 circuits met**, with 6 to 59 calls per circuit.

| Circuit | CL | A: limits met (search) | A: exact re-solve | A: solver calls | B: limits met (search) | B: exact re-solve | B: calls (first feasible) |
|---|---|---|---|---|---|---|---|
| Leung_NMCF | 100 pF | 11/11 (line 3) | 11/11, feasible True (logs/A_exact_resolve.jsonl) | 6 | 11/11 | 11/11, feasible True | 720 (69) |
| Leung_NMCNR | 100 pF | 11/11 (line 12) | 11/11, feasible True (line 13) | 14 | 11/11 | 11/11, feasible True | 660 (44) |
| Leung_DFCFC1 | 100 pF | 11/11 (line 2) | 11/11, feasible True (line 9) | 11 | 11/11 | 11/11, feasible True | 900 (141) |
| Leung_DFCFC2 | 100 pF | 11/11 (line 13) | 11/11, feasible True (line 15) | 16 | 11/11 | 11/11, feasible True | 810 (548) |
| Alfio_RAFFC | 500 pF | 11/11 (line 5) | 11/11, feasible True (line 9) | 10 | 11/11 | 11/11, feasible True | 1620 (1347) |
| Fan_SMC | 120 pF | 11/11 (line 12) | 11/11, feasible True (line 13) | 14 | 11/11 | 11/11, feasible True | 690 (197) |
| HoiLee_AFFC | 120 pF | 11/11 (line 26) | 11/11, feasible True (line 30) | 31 | 11/11 | 11/11, feasible True | 5940 (5657) |
| Peng_ACBC | 500 pF | 11/11 (line 13) | 11/11, feasible True (line 17) | 18 | 11/11 | 11/11, feasible True | 2475 (2410) |
| Peng_IAC | 150 pF | 11/11 (line 3) | 11/11, feasible True (line 5) | 6 | 11/11 | 11/11, feasible True | 930 (198) |
| Qu2017_AZC | 1.8e+04 pF | 11/11 (line 55) | 11/11, feasible True (line 58) | 59 | 10/11 | 10/11, feasible False | 9690 (None) |
| Ramos_PFC | 130 pF | 11/11 (line 5) | 11/11, feasible True (line 9) | 10 | 11/11 | 11/11, feasible True | 720 (14) |
| Sau_CFCC | 500 pF | 11/11 (line 32) | 11/11, feasible True (line 34) | 35 | 11/11 | 11/11, feasible True | 2610 (2517) |
| Song_DACFC | 800 pF | 10/11 (line 26) | not run (search design infeasible) | 49 | 9/11 | 9/11, feasible False | 9900 (None) |
| Yan_AZ | 1.5e+04 pF | 11/11 (line 14) | 11/11, feasible True (line 22) | 24 | 10/11 | 10/11, feasible False | 9720 (None) |

Columns: "limits met" counts Eq. 5's 11 checks:
- PM ≥ 45° and PM ≤ 90°
- gain > 100 dB
- Ts < 1 µs
- PSRR+ and PSRR− < −60 dB
- CMRR < −60 dB
- vn < 1 mVrms
- |vos| < 0.5 mV
- TC < 100 ppm/°C
- area < 500

"A solver calls" counts every call logged for the circuit, including op-table re-runs and exact re-solves. The extra
runs that were not logged as calls are listed in `logs/A_reruns_not_in_jsonl.txt`: 2 ns-step checks, and re-runs
that kept the waveform directory.

For B the table gives the total calls, with the call of the first feasible design in brackets. B stops at the end of
the first generation whose best member meets every limit, so the total is the first-feasible call rounded up to the
end of its generation.

## The paper's Table 7 beside ours (four amplifiers, 100 pF)

Sources:
- Paper values: arXiv 2409.08534v1, Table 7, as printed. They are averages of ten runs of 1,000 simulations each.
  The paper prints a single PSRR. We report PSRR+ / PSRR−.
- Our values: the exact re-solve of the best design.

**Leung_NMCF, 100 pF**

| Metric | Eq. 5 limit | GCNRL | WEIBO | cVTSBO | ours A (exact re-solve) | ours B (exact re-solve) |
|---|---|---|---|---|---|---|
| PM (deg) | 45 to 90 | 62.2 | 54.6 | 59.5 | 50.89 | 64.05 |
| Gain (dB) | > 100 | 121.6 | 126.7 | 137.2 | 127.6 | 107.3 |
| PSRR (dB) | < -60 | -72.3 | -71.5 | -70.3 | -74.51 / -79.13 | -62.04 / -69.53 |
| CMRR (dB) | < -60 | -72.4 | -74.8 | -69.4 | -82.26 | -66.88 |
| vn (mVrms) | < 1 | 0.12 | 0.08 | 0.04 | 0.139 | 0.0734 |
| vos (mV) | < 0.5 | 0.05 | 0.06 | 0.03 | -0.29 | -0.403 |
| TC (ppm/C) | < 100 | 15.2 | 10.4 | 4.6 | 1.13 | 0.214 |
| Ts (us) | < 1 | 9.7 | 8.3 | 3.6 | 0.543 | 0.617 |
| Area | < 500 | 142.5 | 156.2 | 139.7 | 175.7 | 159.3 |
| Solver calls | | 5284.6 | 826.1 | 122.4 | 6 (all calls, incl. exact re-solves) | 69 to first feasible, 720 in all |

**Leung_NMCNR, 100 pF**

| Metric | Eq. 5 limit | GCNRL | WEIBO | cVTSBO | ours A (exact re-solve) | ours B (exact re-solve) |
|---|---|---|---|---|---|---|
| PM (deg) | 45 to 90 | 71.6 | 63.2 | 60.3 | 80.04 | 87.72 |
| Gain (dB) | > 100 | 119.4 | 116.2 | 123.4 | 134.2 | 116.4 |
| PSRR (dB) | < -60 | -68.2 | -65.2 | -58.3 | -85.73 / -87.92 | -73.43 / -91.96 |
| CMRR (dB) | < -60 | -74.6 | -51.6 | -46.2 | -98.9 | -74.46 |
| vn (mVrms) | < 1 | 0.5 | 0.3 | 0.6 | 0.0533 | 0.187 |
| vos (mV) | < 0.5 | 0.5 | 0.4 | 0.5 | -0.0946 | 0.232 |
| TC (ppm/C) | < 100 | 44.5 | 19.6 | 27.2 | 0.586 | 1.87 |
| Ts (us) | < 1 | 18.2 | 12.5 | 14.2 | 0.614 | 0.632 |
| Area | < 500 | 332.4 | 302.4 | 245.6 | 346.1 | 202.6 |
| Solver calls | | 6842 | 796.2 | 116.8 | 14 (all calls, incl. exact re-solves) | 44 to first feasible, 660 in all |

**Leung_DFCFC1, 100 pF**

| Metric | Eq. 5 limit | GCNRL | WEIBO | cVTSBO | ours A (exact re-solve) | ours B (exact re-solve) |
|---|---|---|---|---|---|---|
| PM (deg) | 45 to 90 | 65.2 | 53.1 | 59.4 | 68.95 | 81.65 |
| Gain (dB) | > 100 | 107.5 | 124.3 | 127.1 | 119.7 | 102.2 |
| PSRR (dB) | < -60 | -72.4 | -59.5 | -66.2 | -75.21 / -77.26 | -74.81 / -74.29 |
| CMRR (dB) | < -60 | -63.7 | -68.2 | -67.5 | -88.99 | -94.41 |
| vn (mVrms) | < 1 | 0.3 | 0.5 | 0.4 | 0.218 | 0.162 |
| vos (mV) | < 0.5 | 0.4 | 0.4 | 0.2 | -0.498 | -0.108 |
| TC (ppm/C) | < 100 | 12.5 | 10.6 | 4.4 | 5.29 | 5.55 |
| Ts (us) | < 1 | 19.6 | 13.9 | 16.4 | 0.3 | 0.507 |
| Area | < 500 | 104.5 | 114.6 | 84.1 | 145.2 | 118.1 |
| Solver calls | | 6125.6 | 892.4 | 120.4 | 11 (all calls, incl. exact re-solves) | 141 to first feasible, 900 in all |

**Leung_DFCFC2, 100 pF**

| Metric | Eq. 5 limit | GCNRL | WEIBO | cVTSBO | ours A (exact re-solve) | ours B (exact re-solve) |
|---|---|---|---|---|---|---|
| PM (deg) | 45 to 90 | 67.4 | 59.7 | 60.2 | 84.45 | 87.32 |
| Gain (dB) | > 100 | 112.6 | 109.5 | 128.5 | 106.5 | 103.5 |
| PSRR (dB) | < -60 | -52.4 | -67.4 | -54.8 | -70.16 / -80.41 | -104.2 / -78.95 |
| CMRR (dB) | < -60 | -57.3 | -60.3 | -53.6 | -67.73 | -78.01 |
| vn (mVrms) | < 1 | 0.9 | 0.5 | 0.4 | 0.42 | 0.689 |
| vos (mV) | < 0.5 | 0.9 | 0.6 | 0.7 | 0.0354 | 0.228 |
| TC (ppm/C) | < 100 | 37.2 | 12.6 | 10.4 | 0.392 | 1.07 |
| Ts (us) | < 1 | 36.5 | 39.4 | 28.1 | 0.847 | 0.499 |
| Area | < 500 | 112.6 | 104.5 | 86.3 | 192.5 | 103.8 |
| Solver calls | | 5426.3 | 916.4 | 122.6 | 16 (all calls, incl. exact re-solves) | 548 to first feasible, 810 in all |

Table 8 of the paper (multi-objective, under PVT variations, Eq. 8 corners) has two rows that meet every Eq. 5 number
as printed: NMCF with SMEA (Ts 0.8 µs) and NMCF with MTEA (Ts 0.9 µs). DFCFC1 SMEA prints vos 0.5 mV, which is on the
limit. The other Table 8 rows miss Ts (1.4 to 3.6 µs) or vos (0.6 mV). Our runs use the tt corner only, so they are
not comparable to Table 8's PVT setting.

**DFCFC1: the reported design.** It is d4, log line 2, re-solved exactly as line 9.

| Design | Exact re-solve | PM | Ts (rise / fall) | Reported |
|---|---|---|---|---|
| d4, line 2 | line 9 | 69.0° | 0.30 µs (0.26 / 0.30) | yes |
| d1, line 3 | line 10 | 82.4° | 0.39 µs (0.39 / 0.34) | no; a second feasible design |

- The selection rule takes the earliest feasible search line that also has a feasible exact re-solve with identical
  parameters.
- Line 1 (d3) was feasible, but it was not re-solved, so the rule passes over it.

## Noise limit: two readings

**What upstream says (AnalogGym commit 0a9d1390).**
- **The ngspice flow** has no noise analysis anywhere. This is the flow the order names, and the one run here.
  - No noise statement in `Amplifier/amp_spice_testbench/TB_Amplifier_ACDC.cir` or `TB_Amplifier_Tran.cir`.
  - No noise extraction in `Amplifier/perf_extraction_amp.py`.
  - There is no line to cite.
- **The Spectre netlists** in `Amplifier/spectre_netlist/` each carry one noise analysis. For example, in
  `Leung_DFCFC1_Pin_3` line 89 reads `noise ( VOUT 0 ) noise start=1 stop=10G iprobe=V2`; V2 (line 69) is the source
  on VINP. The same statement is at line 250 in NMCF and NMCNR and at line 88 in DFCFC2.
  - With `iprobe`, Spectre gives both the output noise at VOUT and the noise referred to V2.
  - The file integrates neither and does not say which one Eq. 5's vn is.
  - Its band is 1 Hz to 10 GHz; ours is the ngspice bench's AC range.

**Both quantities come from the same ngspice run.** Both were logged on every call. The run is
`noise v(vout6) Vindc dec 10 0.1 1G` (`agfeas_eval.py` lines 99-100, parsed at 263-268).

| Quantity | ngspice output | Log field | Definition |
|---|---|---|---|
| Output | `onoise_total` | `vn_mVrms` | output noise of the buffer xop5, integrated over 0.1 Hz to 1 GHz |
| Input-referred | `inoise_total` | `vn_in_mVrms` | output noise density divided by the squared gain from Vindc to the output, integrated over the same band |

Below the buffer's unity-gain frequency that gain is about 1, so the two densities agree there. The large
input-referred totals come from the band above it, where the gain falls below 1.

**Per circuit.** Values are in mVrms; the limit is < 1 mVrms. Each row is the reported design: the exact re-solve
where one exists. DACFC A is search line 26, because no DACFC design was feasible. The B values for AZC, AZ and DACFC
are from B's best design, which is infeasible on gain.

| Circuit | Load | A design (line) | A output | A input-referred | B output | B input-referred |
|---|---|---|---|---|---|---|
| NMCF | 100 pF | exact re-solve, `logs/A_exact_resolve.jsonl` | 0.14 met | 1.97 not met | 0.07 met | 3.65 not met |
| NMCNR | 100 pF | 13 | 0.05 met | 1.29 not met | 0.19 met | 2.22 not met |
| DFCFC1 | 100 pF | 9 | 0.22 met | 3.73 not met | 0.16 met | 22.05 not met |
| DFCFC2 | 100 pF | 15 | 0.42 met | 4.91 not met | 0.69 met | 56.55 not met |
| RAFFC | 500 pF | 9 | 0.14 met | 3.99 not met | 0.12 met | 1.60 not met |
| SMC | 120 pF | 13 | 0.43 met | 5.71 not met | 0.45 met | 11.81 not met |
| AFFC | 120 pF | 30 | 0.13 met | 1.27 not met | 0.22 met | 1.53 not met |
| ACBC | 500 pF | 17 | 0.14 met | 3.98 not met | 0.29 met | 660.30 not met |
| IAC | 150 pF | 5 | 0.18 met | 6.67 not met | 0.25 met | 13.00 not met |
| AZC | 18 nF | 58 | 0.37 met | 7.02 not met | 0.39 met | 10.69 not met |
| PFC | 130 pF | 9 | 0.06 met | 0.71 met | 0.16 met | 5.35 not met |
| CFCC | 500 pF | 34 | 0.19 met | 5.77 not met | 0.35 met | 2.22 not met |
| DACFC | 800 pF | 26 (search) | 0.65 met | 35.31 not met | 0.85 met | 23.13 not met |
| AZ | 15 nF | 22 | 0.10 met | 4.60 not met | 0.16 met | 3.96 not met |

**All 11 limits together:**

| Reading | Attempt A | Attempt B |
|---|---|---|
| Output | 13/14 | 11/14 |
| Input-referred | 1/14 (PFC) | 0/14 |

The input-referred column reads out the designs each attempt found while targeting output noise. **Not measured:**
whether designs exist that meet all limits under the input-referred reading.

## What was measured

**Benches**
- AnalogGym commit `0a9d1390` (the clone of github.com/CODA-Team/AnalogGym on trace).
- Two benches, run as written with four changes (`agfeas_eval.py` lines 4-11):
  - `AnalogGym/Amplifier/amp_spice_testbench/TB_Amplifier_ACDC.cir`
  - `AnalogGym/Amplifier/amp_spice_testbench/TB_Amplifier_Tran.cir`
- The four changes:
  - absolute include paths;
  - the subcircuit name of the amplifier under test;
  - `PARAM_CLOAD` set to the problem's load;
  - data written to files instead of plotted, plus one added noise analysis.
- Model: `corners/tt.spice` from the repo's own `RGNN_RL/mosfet_model/sky130_pdk.zip`, the file the bench includes.
- Supply 1.8 V (ACDC line 18). VCM = 0.25 × 1.8 = 0.45 V (line 19).

**Metrics, as the bench and `AnalogGym/Amplifier/perf_extraction_amp.py` define them**
- Gain, CMRR, PSRR+ and PSRR−: vdb at 0.1 Hz.
- GBW: the first 0 dB crossing.
- PM: vp(opout) at that crossing.
- TC: peak-to-peak over average, divided by 165, over −40 to 125 °C in 0.1 °C steps (ACDC line 88), reported ×1e6 as ppm/°C.
- Power and vos: at 25 °C.
- Ts and SR: `analyze_amplifier_performance`, with d0 = 0.01 (line 120). This is a 1 % band.
  Ts = max(rise, fall) of the 0.3 V → 0.5 V → 0.3 V unity-buffer step.

**Two outputs Eq. 5 needs that the backend lacks, added as upstream defines them**
- **Integrated noise.** The paper calls vn "integrated noise" and gives no band and no node. We use the total output
  noise of the bench's unity-gain buffer xop5 over the bench's own AC range, 0.1 Hz to 1 GHz (ACDC line 91).
  The noise input source carries `ac 1`, because ngspice refuses a noise source without an AC value.
  This reading is set here. The input-referred total is logged beside it; see "Noise limit: two readings".
- **Active area.** We use the formula in `perf_extraction_amp.py` lines 196-220:
  sqrt(Σ L·W·M over the variable groups + 5·ΣR[kΩ] + 1085·ΣC[pF]).
  The paper prints the unit as mm² in Tables 6-8 and as µm² in Table 4. The limit of 500 is applied to the number
  the formula gives.

**Variable box**
- Paper Eq. 7: W 0.2–10 µm, L 0.13–1 µm, M 1–100, C 1–100 pF, R 0.1–1000 kΩ, Ibias 1–40 µA.
- W and L are raised to the sky130 model-bin minimum, W ≥ 0.42 µm and L ≥ 0.15 µm, because the tt models have no
  bin below those values.
- M is an integer.

**Loads**
- 100 pF for the Table 7 four (Eq. 5).
- The Table 6 load for every other circuit.

**Search calls and exact calls**
- Search calls run the DC temperature sweep at 1 °C steps with only xop5 in the DC deck. 1 °C is the step of
  AnalogGym's `RGNN_RL/simulations/AMP_NMCF_ACDC.cir` line 88.
- Every design reported as feasible was re-solved once on the exact bench (0.1 °C steps, full deck) in a fresh process.

**How the best design is chosen when no design met every limit**
- Most limits met first.
- Ties are broken by the evaluator's summed normalised violation. A missing metric counts 10.

## Settling time on the bench as shipped

`TB_Amplifier_Tran.cir` line 67 reads `tran 1u 4.01e-4`. That is a 1 µs maximum time step, with trapezoidal
integration, against a 1 µs limit. `perf_extraction_amp.py` line 120 sets d0 = 0.01. Two effects showed up during
attempt A:

1. **The coarse step makes fast, lightly damped poles look under-damped.** The bench then shows ringing that persists,
   while the same design run at a 2 ns step does not ring. Example: CFCC design c13 rang at about 10 MHz for more than
   20 µs on the bench. The bench can therefore fail a design that settles, and its Ts jumps under small sizing changes.
2. **The 1 µs output grid can alias a real oscillation.** CFCC designs c1 to c12 really oscillated, at 300 to
   750 mV peak-to-peak with periods of 100 to 185 ns.

The verdicts in this report count on the bench as shipped. Every feasible design, from A and from B, was also re-run
on the same bench at a 2 ns maximum step (`osc_check.py`). All of them settle there, with rise and fall Ts below 1 µs;
the largest is 0.843 µs (the B design for RAFFC, on the rise). The per-circuit sections give these values.

## Circuits closed from attempt B's designs (AZ, AZC)

Below, a variable is named by its design-variable name, `CAPACITOR_k` and so on. These names differ from the netlist
element names. For example, the Miller capacitor that the AZ netlist calls C0 is `CAPACITOR_1`.

**Yan_AZ, 15 nF. Met: r4, log line 14, re-solved exactly as line 22.**

Path:
1. Sizing from the upstream default stalled at 9/11 (designs z1 to z4). See the earlier record below.
2. B's best design meets everything except gain, at 96.7 dB. Its output stage sits at short L: gmf2 L 0.287, gm3 L 0.505.
3. Starting from B's design:
   - **b3:** gmf2 L 0.5 and gm3 L 1, each at the same W/L, raise the output resistance. Gain becomes 101.4 dB.
     GBW drops from 2.95 to 1.13 MHz, and bench Ts becomes 1.018 µs (0.93 µs at a 2 ns step).
   - **r4:** b3 plus input-pair M 2 → 3 and Miller `CAPACITOR_1` 12.2 → 10 pF, to win back GBW.

Result at the exact re-solve:

| Metric | Value |
|---|---|
| Gain | 103.05 dB |
| PM | 47.2° |
| GBW | 1.28 MHz |
| Ts | 0.91 µs (0.84 / 0.83 µs at a 2 ns step) |
| PSRR | −80.1 / −73.6 dB |
| CMRR | −70.0 dB |
| vos | 0.29 mV |
| Power | 0.35 mW |

r2 (line 17) and r5 (line 18, PM 52.7°) are also feasible. Line 18 was re-solved exactly and stayed feasible.

**Qu2017_AZC, 18 nF. Met: w5, log line 55, re-solved exactly as line 58.**

Path:
1. Sizing from the upstream default stalled at 10/11 (x10, x13): a real 74 ns oscillation.
2. B's best design meets everything except gain, at 88.3 dB. Its op table shows that the PMOS mirror load xm5
   (gds 7.4 µS) sets the first-stage gain at net050.
3. Starting from B's design, the PMOS mirror group was moved to L 0.8 at twice the W/L (W 10, M 5).
   - The longer L lowers the gds of xm5.
   - The doubled W/L offsets the rise of about 0.09 V in |Vth| at that length, which had otherwise pushed the
     diode-side cascode xm14 into triode. That had collapsed PSRR to −36 dB (y2).
   - With R0 15k and R1 40k this gave z7: gain 103.9 dB and 10/11. The miss was vos at −1.01 mV.
4. The offset came from the two regulated cascodes being unbalanced. xm14 sat at vds 0.078 V with gds 236 µS, against
   xm15 at gds 110 µS.
   - Shrinking gm2 moved vos the wrong way, from −1.28 to −1.72 mV (v1 to v8).
   - Raising R0 from 15k to 25k lowers the gate of xm14 and balances the pair (w5).

Result at the exact re-solve:

| Metric | Value |
|---|---|
| Gain | 103.9 dB |
| PM | 61.5° |
| GBW | 9.9 MHz |
| Ts | 0.72 µs (0.71 / 0.65 µs at a 2 ns step) |
| PSRR | −68.9 / −70.1 dB |
| vos | 0.24 mV |

**Earlier record: attempt A on AZ and AZC from the upstream default.** These mechanisms are why those runs stalled.

AZ:
- Best was z3 (line 2), 9/11: PM 112.7°, and a large-signal limit cycle of 0.06 to 0.69 V with a period of about 100 µs.
- The upstream default (line 0) meets 9/11, with PM −32.5° and Ts 140.6 µs.
- Mechanism: conditional stability of the class-AB inner loop. Three poles sit below 5 kHz (output Rout·CL at 15 nF,
  net057, net050), while the inner-loop gain is far above 1.
- The fold current equals the sink (Ib) minus half the tail (Ib): about 0.25 µA at the default, and 3.1 µA in z1.

AZC:
- x10 and x13 reach 10/11, with gain 124 dB, but carry a real 5–9 mV oscillation at a period of about 74 ns.
- The oscillation runs in a local loop through the active zero: net057, R2/C1, xm22, net094, AZC1, AZC2.
- Changing C0, gmf2, R2, C1, R3 or gm2 did not remove it.

## Circuit not met: Song_DACFC, 800 pF

| Design | Limits met | Values |
|---|---|---|
| A from B's design: k1 (line 26), best by the rule | 10/11 | gain 65.4 dB; PM 81.4°, Ts 0.98 µs, vos 0.43 mV |
| B's best | 9/11 | gain 66.3 dB, bench Ts 1.09 µs (0.42 µs at a 2 ns step) |
| A from the upstream default: f1 (line 12) | 8/11 | gain 104.9 dB; PM 112.7°, oscillation (665 mV peak-to-peak at a 2 ns step), \|vos\| 0.557 mV |

So the designs that settle reach about 66 dB of gain, while the designs with gain above 100 dB oscillate or carry offset.

Attempts to raise the gain from B's design:
- Longer output and mirror L (k4, k5, k7): 88.6 to 90.9 dB, but Ts rises to 1.9 µs and PSRR falls below −60 dB.
- gma at L 0.5 (k6): 97.5 dB, but vos becomes 10.6 mV.
- Higher Ib from k4 (m1 to m8): vos of 7 to 20 mV, and the output stops settling.
- gma1 brought from triode back into saturation (n1 to n8): gain stays at 64 to 78 dB. n2 reaches 66.0 dB with
  vos 0.55 mV; the others carry vos of 4 to 11 mV.

The earlier record, from the upstream default, is below.

**Earlier record: attempt A on DACFC from the upstream default.** Best design by the rule: f1 (log line 12), 8/11 limits met.

| Limit | Value | Required |
|---|---|---|
| PM | 112.7° | ≤ 90° |
| Ts | not produced; the output oscillates (665 mV peak-to-peak at the end of the window, 2 ns step) | < 1 µs |
| \|vos\| | 0.557 mV | < 0.5 mV |

The other DACFC designs fell into two groups:
- **g1, g2, g4** (lines 15, 17, 18) are stable at a 2 ns step. Their gain is 90.2 dB (below 100) and their 2 ns-step
  Ts is 1.5 to 4.1 µs.
- **h1 to h4** (Ib 40 µA, larger feed-forward pair) reach a GBW of 7.4 MHz with a PM of 0 to 10°.

Mechanisms read from the op tables:
- **(a) Offset from the C0 current-buffer branch.** The branch devices sit in triode, a structural consequence of the
  low-voltage cascode bias, so the branch balances only when VOUTN = net70. In e1, xm62 carries 33.21 µA and xm71
  carries 32.90 µA into VOUTN, which is the offset. A gma1 of W/L 160 (f1) reduced the offset but did not remove it.
- **(b) Class-AB output inner loop.** It runs through two mirror poles near 30 MHz.
- **(c) Feed-forward pair.** When it is made strong, it dominates and the loop loses phase.

Calls on DACFC:
- 23 from the upstream default.
- 26 from B's design (rounds k, m, n), including op-table re-runs.
- There was no exact re-solve, because no design was feasible.

Attempt B on DACFC ran 9,900 calls. Its best design is the B row of the table above.

At a 2 ns step that design settles in 0.39 µs on the rise and 0.42 µs on the fall. Its bench Ts miss (1.09 µs) is
therefore the coarse-step effect described above. Its real gap is gain: 66.3 dB, which is 33.7 dB short of 100 dB.

## Not measured

- **Corners.** Only tt at nominal conditions. No PVT (the setting of Table 8; Eq. 8 corners at 1.08/1.32 V) and no
  Monte Carlo. The bench supply is 1.8 V, while Table 5 and Eq. 8 list 1.08 to 1.32 V.
- **The paper's protocol.** Its 1,000 simulations per run, averaged over 10 runs, were not reproduced. B is one
  differential-evolution run (seed 0) per circuit. A is one designer pass; on AZ, AZC and DACFC its last rounds start
  from B's best designs.
- **Noise band and node.** The paper gives neither. Ours are stated above.
- **Circuits not run:**
  - Qu_LEC: its spice netlist is 0 bytes upstream.
  - Peng_TCFC and Tan_CLIA: they have netlists but no Table 6 load.
  - Cascode_Miller_Pin_2, Cascode_Null_Pin_1, Davide_ASMIHF_Pin_3 and TwoSt_SMCNR_Pin_2: they have design-variable
    files but no spice netlist.
- **Objectives.** Feasibility only. FOM_AMP, power and area were not optimised.
- **Sizing tables.** They list the design variables. Device W totals inside the netlists (W expressions, `m=`
  multipliers) are as the netlists write them.
- **The 2 ns-step checks.** They were added outside the bench. They support the reading of Ts but do not enter any verdict.

## Files (trace, `/trace/scratch/biosimmlab/wxu2/dopt/agfeas_20261211`)

- Evaluator: `agfeas_eval.py`.
- Attempt A drivers: `a_call.py`, `a_batch.py`, `batch_osc.sh` and the specs in `A_specs/`.
- Fine-step check: `osc_check.py`.
- Attempt B: `ag_de.py`, launched by `run_B.sh`.
- Attempt A logs:
  - every call: `logs/A_<amp>.jsonl`;
  - full exact-run output: `logs/A_<amp>_exact_line<N>.txt`;
  - the NMCF exact re-solve: `logs/A_exact_resolve.jsonl`.
- Attempt B outputs: `B/<amp>/{calls.jsonl, best_params.json, best_resolve_exact.jsonl, summary.json, de.log}`.
- 2 ns-step results: `fine/<tag>.json`.
- Report tables: `report_data.json`, `report_tables.md` and `report_t7.md`, built by `tools/report_data.py`,
  `tools/report_md.py` and `tools/report_t7.py`.

## Per-circuit detail

Each section gives:
- every limit, met or not met, with its value, for the best design of A and of B, at search and at the exact re-solve;
- the other metrics;
- the 2 ns-step settling;
- the sizing.

### Leung_NMCF (100 pF)

| Limit | A search (line 3) | A exact re-solve (logs/A_exact_resolve.jsonl) | B search (call 69) | B exact re-solve |
|---|---|---|---|---|
| PM>=45 | met (50.89) | met (50.89) | met (64.05) | met (64.05) |
| PM<=90 | met (50.89) | met (50.89) | met (64.05) | met (64.05) |
| Gain>100dB | met (127.6) | met (127.6) | met (107.3) | met (107.3) |
| Ts<1us | met (0.5428) | met (0.5428) | met (0.6171) | met (0.6171) |
| PSRR+<-60dB | met (-74.51) | met (-74.51) | met (-62.04) | met (-62.04) |
| PSRR-<-60dB | met (-79.13) | met (-79.13) | met (-69.53) | met (-69.53) |
| CMRR<-60dB | met (-82.26) | met (-82.26) | met (-66.88) | met (-66.88) |
| vn<1mVrms | met (0.1393) | met (0.1393) | met (0.0734) | met (0.0734) |
| |vos|<0.5mV | met (0.2899) | met (0.2899) | met (0.4032) | met (0.4032) |
| TC<100ppm/C | met (1.133) | met (1.133) | met (0.2147) | met (0.2145) |
| Area<500 | met (175.7) | met (175.7) | met (159.3) | met (159.3) |

Other metrics: A search (line 3): gain_dB 127.6, pm_deg 50.89, gbw_Hz 2.57e+06, ts_rise_us 0.478, ts_fall_us 0.5428, ts_us 0.5428, sr_V_per_us 0.7254, psrr_pos_dB -74.51, psrr_neg_dB -79.13, cmrr_dB -82.26, vn_mVrms 0.1393, vos_mV -0.2899, tc_ppm 1.133, area 175.7, power_mW 1.633; A exact re-solve (logs/A_exact_resolve.jsonl): gain_dB 127.6, pm_deg 50.89, gbw_Hz 2.57e+06, ts_rise_us 0.478, ts_fall_us 0.5428, ts_us 0.5428, sr_V_per_us 0.7254, psrr_pos_dB -74.51, psrr_neg_dB -79.13, cmrr_dB -82.26, vn_mVrms 0.1393, vos_mV -0.2899, tc_ppm 1.133, area 175.7, power_mW 1.633; B search (call 69): gain_dB 107.3, pm_deg 64.05, gbw_Hz 3.81e+06, ts_rise_us 0.3913, ts_fall_us 0.6171, ts_us 0.6171, sr_V_per_us 1.667, psrr_pos_dB -62.04, psrr_neg_dB -69.53, cmrr_dB -66.88, vn_mVrms 0.0734, vos_mV -0.4032, tc_ppm 0.2147, area 159.3, power_mW 2.626; B exact re-solve: gain_dB 107.3, pm_deg 64.05, gbw_Hz 3.81e+06, ts_rise_us 0.3913, ts_fall_us 0.6171, ts_us 0.6171, sr_V_per_us 1.667, psrr_pos_dB -62.04, psrr_neg_dB -69.53, cmrr_dB -66.88, vn_mVrms 0.0734, vos_mV -0.4032, tc_ppm 0.2145, area 159.3, power_mW 2.626

2 ns-step transient (same bench, circuit, load and stimulus): A rise 0.423 us, fall 0.441 us, end-window ptp 2e-06 mV; B rise 0.369 us, fall 0.539 us, end-window ptp 1e-06 mV.

A sizing (line 3): `C0=24p C1=4p Ib=20u 0_8_L_BIASCM_PMOS=1 0_8_M_BIASCM_PMOS=4 0_8_W_BIASCM_PMOS=10 10_1_L_gm2_PMOS=1 10_1_M_gm2_PMOS=4 10_1_W_gm2_PMOS=1 11_1_L_gmf2_PMOS=1 11_1_M_gmf2_PMOS=20 11_1_W_gmf2_PMOS=10 17_7_L_BIASCM_NMOS=1 17_7_M_BIASCM_NMOS=4 17_7_W_BIASCM_NMOS=10 21_2_L_LOAD2_NMOS=1 21_2_M_LOAD2_NMOS=4 21_2_W_LOAD2_NMOS=1 23_1_L_gm3_NMOS=0.5 23_1_M_gm3_NMOS=20 23_1_W_gm3_NMOS=10 8_2_L_gm1_PMOS=0.5 8_2_M_gm1_PMOS=20 8_2_W_gm1_PMOS=10`

B sizing: `C0=4.506p C1=18.81p Ib=17.32u 0_8_L_BIASCM_PMOS=0.7404 0_8_M_BIASCM_PMOS=3 0_8_W_BIASCM_PMOS=0.7316 10_1_L_gm2_PMOS=0.7742 10_1_M_gm2_PMOS=3 10_1_W_gm2_PMOS=0.5514 11_1_L_gmf2_PMOS=0.2103 11_1_M_gmf2_PMOS=23 11_1_W_gmf2_PMOS=1.258 17_7_L_BIASCM_NMOS=0.5868 17_7_M_BIASCM_NMOS=4 17_7_W_BIASCM_NMOS=5.467 21_2_L_LOAD2_NMOS=0.8522 21_2_M_LOAD2_NMOS=2 21_2_W_LOAD2_NMOS=2.396 23_1_L_gm3_NMOS=0.8516 23_1_M_gm3_NMOS=9 23_1_W_gm3_NMOS=7.674 8_2_L_gm1_PMOS=0.4513 8_2_M_gm1_PMOS=37 8_2_W_gm1_PMOS=0.7328`

A design note: c4: c2 + output stage ~50x Ib (gmf2/gm2 size ratio) for gmL/CL >> GBW; NMC caps Cm1=4(gm1/gmL)CL, Cm2=2(gm2/gmL)CL

### Leung_NMCNR (100 pF)

| Limit | A search (line 12) | A exact re-solve (line 13) | B search (call 44) | B exact re-solve |
|---|---|---|---|---|
| PM>=45 | met (80.04) | met (80.04) | met (87.72) | met (87.72) |
| PM<=90 | met (80.04) | met (80.04) | met (87.72) | met (87.72) |
| Gain>100dB | met (134.2) | met (134.2) | met (116.4) | met (116.4) |
| Ts<1us | met (0.6137) | met (0.6137) | met (0.6318) | met (0.6318) |
| PSRR+<-60dB | met (-85.73) | met (-85.73) | met (-73.43) | met (-73.43) |
| PSRR-<-60dB | met (-87.92) | met (-87.92) | met (-91.96) | met (-91.96) |
| CMRR<-60dB | met (-98.9) | met (-98.9) | met (-74.46) | met (-74.46) |
| vn<1mVrms | met (0.05326) | met (0.05326) | met (0.1873) | met (0.1873) |
| |vos|<0.5mV | met (0.09458) | met (0.09458) | met (0.2317) | met (0.2317) |
| TC<100ppm/C | met (0.577) | met (0.5857) | met (1.873) | met (1.872) |
| Area<500 | met (346.1) | met (346.1) | met (202.6) | met (202.6) |

Other metrics: A search (line 12): gain_dB 134.2, pm_deg 80.04, gbw_Hz 1.47e+06, ts_rise_us 0.5812, ts_fall_us 0.6137, ts_us 0.6137, sr_V_per_us 0.3393, psrr_pos_dB -85.73, psrr_neg_dB -87.92, cmrr_dB -98.9, vn_mVrms 0.05326, vos_mV -0.09458, tc_ppm 0.577, area 346.1, power_mW 1.487; A exact re-solve (line 13): gain_dB 134.2, pm_deg 80.04, gbw_Hz 1.47e+06, ts_rise_us 0.5812, ts_fall_us 0.6137, ts_us 0.6137, sr_V_per_us 0.3393, psrr_pos_dB -85.73, psrr_neg_dB -87.92, cmrr_dB -98.9, vn_mVrms 0.05326, vos_mV -0.09458, tc_ppm 0.5857, area 346.1, power_mW 1.487; B search (call 44): gain_dB 116.4, pm_deg 87.72, gbw_Hz 1.35e+06, ts_rise_us 0.6318, ts_fall_us 0.5754, ts_us 0.6318, sr_V_per_us 0.4519, psrr_pos_dB -73.43, psrr_neg_dB -91.96, cmrr_dB -74.46, vn_mVrms 0.1873, vos_mV 0.2317, tc_ppm 1.873, area 202.6, power_mW 0.5863; B exact re-solve: gain_dB 116.4, pm_deg 87.72, gbw_Hz 1.35e+06, ts_rise_us 0.6318, ts_fall_us 0.5754, ts_us 0.6318, sr_V_per_us 0.4519, psrr_pos_dB -73.43, psrr_neg_dB -91.96, cmrr_dB -74.46, vn_mVrms 0.1873, vos_mV 0.2317, tc_ppm 1.872, area 202.6, power_mW 0.5863

2 ns-step transient (same bench, circuit, load and stimulus): A rise 0.559 us, fall 0.586 us, end-window ptp 2e-06 mV; B rise 0.571 us, fall 0.658 us, end-window ptp 2e-06 mV.

A sizing (line 12): `C0=90p C1=20p Ib=40u 0_8_L_BIASCM_PMOS=1 0_8_M_BIASCM_PMOS=4 0_8_W_BIASCM_PMOS=10 10_1_L_gm2_PMOS=1 10_1_M_gm2_PMOS=4 10_1_W_gm2_PMOS=10 17_7_L_BIASCM_NMOS=1 17_7_M_BIASCM_NMOS=4 17_7_W_BIASCM_NMOS=10 21_2_L_LOAD2_NMOS=1 21_2_M_LOAD2_NMOS=4 21_2_W_LOAD2_NMOS=1 23_1_L_gm3_NMOS=0.5 23_1_M_gm3_NMOS=40 23_1_W_gm3_NMOS=10 8_2_L_gm1_PMOS=0.5 8_2_M_gm1_PMOS=20 8_2_W_gm1_PMOS=10 R0=0.3k`

B sizing: `C0=35.86p C1=1.793p Ib=15.79u 0_8_L_BIASCM_PMOS=0.8402 0_8_M_BIASCM_PMOS=2 0_8_W_BIASCM_PMOS=8.08 10_1_L_gm2_PMOS=0.5553 10_1_M_gm2_PMOS=12 10_1_W_gm2_PMOS=9.943 17_7_L_BIASCM_NMOS=0.4319 17_7_M_BIASCM_NMOS=3 17_7_W_BIASCM_NMOS=1.196 21_2_L_LOAD2_NMOS=0.1998 21_2_M_LOAD2_NMOS=29 21_2_W_LOAD2_NMOS=0.4942 23_1_L_gm3_NMOS=0.2804 23_1_M_gm3_NMOS=89 23_1_W_gm3_NMOS=2.684 8_2_L_gm1_PMOS=0.6498 8_2_M_gm1_PMOS=14 8_2_W_gm1_PMOS=3.426 R0=0.1534k`

A design note: n11: R0 300

### Leung_DFCFC1 (100 pF)

| Limit | A search (line 2) | A exact re-solve (line 9) | B search (call 141) | B exact re-solve |
|---|---|---|---|---|
| PM>=45 | met (68.95) | met (68.95) | met (81.65) | met (81.65) |
| PM<=90 | met (68.95) | met (68.95) | met (81.65) | met (81.65) |
| Gain>100dB | met (119.7) | met (119.7) | met (102.2) | met (102.2) |
| Ts<1us | met (0.3003) | met (0.3003) | met (0.5074) | met (0.5074) |
| PSRR+<-60dB | met (-75.21) | met (-75.21) | met (-74.81) | met (-74.81) |
| PSRR-<-60dB | met (-77.26) | met (-77.26) | met (-74.29) | met (-74.29) |
| CMRR<-60dB | met (-88.99) | met (-88.99) | met (-94.41) | met (-94.41) |
| vn<1mVrms | met (0.218) | met (0.218) | met (0.1617) | met (0.1617) |
| |vos|<0.5mV | met (0.4982) | met (0.4982) | met (0.1081) | met (0.1081) |
| TC<100ppm/C | met (5.29) | met (5.286) | met (5.554) | met (5.553) |
| Area<500 | met (145.2) | met (145.2) | met (118.1) | met (118.1) |

Other metrics: A search (line 2): gain_dB 119.7, pm_deg 68.95, gbw_Hz 4.22e+06, ts_rise_us 0.2647, ts_fall_us 0.3003, ts_us 0.3003, sr_V_per_us 1.784, psrr_pos_dB -75.21, psrr_neg_dB -77.26, cmrr_dB -88.99, vn_mVrms 0.218, vos_mV -0.4982, tc_ppm 5.29, area 145.2, power_mW 1.648; A exact re-solve (line 9): gain_dB 119.7, pm_deg 68.95, gbw_Hz 4.22e+06, ts_rise_us 0.2647, ts_fall_us 0.3003, ts_us 0.3003, sr_V_per_us 1.784, psrr_pos_dB -75.21, psrr_neg_dB -77.26, cmrr_dB -88.99, vn_mVrms 0.218, vos_mV -0.4982, tc_ppm 5.286, area 145.2, power_mW 1.648; B search (call 141): gain_dB 102.2, pm_deg 81.65, gbw_Hz 1.68e+06, ts_rise_us 0.5074, ts_fall_us 0.488, ts_us 0.5074, sr_V_per_us 0.6836, psrr_pos_dB -74.81, psrr_neg_dB -74.29, cmrr_dB -94.41, vn_mVrms 0.1617, vos_mV -0.1081, tc_ppm 5.554, area 118.1, power_mW 1.793; B exact re-solve: gain_dB 102.2, pm_deg 81.65, gbw_Hz 1.68e+06, ts_rise_us 0.5074, ts_fall_us 0.488, ts_us 0.5074, sr_V_per_us 0.6836, psrr_pos_dB -74.81, psrr_neg_dB -74.29, cmrr_dB -94.41, vn_mVrms 0.1617, vos_mV -0.1081, tc_ppm 5.553, area 118.1, power_mW 1.793

2 ns-step transient (same bench, circuit, load and stimulus): A rise 0.227 us, fall 0.23 us, end-window ptp 1e-06 mV; B rise 0.369 us, fall 0.391 us, end-window ptp 2e-06 mV.

A sizing (line 2): `C0=15p C1=4p Ib=20u 0_8_L_BIASCM_PMOS=1 0_8_M_BIASCM_PMOS=4 0_8_W_BIASCM_PMOS=10 11_1_L_gm2_PMOS=1 11_1_M_gm2_PMOS=4 11_1_W_gm2_PMOS=1 12_1_L_gmf2_PMOS=1 12_1_M_gmf2_PMOS=20 12_1_W_gmf2_PMOS=10 17_7_L_BIASCM_NMOS=1 17_7_M_BIASCM_NMOS=4 17_7_W_BIASCM_NMOS=10 18_7_L_BIASCM_NMOS=1 18_7_M_BIASCM_NMOS=4 18_7_W_BIASCM_NMOS=1 22_2_L_LOAD2_NMOS=1 22_2_M_LOAD2_NMOS=4 22_2_W_LOAD2_NMOS=1 24_1_L_gm4_NMOS=1 24_1_M_gm4_NMOS=1 24_1_W_gm4_NMOS=2 25_1_L_gm3_NMOS=0.5 25_1_M_gm3_NMOS=20 25_1_W_gm3_NMOS=10 9_2_L_gm1_PMOS=0.5 9_2_M_gm1_PMOS=20 9_2_W_gm1_PMOS=10`

B sizing: `C0=11.06p C1=1.049p Ib=8.435u 0_8_L_BIASCM_PMOS=0.62 0_8_M_BIASCM_PMOS=90 0_8_W_BIASCM_PMOS=9.593 11_1_L_gm2_PMOS=0.2865 11_1_M_gm2_PMOS=20 11_1_W_gm2_PMOS=0.8294 12_1_L_gmf2_PMOS=0.1825 12_1_M_gmf2_PMOS=68 12_1_W_gmf2_PMOS=8.109 17_7_L_BIASCM_NMOS=0.385 17_7_M_BIASCM_NMOS=34 17_7_W_BIASCM_NMOS=4.475 18_7_L_BIASCM_NMOS=0.3461 18_7_M_BIASCM_NMOS=5 18_7_W_BIASCM_NMOS=5.264 22_2_L_LOAD2_NMOS=0.7737 22_2_M_LOAD2_NMOS=3 22_2_W_LOAD2_NMOS=0.6203 24_1_L_gm4_NMOS=0.1987 24_1_M_gm4_NMOS=35 24_1_W_gm4_NMOS=1.052 25_1_L_gm3_NMOS=0.729 25_1_M_gm3_NMOS=56 25_1_W_gm3_NMOS=3.197 9_2_L_gm1_PMOS=0.3835 9_2_M_gm1_PMOS=45 9_2_W_gm1_PMOS=0.4343`

A design note: d4: d1 with outer cap 15p (half the tail current of NMCF, so gm1 is lower)

### Leung_DFCFC2 (100 pF)

| Limit | A search (line 13) | A exact re-solve (line 15) | B search (call 548) | B exact re-solve |
|---|---|---|---|---|
| PM>=45 | met (84.45) | met (84.45) | met (87.32) | met (87.32) |
| PM<=90 | met (84.45) | met (84.45) | met (87.32) | met (87.32) |
| Gain>100dB | met (106.5) | met (106.5) | met (103.5) | met (103.5) |
| Ts<1us | met (0.8474) | met (0.8474) | met (0.4992) | met (0.4992) |
| PSRR+<-60dB | met (-70.16) | met (-70.16) | met (-104.2) | met (-104.2) |
| PSRR-<-60dB | met (-80.41) | met (-80.41) | met (-78.95) | met (-78.95) |
| CMRR<-60dB | met (-67.73) | met (-67.73) | met (-78.01) | met (-78.01) |
| vn<1mVrms | met (0.4201) | met (0.4201) | met (0.6892) | met (0.6892) |
| |vos|<0.5mV | met (0.0354) | met (0.0354) | met (0.2277) | met (0.2277) |
| TC<100ppm/C | met (0.3915) | met (0.3916) | met (1.071) | met (1.07) |
| Area<500 | met (192.5) | met (192.5) | met (103.8) | met (103.8) |

Other metrics: A search (line 13): gain_dB 106.5, pm_deg 84.45, gbw_Hz 1.76e+06, ts_rise_us 0.8474, ts_fall_us 0.4, ts_us 0.8474, sr_V_per_us 0.6388, psrr_pos_dB -70.16, psrr_neg_dB -80.41, cmrr_dB -67.73, vn_mVrms 0.4201, vos_mV 0.0354, tc_ppm 0.3915, area 192.5, power_mW 0.5233; A exact re-solve (line 15): gain_dB 106.5, pm_deg 84.45, gbw_Hz 1.76e+06, ts_rise_us 0.8474, ts_fall_us 0.4, ts_us 0.8474, sr_V_per_us 0.6388, psrr_pos_dB -70.16, psrr_neg_dB -80.41, cmrr_dB -67.73, vn_mVrms 0.4201, vos_mV 0.0354, tc_ppm 0.3916, area 192.5, power_mW 0.5233; B search (call 548): gain_dB 103.5, pm_deg 87.32, gbw_Hz 1.56e+06, ts_rise_us 0.4992, ts_fall_us 0.4906, ts_us 0.4992, sr_V_per_us 0.6665, psrr_pos_dB -104.2, psrr_neg_dB -78.95, cmrr_dB -78.01, vn_mVrms 0.6892, vos_mV 0.2277, tc_ppm 1.071, area 103.8, power_mW 0.8517; B exact re-solve: gain_dB 103.5, pm_deg 87.32, gbw_Hz 1.56e+06, ts_rise_us 0.4992, ts_fall_us 0.4906, ts_us 0.4992, sr_V_per_us 0.6665, psrr_pos_dB -104.2, psrr_neg_dB -78.95, cmrr_dB -78.01, vn_mVrms 0.6892, vos_mV 0.2277, tc_ppm 1.07, area 103.8, power_mW 0.8517

2 ns-step transient (same bench, circuit, load and stimulus): A rise 0.738 us, fall 0.367 us, end-window ptp 1e-06 mV; B rise 0.407 us, fall 0.465 us, end-window ptp 2e-06 mV.

A sizing (line 13): `C0=17p C1=17p Ib=20u 0_8_L_BIASCM_PMOS=1 0_8_M_BIASCM_PMOS=4 0_8_W_BIASCM_PMOS=1 10_1_L_gm4_PMOS=1 10_1_M_gm4_PMOS=4 10_1_W_gm4_PMOS=1 11_1_L_gm2_PMOS=1 11_1_M_gm2_PMOS=4 11_1_W_gm2_PMOS=1 12_1_L_gmf2_PMOS=1 12_1_M_gmf2_PMOS=4 12_1_W_gmf2_PMOS=5 18_7_L_BIASCM_NMOS=1 18_7_M_BIASCM_NMOS=4 18_7_W_BIASCM_NMOS=1 23_2_L_LOAD2_NMOS=1 23_2_M_LOAD2_NMOS=4 23_2_W_LOAD2_NMOS=1 25_1_L_gm3_NMOS=1 25_1_M_gm3_NMOS=4 25_1_W_gm3_NMOS=2.5 8_2_L_gm1_PMOS=1 8_2_M_gm1_PMOS=100 8_2_W_gm1_PMOS=1`

B sizing: `C0=4.877p C1=4.996p Ib=4.636u 0_8_L_BIASCM_PMOS=0.6117 0_8_M_BIASCM_PMOS=2 0_8_W_BIASCM_PMOS=0.8522 10_1_L_gm4_PMOS=0.3902 10_1_M_gm4_PMOS=5 10_1_W_gm4_PMOS=2.303 11_1_L_gm2_PMOS=0.8369 11_1_M_gm2_PMOS=2 11_1_W_gm2_PMOS=2.316 12_1_L_gmf2_PMOS=0.2688 12_1_M_gmf2_PMOS=14 12_1_W_gmf2_PMOS=4.27 18_7_L_BIASCM_NMOS=0.3485 18_7_M_BIASCM_NMOS=5 18_7_W_BIASCM_NMOS=7.185 23_2_L_LOAD2_NMOS=0.8916 23_2_M_LOAD2_NMOS=2 23_2_W_LOAD2_NMOS=2.893 25_1_L_gm3_NMOS=0.4352 25_1_M_gm3_NMOS=10 25_1_W_gm3_NMOS=3.91 8_2_L_gm1_PMOS=0.3148 8_2_M_gm1_PMOS=17 8_2_W_gm1_PMOS=0.8811`

A design note: e10: output stage 5x (~100uA, 1 V/us), gm3 W2.5

### Alfio_RAFFC (500 pF)

| Limit | A search (line 5) | A exact re-solve (line 9) | B search (call 1347) | B exact re-solve |
|---|---|---|---|---|
| PM>=45 | met (55.51) | met (55.51) | met (89.1) | met (89.1) |
| PM<=90 | met (55.51) | met (55.51) | met (89.1) | met (89.1) |
| Gain>100dB | met (116.7) | met (116.7) | met (110) | met (110) |
| Ts<1us | met (0.736) | met (0.736) | met (0.6946) | met (0.6946) |
| PSRR+<-60dB | met (-67.24) | met (-67.24) | met (-95.96) | met (-95.96) |
| PSRR-<-60dB | met (-89.34) | met (-89.34) | met (-106.6) | met (-106.6) |
| CMRR<-60dB | met (-67.91) | met (-67.91) | met (-101.9) | met (-101.9) |
| vn<1mVrms | met (0.1394) | met (0.1394) | met (0.1249) | met (0.1249) |
| |vos|<0.5mV | met (0.00978) | met (0.00978) | met (0.2088) | met (0.2088) |
| TC<100ppm/C | met (0.9045) | met (0.9044) | met (1.367) | met (1.394) |
| Area<500 | met (152.4) | met (152.4) | met (187.7) | met (187.7) |

Other metrics: A search (line 5): gain_dB 116.7, pm_deg 55.51, gbw_Hz 2.03e+06, ts_rise_us 0.736, ts_fall_us 0.3849, ts_us 0.736, sr_V_per_us 0.6911, psrr_pos_dB -67.24, psrr_neg_dB -89.34, cmrr_dB -67.91, vn_mVrms 0.1394, vos_mV -0.00978, tc_ppm 0.9045, area 152.4, power_mW 1.608; A exact re-solve (line 9): gain_dB 116.7, pm_deg 55.51, gbw_Hz 2.03e+06, ts_rise_us 0.736, ts_fall_us 0.3849, ts_us 0.736, sr_V_per_us 0.6911, psrr_pos_dB -67.24, psrr_neg_dB -89.34, cmrr_dB -67.91, vn_mVrms 0.1394, vos_mV -0.00978, tc_ppm 0.9044, area 152.4, power_mW 1.608; B search (call 1347): gain_dB 110, pm_deg 89.1, gbw_Hz 1.08e+06, ts_rise_us 0.5911, ts_fall_us 0.6946, ts_us 0.6946, sr_V_per_us 0.2754, psrr_pos_dB -95.96, psrr_neg_dB -106.6, cmrr_dB -101.9, vn_mVrms 0.1249, vos_mV -0.2088, tc_ppm 1.367, area 187.7, power_mW 0.4839; B exact re-solve: gain_dB 110, pm_deg 89.1, gbw_Hz 1.08e+06, ts_rise_us 0.5911, ts_fall_us 0.6946, ts_us 0.6946, sr_V_per_us 0.2754, psrr_pos_dB -95.96, psrr_neg_dB -106.6, cmrr_dB -101.9, vn_mVrms 0.1249, vos_mV -0.2088, tc_ppm 1.394, area 187.7, power_mW 0.4839

2 ns-step transient (same bench, circuit, load and stimulus): A rise 0.581 us, fall 0.301 us, end-window ptp 0 mV; B rise 0.843 us, fall 0.765 us, end-window ptp 3e-06 mV.

A sizing (line 5): `C0=15p C1=5p Ib=20u 0_8_L_BIASCM_PMOS=1 0_8_M_BIASCM_PMOS=1 0_8_W_BIASCM_PMOS=10 10_1_L_gm2_PMOS=1 10_1_M_gm2_PMOS=16 10_1_W_gm2_PMOS=10 11_1_L_gmf_PMOS=1 11_1_M_gmf_PMOS=100 11_1_W_gmf_PMOS=10 15_2_L_gmb_NMOS=1 15_2_M_gmb_NMOS=8 15_2_W_gmb_NMOS=10 17_7_L_BIASCM_NMOS=1 17_7_M_BIASCM_NMOS=1 17_7_W_BIASCM_NMOS=10 21_2_L_LOAD2_NMOS=0.5 21_2_M_LOAD2_NMOS=25 21_2_W_LOAD2_NMOS=10 7_1_L_gm3_PMOS=0.5 7_1_M_gm3_PMOS=25 7_1_W_gm3_PMOS=10 8_2_L_gm1_PMOS=1 8_2_M_gm1_PMOS=2 8_2_W_gm1_PMOS=10`

B sizing: `C0=31.1p C1=1.226p Ib=12.34u 0_8_L_BIASCM_PMOS=0.6519 0_8_M_BIASCM_PMOS=8 0_8_W_BIASCM_PMOS=1.122 10_1_L_gm2_PMOS=0.4212 10_1_M_gm2_PMOS=36 10_1_W_gm2_PMOS=1.87 11_1_L_gmf_PMOS=0.2975 11_1_M_gmf_PMOS=33 11_1_W_gmf_PMOS=0.9665 15_2_L_gmb_NMOS=0.5068 15_2_M_gmb_NMOS=32 15_2_W_gmb_NMOS=2.054 17_7_L_BIASCM_NMOS=0.5852 17_7_M_BIASCM_NMOS=7 17_7_W_BIASCM_NMOS=1.495 21_2_L_LOAD2_NMOS=0.4367 21_2_M_LOAD2_NMOS=10 21_2_W_LOAD2_NMOS=4.058 7_1_L_gm3_PMOS=0.3418 7_1_M_gm3_PMOS=31 7_1_W_gm3_PMOS=2.441 8_2_L_gm1_PMOS=0.2591 8_2_M_gm1_PMOS=57 8_2_W_gm1_PMOS=2.797`

A design note: g7: g5 with C0 15p, C1 5p

### Fan_SMC (120 pF)

| Limit | A search (line 12) | A exact re-solve (line 13) | B search (call 197) | B exact re-solve |
|---|---|---|---|---|
| PM>=45 | met (83.3) | met (83.3) | met (80.32) | met (80.32) |
| PM<=90 | met (83.3) | met (83.3) | met (80.32) | met (80.32) |
| Gain>100dB | met (123.8) | met (123.8) | met (100.8) | met (100.8) |
| Ts<1us | met (0.3909) | met (0.3909) | met (0.2381) | met (0.2381) |
| PSRR+<-60dB | met (-73.56) | met (-73.56) | met (-90.94) | met (-90.94) |
| PSRR-<-60dB | met (-77.9) | met (-77.9) | met (-76.83) | met (-76.83) |
| CMRR<-60dB | met (-81.73) | met (-81.73) | met (-78.08) | met (-78.08) |
| vn<1mVrms | met (0.4338) | met (0.4338) | met (0.4465) | met (0.4465) |
| |vos|<0.5mV | met (0.2674) | met (0.2674) | met (0.03797) | met (0.03797) |
| TC<100ppm/C | met (1.371) | met (1.37) | met (0.1151) | met (0.1151) |
| Area<500 | met (233.4) | met (233.4) | met (84.23) | met (84.23) |

Other metrics: A search (line 12): gain_dB 123.8, pm_deg 83.3, gbw_Hz 2.86e+06, ts_rise_us 0.3181, ts_fall_us 0.3909, ts_us 0.3909, sr_V_per_us 0.6842, psrr_pos_dB -73.56, psrr_neg_dB -77.9, cmrr_dB -81.73, vn_mVrms 0.4338, vos_mV -0.2674, tc_ppm 1.371, area 233.4, power_mW 1.051; A exact re-solve (line 13): gain_dB 123.8, pm_deg 83.3, gbw_Hz 2.86e+06, ts_rise_us 0.3181, ts_fall_us 0.3909, ts_us 0.3909, sr_V_per_us 0.6842, psrr_pos_dB -73.56, psrr_neg_dB -77.9, cmrr_dB -81.73, vn_mVrms 0.4338, vos_mV -0.2674, tc_ppm 1.37, area 233.4, power_mW 1.051; B search (call 197): gain_dB 100.8, pm_deg 80.32, gbw_Hz 3.27e+06, ts_rise_us 0.2381, ts_fall_us 0.2294, ts_us 0.2381, sr_V_per_us 1.393, psrr_pos_dB -90.94, psrr_neg_dB -76.83, cmrr_dB -78.08, vn_mVrms 0.4465, vos_mV 0.03797, tc_ppm 0.1151, area 84.23, power_mW 0.4264; B exact re-solve: gain_dB 100.8, pm_deg 80.32, gbw_Hz 3.27e+06, ts_rise_us 0.2381, ts_fall_us 0.2294, ts_us 0.2381, sr_V_per_us 1.393, psrr_pos_dB -90.94, psrr_neg_dB -76.83, cmrr_dB -78.08, vn_mVrms 0.4465, vos_mV 0.03797, tc_ppm 0.1151, area 84.23, power_mW 0.4264

2 ns-step transient (same bench, circuit, load and stimulus): A rise 0.311 us, fall 0.336 us, end-window ptp 2e-06 mV; B rise 0.201 us, fall 0.243 us, end-window ptp 3e-06 mV.

A sizing (line 12): `C0=50p Ib=40u 0_8_L_BIASCM_PMOS=1 0_8_M_BIASCM_PMOS=4 0_8_W_BIASCM_PMOS=10 10_1_L_gm2_PMOS=1 10_1_M_gm2_PMOS=8 10_1_W_gm2_PMOS=1 11_1_L_gmf2_PMOS=1 11_1_M_gmf2_PMOS=32 11_1_W_gmf2_PMOS=1 17_7_L_BIASCM_NMOS=1 17_7_M_BIASCM_NMOS=4 17_7_W_BIASCM_NMOS=10 21_2_L_LOAD2_NMOS=1 21_2_M_LOAD2_NMOS=4 21_2_W_LOAD2_NMOS=1 23_1_L_gm3_NMOS=0.5 23_1_M_gm3_NMOS=16 23_1_W_gm3_NMOS=1 8_2_L_gm1_PMOS=0.5 8_2_M_gm1_PMOS=20 8_2_W_gm1_PMOS=10`

B sizing: `C0=6.44p Ib=6.017u 0_8_L_BIASCM_PMOS=0.4928 0_8_M_BIASCM_PMOS=3 0_8_W_BIASCM_PMOS=1.322 10_1_L_gm2_PMOS=0.3553 10_1_M_gm2_PMOS=3 10_1_W_gm2_PMOS=2.172 11_1_L_gmf2_PMOS=0.2138 11_1_M_gmf2_PMOS=8 11_1_W_gmf2_PMOS=6.372 17_7_L_BIASCM_NMOS=0.2523 17_7_M_BIASCM_NMOS=11 17_7_W_BIASCM_NMOS=4.012 21_2_L_LOAD2_NMOS=0.595 21_2_M_LOAD2_NMOS=8 21_2_W_LOAD2_NMOS=0.6172 23_1_L_gm3_NMOS=0.6068 23_1_M_gm3_NMOS=2 23_1_W_gm3_NMOS=2.333 8_2_L_gm1_PMOS=0.3199 8_2_M_gm1_PMOS=38 8_2_W_gm1_PMOS=6.187`

A design note: s10: s5 with gm3 L 0.5 (higher output-stage gm, lower gate cap at net049)

### HoiLee_AFFC (120 pF)

| Limit | A search (line 26) | A exact re-solve (line 30) | B search (call 5657) | B exact re-solve |
|---|---|---|---|---|
| PM>=45 | met (54.06) | met (54.06) | met (63.51) | met (63.51) |
| PM<=90 | met (54.06) | met (54.06) | met (63.51) | met (63.51) |
| Gain>100dB | met (121.3) | met (121.3) | met (102.4) | met (102.4) |
| Ts<1us | met (0.6312) | met (0.6312) | met (0.4472) | met (0.4472) |
| PSRR+<-60dB | met (-98.63) | met (-98.63) | met (-68.23) | met (-68.23) |
| PSRR-<-60dB | met (-102.8) | met (-102.8) | met (-65.83) | met (-65.83) |
| CMRR<-60dB | met (-94.04) | met (-94.04) | met (-77.66) | met (-77.66) |
| vn<1mVrms | met (0.1305) | met (0.1305) | met (0.2187) | met (0.2187) |
| |vos|<0.5mV | met (0.09549) | met (0.09549) | met (0.07791) | met (0.07791) |
| TC<100ppm/C | met (0.802) | met (0.8195) | met (1.938) | met (1.936) |
| Area<500 | met (178.7) | met (178.7) | met (252.9) | met (252.9) |

Other metrics: A search (line 26): gain_dB 121.3, pm_deg 54.06, gbw_Hz 5.96e+06, ts_rise_us 0.2251, ts_fall_us 0.6312, ts_us 0.6312, sr_V_per_us 5.185, psrr_pos_dB -98.63, psrr_neg_dB -102.8, cmrr_dB -94.04, vn_mVrms 0.1305, vos_mV 0.09549, tc_ppm 0.802, area 178.7, power_mW 1.014; A exact re-solve (line 30): gain_dB 121.3, pm_deg 54.06, gbw_Hz 5.96e+06, ts_rise_us 0.2251, ts_fall_us 0.6312, ts_us 0.6312, sr_V_per_us 5.185, psrr_pos_dB -98.63, psrr_neg_dB -102.8, cmrr_dB -94.04, vn_mVrms 0.1305, vos_mV 0.09549, tc_ppm 0.8195, area 178.7, power_mW 1.014; B search (call 5657): gain_dB 102.4, pm_deg 63.51, gbw_Hz 2.21e+07, ts_rise_us 0.1748, ts_fall_us 0.4472, ts_us 0.4472, sr_V_per_us 6.47, psrr_pos_dB -68.23, psrr_neg_dB -65.83, cmrr_dB -77.66, vn_mVrms 0.2187, vos_mV -0.07791, tc_ppm 1.938, area 252.9, power_mW 0.786; B exact re-solve: gain_dB 102.4, pm_deg 63.51, gbw_Hz 2.21e+07, ts_rise_us 0.1748, ts_fall_us 0.4472, ts_us 0.4472, sr_V_per_us 6.47, psrr_pos_dB -68.23, psrr_neg_dB -65.83, cmrr_dB -77.66, vn_mVrms 0.2187, vos_mV -0.07791, tc_ppm 1.936, area 252.9, power_mW 0.786

2 ns-step transient (same bench, circuit, load and stimulus): A rise 0.169 us, fall 0.403 us, end-window ptp 1e-06 mV; B rise 0.142 us, fall 0.362 us, end-window ptp 2e-06 mV.

A sizing (line 26): `C0=22p C1=6p Ib=20u 0_8_L_BIASCM_PMOS=1 0_8_M_BIASCM_PMOS=4 0_8_W_BIASCM_PMOS=10 11_1_L_gm2_PMOS=1 11_1_M_gm2_PMOS=4 11_1_W_gm2_PMOS=10 12_1_L_gmf2_PMOS=1 12_1_M_gmf2_PMOS=60 12_1_W_gmf2_PMOS=10 17_7_L_BIASCM_NMOS=1 17_7_M_BIASCM_NMOS=16 17_7_W_BIASCM_NMOS=10 18_7_L_BIASCM_NMOS=1 18_7_M_BIASCM_NMOS=4 18_7_W_BIASCM_NMOS=10 22_2_L_LOAD2_NMOS=1 22_2_M_LOAD2_NMOS=4 22_2_W_LOAD2_NMOS=1 25_1_L_gm3_NMOS=0.5 25_1_M_gm3_NMOS=10 25_1_W_gm3_NMOS=10 59_2_L_HSBCM_PMOS=1 59_2_M_HSBCM_PMOS=4 59_2_W_HSBCM_PMOS=10 60_2_L_gma_NMOS=1 60_2_M_gma_NMOS=64 60_2_W_gma_NMOS=10 9_2_L_gm1_PMOS=0.5 9_2_M_gm1_PMOS=20 9_2_W_gm1_PMOS=10`

B sizing: `C0=43.24p C1=15.1p Ib=26.55u 0_8_L_BIASCM_PMOS=0.4437 0_8_M_BIASCM_PMOS=4 0_8_W_BIASCM_PMOS=3.328 11_1_L_gm2_PMOS=0.3681 11_1_M_gm2_PMOS=4 11_1_W_gm2_PMOS=2.93 12_1_L_gmf2_PMOS=0.2719 12_1_M_gmf2_PMOS=16 12_1_W_gmf2_PMOS=1.179 17_7_L_BIASCM_NMOS=0.7948 17_7_M_BIASCM_NMOS=30 17_7_W_BIASCM_NMOS=0.5586 18_7_L_BIASCM_NMOS=0.3543 18_7_M_BIASCM_NMOS=2 18_7_W_BIASCM_NMOS=1.497 22_2_L_LOAD2_NMOS=0.6354 22_2_M_LOAD2_NMOS=27 22_2_W_LOAD2_NMOS=5.632 25_1_L_gm3_NMOS=0.6655 25_1_M_gm3_NMOS=83 25_1_W_gm3_NMOS=9.304 59_2_L_HSBCM_PMOS=0.4683 59_2_M_HSBCM_PMOS=29 59_2_W_HSBCM_PMOS=0.6954 60_2_L_gma_NMOS=0.5476 60_2_M_gma_NMOS=1 60_2_W_gma_NMOS=3.775 9_2_L_gm1_PMOS=0.1642 9_2_M_gm1_PMOS=10 9_2_W_gm1_PMOS=5.445`

A design note: f26: C1 6p C0 22p

### Peng_ACBC (500 pF)

| Limit | A search (line 13) | A exact re-solve (line 17) | B search (call 2410) | B exact re-solve |
|---|---|---|---|---|
| PM>=45 | met (85.64) | met (85.64) | met (73.65) | met (73.65) |
| PM<=90 | met (85.64) | met (85.64) | met (73.65) | met (73.65) |
| Gain>100dB | met (127.6) | met (127.6) | met (104.7) | met (104.7) |
| Ts<1us | met (0.5527) | met (0.5527) | met (0.6879) | met (0.6879) |
| PSRR+<-60dB | met (-97.21) | met (-97.21) | met (-97.2) | met (-97.2) |
| PSRR-<-60dB | met (-107.9) | met (-107.9) | met (-98.75) | met (-98.75) |
| CMRR<-60dB | met (-94.8) | met (-94.8) | met (-90.12) | met (-90.12) |
| vn<1mVrms | met (0.1426) | met (0.1426) | met (0.2863) | met (0.2863) |
| |vos|<0.5mV | met (0.06925) | met (0.06925) | met (0.414) | met (0.414) |
| TC<100ppm/C | met (0.5595) | met (0.5926) | met (5.966) | met (5.962) |
| Area<500 | met (193.7) | met (193.7) | met (178.4) | met (178.4) |

Other metrics: A search (line 13): gain_dB 127.6, pm_deg 85.64, gbw_Hz 1.68e+06, ts_rise_us 0.5527, ts_fall_us 0.4966, ts_us 0.5527, sr_V_per_us 0.5882, psrr_pos_dB -97.21, psrr_neg_dB -107.9, cmrr_dB -94.8, vn_mVrms 0.1426, vos_mV 0.06925, tc_ppm 0.5595, area 193.7, power_mW 3.42; A exact re-solve (line 17): gain_dB 127.6, pm_deg 85.64, gbw_Hz 1.68e+06, ts_rise_us 0.5527, ts_fall_us 0.4966, ts_us 0.5527, sr_V_per_us 0.5882, psrr_pos_dB -97.21, psrr_neg_dB -107.9, cmrr_dB -94.8, vn_mVrms 0.1426, vos_mV 0.06925, tc_ppm 0.5926, area 193.7, power_mW 3.42; B search (call 2410): gain_dB 104.7, pm_deg 73.65, gbw_Hz 1.24e+06, ts_rise_us 0.6879, ts_fall_us 0.4394, ts_us 0.6879, sr_V_per_us -, psrr_pos_dB -97.2, psrr_neg_dB -98.75, cmrr_dB -90.12, vn_mVrms 0.2863, vos_mV 0.414, tc_ppm 5.966, area 178.4, power_mW 0.6961; B exact re-solve: gain_dB 104.7, pm_deg 73.65, gbw_Hz 1.24e+06, ts_rise_us 0.6879, ts_fall_us 0.4394, ts_us 0.6879, sr_V_per_us -, psrr_pos_dB -97.2, psrr_neg_dB -98.75, cmrr_dB -90.12, vn_mVrms 0.2863, vos_mV 0.414, tc_ppm 5.962, area 178.4, power_mW 0.6961

2 ns-step transient (same bench, circuit, load and stimulus): A rise 0.393 us, fall 0.441 us, end-window ptp 1e-06 mV; B rise 0.299 us, fall 0.473 us, end-window ptp 0 mV.

A sizing (line 13): `C0=30p C1=3p Ib=20u 0_8_L_BIASCM_PMOS=1 0_8_M_BIASCM_PMOS=4 0_8_W_BIASCM_PMOS=10 11_1_L_gm2_PMOS=1 11_1_M_gm2_PMOS=4 11_1_W_gm2_PMOS=10 12_1_L_gmf2_PMOS=0.5 12_1_M_gmf2_PMOS=100 12_1_W_gmf2_PMOS=10 17_7_L_BIASCM_NMOS=1 17_7_M_BIASCM_NMOS=16 17_7_W_BIASCM_NMOS=10 18_7_L_BIASCM_NMOS=1 18_7_M_BIASCM_NMOS=4 18_7_W_BIASCM_NMOS=10 22_2_L_LOAD2_NMOS=1 22_2_M_LOAD2_NMOS=4 22_2_W_LOAD2_NMOS=1 24_1_L_gm4_NMOS=1 24_1_M_gm4_NMOS=4 24_1_W_gm4_NMOS=1 25_1_L_gm3_NMOS=1 25_1_M_gm3_NMOS=100 25_1_W_gm3_NMOS=10 59_1_L_ma1_PMOS=1 59_1_M_ma1_PMOS=4 59_1_W_ma1_PMOS=1 9_2_L_gm1_PMOS=0.5 9_2_M_gm1_PMOS=20 9_2_W_gm1_PMOS=10`

B sizing: `C0=3.336p C1=25.89p Ib=2.405u 0_8_L_BIASCM_PMOS=0.9029 0_8_M_BIASCM_PMOS=6 0_8_W_BIASCM_PMOS=2.838 11_1_L_gm2_PMOS=0.4716 11_1_M_gm2_PMOS=2 11_1_W_gm2_PMOS=5.062 12_1_L_gmf2_PMOS=0.2428 12_1_M_gmf2_PMOS=60 12_1_W_gmf2_PMOS=3.11 17_7_L_BIASCM_NMOS=0.5801 17_7_M_BIASCM_NMOS=21 17_7_W_BIASCM_NMOS=7.022 18_7_L_BIASCM_NMOS=0.31 18_7_M_BIASCM_NMOS=3 18_7_W_BIASCM_NMOS=3.727 22_2_L_LOAD2_NMOS=0.2763 22_2_M_LOAD2_NMOS=8 22_2_W_LOAD2_NMOS=4.233 24_1_L_gm4_NMOS=0.4302 24_1_M_gm4_NMOS=36 24_1_W_gm4_NMOS=1.19 25_1_L_gm3_NMOS=0.2536 25_1_M_gm3_NMOS=50 25_1_W_gm3_NMOS=1.499 59_1_L_ma1_PMOS=0.1633 59_1_M_ma1_PMOS=3 59_1_W_ma1_PMOS=1.432 9_2_L_gm1_PMOS=0.1653 9_2_M_gm1_PMOS=1 9_2_W_gm1_PMOS=1.001`

A design note: a15: a13 with C0 30p

### Peng_IAC (150 pF)

| Limit | A search (line 3) | A exact re-solve (line 5) | B search (call 198) | B exact re-solve |
|---|---|---|---|---|
| PM>=45 | met (87.06) | met (87.06) | met (84.72) | met (84.72) |
| PM<=90 | met (87.06) | met (87.06) | met (84.72) | met (84.72) |
| Gain>100dB | met (131.5) | met (131.5) | met (106.8) | met (106.8) |
| Ts<1us | met (0.648) | met (0.648) | met (0.2554) | met (0.2554) |
| PSRR+<-60dB | met (-99.56) | met (-99.56) | met (-72.16) | met (-72.16) |
| PSRR-<-60dB | met (-92.74) | met (-92.74) | met (-72.77) | met (-72.77) |
| CMRR<-60dB | met (-97.85) | met (-97.85) | met (-98.46) | met (-98.46) |
| vn<1mVrms | met (0.1759) | met (0.1759) | met (0.2505) | met (0.2505) |
| |vos|<0.5mV | met (0.01011) | met (0.01011) | met (0.2349) | met (0.2349) |
| TC<100ppm/C | met (0.7054) | met (0.7049) | met (3.38) | met (3.378) |
| Area<500 | met (195) | met (195) | met (125.7) | met (125.7) |

Other metrics: A search (line 3): gain_dB 131.5, pm_deg 87.06, gbw_Hz 1.76e+06, ts_rise_us 0.3086, ts_fall_us 0.648, ts_us 0.648, sr_V_per_us 0.9338, psrr_pos_dB -99.56, psrr_neg_dB -92.74, cmrr_dB -97.85, vn_mVrms 0.1759, vos_mV 0.01011, tc_ppm 0.7054, area 195, power_mW 0.6909; A exact re-solve (line 5): gain_dB 131.5, pm_deg 87.06, gbw_Hz 1.76e+06, ts_rise_us 0.3086, ts_fall_us 0.648, ts_us 0.648, sr_V_per_us 0.9338, psrr_pos_dB -99.56, psrr_neg_dB -92.74, cmrr_dB -97.85, vn_mVrms 0.1759, vos_mV 0.01011, tc_ppm 0.7049, area 195, power_mW 0.6909; B search (call 198): gain_dB 106.8, pm_deg 84.72, gbw_Hz 3.55e+06, ts_rise_us 0.2554, ts_fall_us 0.2369, ts_us 0.2554, sr_V_per_us 1.815, psrr_pos_dB -72.16, psrr_neg_dB -72.77, cmrr_dB -98.46, vn_mVrms 0.2505, vos_mV -0.2349, tc_ppm 3.38, area 125.7, power_mW 1.177; B exact re-solve: gain_dB 106.8, pm_deg 84.72, gbw_Hz 3.55e+06, ts_rise_us 0.2554, ts_fall_us 0.2369, ts_us 0.2554, sr_V_per_us 1.815, psrr_pos_dB -72.16, psrr_neg_dB -72.77, cmrr_dB -98.46, vn_mVrms 0.2505, vos_mV -0.2349, tc_ppm 3.378, area 125.7, power_mW 1.177

2 ns-step transient (same bench, circuit, load and stimulus): A rise 0.283 us, fall 0.41 us, end-window ptp 2e-06 mV; B rise 0.196 us, fall 0.206 us, end-window ptp 2e-06 mV.

A sizing (line 3): `C0=30p C1=1.1p Ib=20u 0_8_L_BIASCM_PMOS=1 0_8_M_BIASCM_PMOS=4 0_8_W_BIASCM_PMOS=10 10_1_L_gm2_PMOS=0.5 10_1_M_gm2_PMOS=10 10_1_W_gm2_PMOS=10 11_1_L_gmf_PMOS=0.5 11_1_M_gmf_PMOS=20 11_1_W_gmf_PMOS=10 17_7_L_BIASCM_NMOS=1 17_7_M_BIASCM_NMOS=2 17_7_W_BIASCM_NMOS=10 23_1_L_gm3_NMOS=0.5 23_1_M_gm3_NMOS=10 23_1_W_gm3_NMOS=10 66_1_L_gmt_PMOS=1 66_1_M_gmt_PMOS=16 66_1_W_gmt_PMOS=10 68_1_L_BIASCM_NMOS=1 68_1_M_BIASCM_NMOS=3 68_1_W_BIASCM_NMOS=10 70_3_L_BIASCM_NMOS=1 70_3_M_BIASCM_NMOS=3 70_3_W_BIASCM_NMOS=10 8_2_L_gm1_PMOS=0.5 8_2_M_gm1_PMOS=20 8_2_W_gm1_PMOS=10 R0=750k`

B sizing: `C0=8.962p C1=5.431p Ib=13.8u 0_8_L_BIASCM_PMOS=0.8804 0_8_M_BIASCM_PMOS=3 0_8_W_BIASCM_PMOS=8.655 10_1_L_gm2_PMOS=0.216 10_1_M_gm2_PMOS=2 10_1_W_gm2_PMOS=4.122 11_1_L_gmf_PMOS=0.1749 11_1_M_gmf_PMOS=5 11_1_W_gmf_PMOS=5.261 17_7_L_BIASCM_NMOS=0.5399 17_7_M_BIASCM_NMOS=2 17_7_W_BIASCM_NMOS=1.04 23_1_L_gm3_NMOS=0.267 23_1_M_gm3_NMOS=80 23_1_W_gm3_NMOS=4.102 66_1_L_gmt_PMOS=0.396 66_1_M_gmt_PMOS=4 66_1_W_gmt_PMOS=7.261 68_1_L_BIASCM_NMOS=0.6949 68_1_M_BIASCM_NMOS=25 68_1_W_BIASCM_NMOS=0.7822 70_3_L_BIASCM_NMOS=0.2046 70_3_M_BIASCM_NMOS=1 70_3_W_BIASCM_NMOS=4.812 8_2_L_gm1_PMOS=0.932 8_2_M_gm1_PMOS=12 8_2_W_gm1_PMOS=3.328 R0=3.332k`

A design note: i2: i1 with C0 30p

### Qu2017_AZC (1.8e+04 pF)

| Limit | A search (line 55) | A exact re-solve (line 58) | B search (call 8088) | B exact re-solve |
|---|---|---|---|---|
| PM>=45 | met (61.47) | met (61.47) | met (67.15) | met (67.15) |
| PM<=90 | met (61.47) | met (61.47) | met (67.15) | met (67.15) |
| Gain>100dB | met (103.9) | met (103.9) | NOT met (88.26) | NOT met (88.26) |
| Ts<1us | met (0.7226) | met (0.7226) | met (0.7032) | met (0.7032) |
| PSRR+<-60dB | met (-68.94) | met (-68.94) | met (-63.73) | met (-63.73) |
| PSRR-<-60dB | met (-70.13) | met (-70.13) | met (-71.19) | met (-71.19) |
| CMRR<-60dB | met (-85.67) | met (-85.67) | met (-67.67) | met (-67.67) |
| vn<1mVrms | met (0.3741) | met (0.3741) | met (0.3896) | met (0.3896) |
| |vos|<0.5mV | met (0.2418) | met (0.2418) | met (0.1885) | met (0.1885) |
| TC<100ppm/C | met (28.7) | met (28.69) | met (47.23) | met (47.21) |
| Area<500 | met (143.9) | met (143.9) | met (143.4) | met (143.4) |

Other metrics: A search (line 55): gain_dB 103.9, pm_deg 61.47, gbw_Hz 9.91e+06, ts_rise_us 0.7226, ts_fall_us 0.6569, ts_us 0.7226, sr_V_per_us 0.9244, psrr_pos_dB -68.94, psrr_neg_dB -70.13, cmrr_dB -85.67, vn_mVrms 0.3741, vos_mV -0.2418, tc_ppm 28.7, area 143.9, power_mW 4.049; A exact re-solve (line 58): gain_dB 103.9, pm_deg 61.47, gbw_Hz 9.91e+06, ts_rise_us 0.7226, ts_fall_us 0.6569, ts_us 0.7226, sr_V_per_us 0.9244, psrr_pos_dB -68.94, psrr_neg_dB -70.13, cmrr_dB -85.67, vn_mVrms 0.3741, vos_mV -0.2418, tc_ppm 28.69, area 143.9, power_mW 4.049; B search (call 8088): gain_dB 88.26, pm_deg 67.15, gbw_Hz 8.54e+06, ts_rise_us 0.7032, ts_fall_us 0.4177, ts_us 0.7032, sr_V_per_us 0.8497, psrr_pos_dB -63.73, psrr_neg_dB -71.19, cmrr_dB -67.67, vn_mVrms 0.3896, vos_mV -0.1885, tc_ppm 47.23, area 143.4, power_mW 4.067; B exact re-solve: gain_dB 88.26, pm_deg 67.15, gbw_Hz 8.54e+06, ts_rise_us 0.7032, ts_fall_us 0.4177, ts_us 0.7032, sr_V_per_us 0.8497, psrr_pos_dB -63.73, psrr_neg_dB -71.19, cmrr_dB -67.67, vn_mVrms 0.3896, vos_mV -0.1885, tc_ppm 47.21, area 143.4, power_mW 4.067

2 ns-step transient (same bench, circuit, load and stimulus): A rise 0.712 us, fall 0.654 us, end-window ptp 1e-06 mV; B rise 0.629 us, fall 0.451 us, end-window ptp 0 mV.

A sizing (line 55): `C0=3.657p C1=2.405p C2=12.18p Ib=15.84u 0_14_L_BIASCM_PMOS=0.8 0_14_M_BIASCM_PMOS=5 0_14_W_BIASCM_PMOS=10 11_1_L_gm2_PMOS=0.7537 11_1_M_gm2_PMOS=21 11_1_W_gm2_PMOS=9.509 12_1_L_AZC1_NMOS=0.1819 12_1_M_AZC1_NMOS=5 12_1_W_AZC1_NMOS=4.108 13_1_L_gmf2_PMOS=0.2444 13_1_M_gmf2_PMOS=97 13_1_W_gmf2_PMOS=2.227 14_4_L_LOAD1_NMOS=0.1606 14_4_M_LOAD1_NMOS=25 14_4_W_LOAD1_NMOS=2.153 18_1_L_gm3_NMOS=0.596 18_1_M_gm3_NMOS=27 18_1_W_gm3_NMOS=5.981 19_16_L_BIASCM_NMOS=0.599 19_16_M_BIASCM_NMOS=1 19_16_W_BIASCM_NMOS=1.875 24_8_L_AZC3_NMOS=0.3926 24_8_M_AZC3_NMOS=14 24_8_W_AZC3_NMOS=1.002 6_3_L_AZC2_PMOS=0.8333 6_3_M_AZC2_PMOS=49 6_3_W_AZC2_PMOS=0.8684 9_2_L_gm1_PMOS=0.7077 9_2_M_gm1_PMOS=49 9_2_W_gm1_PMOS=1.15 R0=25k R1=40k R2=29.6k R3=0.3397k`

B sizing: `C0=3.657p C1=2.405p C2=12.18p Ib=15.84u 0_14_L_BIASCM_PMOS=0.3251 0_14_M_BIASCM_PMOS=4 0_14_W_BIASCM_PMOS=2.496 11_1_L_gm2_PMOS=0.7537 11_1_M_gm2_PMOS=21 11_1_W_gm2_PMOS=9.509 12_1_L_AZC1_NMOS=0.1819 12_1_M_AZC1_NMOS=5 12_1_W_AZC1_NMOS=4.108 13_1_L_gmf2_PMOS=0.2444 13_1_M_gmf2_PMOS=97 13_1_W_gmf2_PMOS=2.227 14_4_L_LOAD1_NMOS=0.1606 14_4_M_LOAD1_NMOS=25 14_4_W_LOAD1_NMOS=2.153 18_1_L_gm3_NMOS=0.596 18_1_M_gm3_NMOS=27 18_1_W_gm3_NMOS=5.981 19_16_L_BIASCM_NMOS=0.599 19_16_M_BIASCM_NMOS=1 19_16_W_BIASCM_NMOS=1.875 24_8_L_AZC3_NMOS=0.3926 24_8_M_AZC3_NMOS=14 24_8_W_AZC3_NMOS=1.002 6_3_L_AZC2_PMOS=0.8333 6_3_M_AZC2_PMOS=49 6_3_W_AZC2_PMOS=0.8684 9_2_L_gm1_PMOS=0.7077 9_2_M_gm1_PMOS=49 9_2_W_gm1_PMOS=1.15 R0=11.92k R1=35.01k R2=29.6k R3=0.3397k`

A design note: w5: z7 with R0 25k

### Ramos_PFC (130 pF)

| Limit | A search (line 5) | A exact re-solve (line 9) | B search (call 14) | B exact re-solve |
|---|---|---|---|---|
| PM>=45 | met (73.12) | met (73.12) | met (45.38) | met (45.38) |
| PM<=90 | met (73.12) | met (73.12) | met (45.38) | met (45.38) |
| Gain>100dB | met (128) | met (128) | met (106.5) | met (106.5) |
| Ts<1us | met (0.8248) | met (0.8248) | met (0.6317) | met (0.6317) |
| PSRR+<-60dB | met (-83.91) | met (-83.91) | met (-90.08) | met (-90.08) |
| PSRR-<-60dB | met (-85.19) | met (-85.19) | met (-85.37) | met (-85.37) |
| CMRR<-60dB | met (-101.6) | met (-101.6) | met (-91.29) | met (-91.29) |
| vn<1mVrms | met (0.06121) | met (0.06121) | met (0.1579) | met (0.1579) |
| |vos|<0.5mV | met (0.1079) | met (0.1079) | met (0.02848) | met (0.02848) |
| TC<100ppm/C | met (1.026) | met (1.025) | met (0.8266) | met (0.8265) |
| Area<500 | met (311.3) | met (311.3) | met (233.2) | met (233.2) |

Other metrics: A search (line 5): gain_dB 128, pm_deg 73.12, gbw_Hz 2.37e+06, ts_rise_us 0.6521, ts_fall_us 0.8248, ts_us 0.8248, sr_V_per_us 0.7892, psrr_pos_dB -83.91, psrr_neg_dB -85.19, cmrr_dB -101.6, vn_mVrms 0.06121, vos_mV -0.1079, tc_ppm 1.026, area 311.3, power_mW 1.111; A exact re-solve (line 9): gain_dB 128, pm_deg 73.12, gbw_Hz 2.37e+06, ts_rise_us 0.6521, ts_fall_us 0.8248, ts_us 0.8248, sr_V_per_us 0.7892, psrr_pos_dB -83.91, psrr_neg_dB -85.19, cmrr_dB -101.6, vn_mVrms 0.06121, vos_mV -0.1079, tc_ppm 1.025, area 311.3, power_mW 1.111; B search (call 14): gain_dB 106.5, pm_deg 45.38, gbw_Hz 3.14e+06, ts_rise_us 0.5082, ts_fall_us 0.6317, ts_us 0.6317, sr_V_per_us 1.32, psrr_pos_dB -90.08, psrr_neg_dB -85.37, cmrr_dB -91.29, vn_mVrms 0.1579, vos_mV -0.02848, tc_ppm 0.8266, area 233.2, power_mW 0.5158; B exact re-solve: gain_dB 106.5, pm_deg 45.38, gbw_Hz 3.14e+06, ts_rise_us 0.5082, ts_fall_us 0.6317, ts_us 0.6317, sr_V_per_us 1.32, psrr_pos_dB -90.08, psrr_neg_dB -85.37, cmrr_dB -91.29, vn_mVrms 0.1579, vos_mV -0.02848, tc_ppm 0.8265, area 233.2, power_mW 0.5158

2 ns-step transient (same bench, circuit, load and stimulus): A rise 0.543 us, fall 0.585 us, end-window ptp 6e-06 mV; B rise 0.309 us, fall 0.331 us, end-window ptp 2e-06 mV.

A sizing (line 5): `C0=63p C1=25p Ib=40u 0_8_L_BIASCM_PMOS=1 0_8_M_BIASCM_PMOS=71 0_8_W_BIASCM_PMOS=1 10_1_L_gm2_PMOS=1 10_1_M_gm2_PMOS=81 10_1_W_gm2_PMOS=1 11_1_L_gmf1_PMOS=1 11_1_M_gmf1_PMOS=100 11_1_W_gmf1_PMOS=10 17_7_L_BIASCM_NMOS=1 17_7_M_BIASCM_NMOS=20 17_7_W_BIASCM_NMOS=1 21_2_L_LOAD2_NMOS=1 21_2_M_LOAD2_NMOS=1 21_2_W_LOAD2_NMOS=1 23_1_L_gm3_NMOS=0.5 23_1_M_gm3_NMOS=30 23_1_W_gm3_NMOS=10 8_2_L_gm1_PMOS=1 8_2_M_gm1_PMOS=100 8_2_W_gm1_PMOS=1`

B sizing: `C0=6.653p C1=43.29p Ib=6.369u 0_8_L_BIASCM_PMOS=0.8271 0_8_M_BIASCM_PMOS=3 0_8_W_BIASCM_PMOS=9.171 10_1_L_gm2_PMOS=0.2967 10_1_M_gm2_PMOS=2 10_1_W_gm2_PMOS=1.258 11_1_L_gmf1_PMOS=0.2825 11_1_M_gmf1_PMOS=86 11_1_W_gmf1_PMOS=0.7116 17_7_L_BIASCM_NMOS=0.407 17_7_M_BIASCM_NMOS=3 17_7_W_BIASCM_NMOS=0.4951 21_2_L_LOAD2_NMOS=0.3218 21_2_M_LOAD2_NMOS=50 21_2_W_LOAD2_NMOS=7.862 23_1_L_gm3_NMOS=0.1741 23_1_M_gm3_NMOS=53 23_1_W_gm3_NMOS=0.4498 8_2_L_gm1_PMOS=0.33 8_2_M_gm1_PMOS=6 8_2_W_gm1_PMOS=2.718`

A design note: p8: p5 with Ib 40 uA

### Sau_CFCC (500 pF)

| Limit | A search (line 32) | A exact re-solve (line 34) | B search (call 2517) | B exact re-solve |
|---|---|---|---|---|
| PM>=45 | met (53.68) | met (53.68) | met (76.36) | met (76.36) |
| PM<=90 | met (53.68) | met (53.68) | met (76.36) | met (76.36) |
| Gain>100dB | met (112) | met (112) | met (103.9) | met (103.9) |
| Ts<1us | met (0.7628) | met (0.7628) | met (0.7693) | met (0.7693) |
| PSRR+<-60dB | met (-89.46) | met (-89.46) | met (-72.73) | met (-72.73) |
| PSRR-<-60dB | met (-95.32) | met (-95.32) | met (-75.38) | met (-75.38) |
| CMRR<-60dB | met (-94.42) | met (-94.42) | met (-83.47) | met (-83.47) |
| vn<1mVrms | met (0.1883) | met (0.1883) | met (0.3473) | met (0.3473) |
| |vos|<0.5mV | met (0.03639) | met (0.03639) | met (0.3276) | met (0.3276) |
| TC<100ppm/C | met (0.2168) | met (0.2167) | met (5.363) | met (5.359) |
| Area<500 | met (96.3) | met (96.3) | met (121.3) | met (121.3) |

Other metrics: A search (line 32): gain_dB 112, pm_deg 53.68, gbw_Hz 6.39e+06, ts_rise_us 0.7628, ts_fall_us 0.6706, ts_us 0.7628, sr_V_per_us 4.829, psrr_pos_dB -89.46, psrr_neg_dB -95.32, cmrr_dB -94.42, vn_mVrms 0.1883, vos_mV 0.03639, tc_ppm 0.2168, area 96.3, power_mW 3.01; A exact re-solve (line 34): gain_dB 112, pm_deg 53.68, gbw_Hz 6.39e+06, ts_rise_us 0.7628, ts_fall_us 0.6706, ts_us 0.7628, sr_V_per_us 4.829, psrr_pos_dB -89.46, psrr_neg_dB -95.32, cmrr_dB -94.42, vn_mVrms 0.1883, vos_mV 0.03639, tc_ppm 0.2167, area 96.3, power_mW 3.01; B search (call 2517): gain_dB 103.9, pm_deg 76.36, gbw_Hz 2.91e+06, ts_rise_us 0.7693, ts_fall_us 0.2816, ts_us 0.7693, sr_V_per_us 0.2898, psrr_pos_dB -72.73, psrr_neg_dB -75.38, cmrr_dB -83.47, vn_mVrms 0.3473, vos_mV 0.3276, tc_ppm 5.363, area 121.3, power_mW 0.36; B exact re-solve: gain_dB 103.9, pm_deg 76.36, gbw_Hz 2.91e+06, ts_rise_us 0.7693, ts_fall_us 0.2816, ts_us 0.7693, sr_V_per_us 0.2898, psrr_pos_dB -72.73, psrr_neg_dB -75.38, cmrr_dB -83.47, vn_mVrms 0.3473, vos_mV 0.3276, tc_ppm 5.359, area 121.3, power_mW 0.36

2 ns-step transient (same bench, circuit, load and stimulus): A rise 0.187 us, fall 0.241 us, end-window ptp 0 mV; B rise 0.649 us, fall 0.254 us, end-window ptp 0 mV.

A sizing (line 32): `C0=6.5p Ib=20u 0_8_L_BIASCM_PMOS=1 0_8_M_BIASCM_PMOS=4 0_8_W_BIASCM_PMOS=10 10_1_L_gm2_PMOS=0.5 10_1_M_gm2_PMOS=1 10_1_W_gm2_PMOS=0.42 11_1_L_gmf2_PMOS=0.5 11_1_M_gmf2_PMOS=80 11_1_W_gmf2_PMOS=10 15_2_L_gmc_NMOS=1 15_2_M_gmc_NMOS=64 15_2_W_gmc_NMOS=10 17_7_L_BIASCM_NMOS=1 17_7_M_BIASCM_NMOS=8 17_7_W_BIASCM_NMOS=10 21_2_L_LOAD2_NMOS=1 21_2_M_LOAD2_NMOS=4 21_2_W_LOAD2_NMOS=10 23_1_L_gm3_NMOS=1 23_1_M_gm3_NMOS=100 23_1_W_gm3_NMOS=10 7_1_L_gmf1_PMOS=0.5 7_1_M_gmf1_PMOS=3 7_1_W_gmf1_PMOS=0.42 8_2_L_gm1_PMOS=1 8_2_M_gm1_PMOS=2 8_2_W_gm1_PMOS=10`

B sizing: `C0=13.47p Ib=21.76u 0_8_L_BIASCM_PMOS=0.7731 0_8_M_BIASCM_PMOS=5 0_8_W_BIASCM_PMOS=9.881 10_1_L_gm2_PMOS=0.5143 10_1_M_gm2_PMOS=17 10_1_W_gm2_PMOS=1.468 11_1_L_gmf2_PMOS=0.997 11_1_M_gmf2_PMOS=6 11_1_W_gmf2_PMOS=1.591 15_2_L_gmc_NMOS=0.4209 15_2_M_gmc_NMOS=1 15_2_W_gmc_NMOS=3.73 17_7_L_BIASCM_NMOS=0.5235 17_7_M_BIASCM_NMOS=2 17_7_W_BIASCM_NMOS=3.299 21_2_L_LOAD2_NMOS=0.5397 21_2_M_LOAD2_NMOS=4 21_2_W_LOAD2_NMOS=0.6011 23_1_L_gm3_NMOS=0.8754 23_1_M_gm3_NMOS=18 23_1_W_gm3_NMOS=0.9486 7_1_L_gmf1_PMOS=0.2282 7_1_M_gmf1_PMOS=9 7_1_W_gmf1_PMOS=0.5875 8_2_L_gm1_PMOS=0.2316 8_2_M_gm1_PMOS=2 8_2_W_gm1_PMOS=5.247`

A design note: c30: C0 6.5p

### Song_DACFC (800 pF)

| Limit | A search (line 26) | B search (call 9490) | B exact re-solve |
|---|---|---|---|
| PM>=45 | met (81.43) | met (81.59) | met (81.59) |
| PM<=90 | met (81.43) | met (81.59) | met (81.59) |
| Gain>100dB | NOT met (65.39) | NOT met (66.34) | NOT met (66.34) |
| Ts<1us | met (0.9768) | NOT met (1.088) | NOT met (1.088) |
| PSRR+<-60dB | met (-60.72) | met (-63.29) | met (-63.29) |
| PSRR-<-60dB | met (-61.55) | met (-64.09) | met (-64.09) |
| CMRR<-60dB | met (-66.88) | met (-67.51) | met (-67.51) |
| vn<1mVrms | met (0.6454) | met (0.8451) | met (0.8451) |
| |vos|<0.5mV | met (0.4313) | met (0.4365) | met (0.4365) |
| TC<100ppm/C | met (10.64) | met (8.97) | met (8.959) |
| Area<500 | met (145.6) | met (145.5) | met (145.5) |

Other metrics: A search (line 26): gain_dB 65.39, pm_deg 81.43, gbw_Hz 1.17e+06, ts_rise_us 0.9768, ts_fall_us 0.8852, ts_us 0.9768, sr_V_per_us 0.5823, psrr_pos_dB -60.72, psrr_neg_dB -61.55, cmrr_dB -66.88, vn_mVrms 0.6454, vos_mV 0.4313, tc_ppm 10.64, area 145.6, power_mW 4.145; B search (call 9490): gain_dB 66.34, pm_deg 81.59, gbw_Hz 1.17e+06, ts_rise_us 0.9796, ts_fall_us 1.088, ts_us 1.088, sr_V_per_us 0.6123, psrr_pos_dB -63.29, psrr_neg_dB -64.09, cmrr_dB -67.51, vn_mVrms 0.8451, vos_mV 0.4365, tc_ppm 8.97, area 145.5, power_mW 4.157; B exact re-solve: gain_dB 66.34, pm_deg 81.59, gbw_Hz 1.17e+06, ts_rise_us 0.9796, ts_fall_us 1.088, ts_us 1.088, sr_V_per_us 0.6123, psrr_pos_dB -63.29, psrr_neg_dB -64.09, cmrr_dB -67.51, vn_mVrms 0.8451, vos_mV 0.4365, tc_ppm 8.959, area 145.5, power_mW 4.157

2 ns-step transient (same bench, circuit, load and stimulus): A rise 0.389 us, fall 0.421 us, end-window ptp 0 mV; B rise 0.387 us, fall 0.419 us, end-window ptp 0 mV.

A sizing (line 26): `C0=3.731p C1=15.62p Ib=14.82u 0_8_L_BIASCM_PMOS=0.6209 0_8_M_BIASCM_PMOS=4 0_8_W_BIASCM_PMOS=9.133 10_1_L_gm2_PMOS=0.3943 10_1_M_gm2_PMOS=68 10_1_W_gm2_PMOS=3.578 11_1_L_gmf2_PMOS=0.1743 11_1_M_gmf2_PMOS=21 11_1_W_gmf2_PMOS=7.179 17_7_L_BIASCM_NMOS=1 17_7_M_BIASCM_NMOS=10 17_7_W_BIASCM_NMOS=1.03 21_2_L_LOAD2_NMOS=0.4378 21_2_M_LOAD2_NMOS=29 21_2_W_LOAD2_NMOS=1.855 23_1_L_gm3_NMOS=0.2172 23_1_M_gm3_NMOS=3 23_1_W_gm3_NMOS=5.495 58_2_L_gmf1_PMOS=0.3751 58_2_M_gmf1_PMOS=2 58_2_W_gmf1_PMOS=2.919 5_2_L_gma1_PMOS=0.2164 5_2_M_gma1_PMOS=13 5_2_W_gma1_PMOS=0.818 7_1_L_gma2_PMOS=0.1913 7_1_M_gma2_PMOS=38 7_1_W_gma2_PMOS=0.5118 8_2_L_gm1_PMOS=0.488 8_2_M_gm1_PMOS=1 8_2_W_gm1_PMOS=6.697`

B sizing: `C0=3.731p C1=15.62p Ib=14.82u 0_8_L_BIASCM_PMOS=0.6209 0_8_M_BIASCM_PMOS=4 0_8_W_BIASCM_PMOS=9.133 10_1_L_gm2_PMOS=0.3943 10_1_M_gm2_PMOS=68 10_1_W_gm2_PMOS=3.578 11_1_L_gmf2_PMOS=0.1743 11_1_M_gmf2_PMOS=21 11_1_W_gmf2_PMOS=7.179 17_7_L_BIASCM_NMOS=0.5091 17_7_M_BIASCM_NMOS=10 17_7_W_BIASCM_NMOS=0.5254 21_2_L_LOAD2_NMOS=0.4378 21_2_M_LOAD2_NMOS=29 21_2_W_LOAD2_NMOS=1.855 23_1_L_gm3_NMOS=0.2172 23_1_M_gm3_NMOS=3 23_1_W_gm3_NMOS=5.495 58_2_L_gmf1_PMOS=0.3751 58_2_M_gmf1_PMOS=2 58_2_W_gmf1_PMOS=2.919 5_2_L_gma1_PMOS=0.2164 5_2_M_gma1_PMOS=13 5_2_W_gma1_PMOS=0.818 7_1_L_gma2_PMOS=0.1913 7_1_M_gma2_PMOS=38 7_1_W_gma2_PMOS=0.5118 8_2_L_gm1_PMOS=0.488 8_2_M_gm1_PMOS=1 8_2_W_gm1_PMOS=6.697`

A design note: k1: B best + NMOS sink/cascode group L 0.509->1 at same W/L

### Yan_AZ (1.5e+04 pF)

| Limit | A search (line 14) | A exact re-solve (line 22) | B search (call 7574) | B exact re-solve |
|---|---|---|---|---|
| PM>=45 | met (47.22) | met (47.22) | met (60.13) | met (60.13) |
| PM<=90 | met (47.22) | met (47.22) | met (60.13) | met (60.13) |
| Gain>100dB | met (103) | met (103) | NOT met (96.72) | NOT met (96.72) |
| Ts<1us | met (0.9098) | met (0.9098) | met (0.6111) | met (0.6111) |
| PSRR+<-60dB | met (-80.12) | met (-80.12) | met (-75.81) | met (-75.81) |
| PSRR-<-60dB | met (-73.6) | met (-73.6) | met (-70.72) | met (-70.72) |
| CMRR<-60dB | met (-70.05) | met (-70.05) | met (-66.6) | met (-66.6) |
| vn<1mVrms | met (0.09622) | met (0.09622) | met (0.1553) | met (0.1553) |
| |vos|<0.5mV | met (0.2933) | met (0.2933) | met (0.242) | met (0.242) |
| TC<100ppm/C | met (8.405) | met (8.4) | met (9.578) | met (9.573) |
| Area<500 | met (123.2) | met (123.2) | met (131.6) | met (131.6) |

Other metrics: A search (line 14): gain_dB 103, pm_deg 47.22, gbw_Hz 1.28e+06, ts_rise_us 0.8814, ts_fall_us 0.9098, ts_us 0.9098, sr_V_per_us 0.9976, psrr_pos_dB -80.12, psrr_neg_dB -73.6, cmrr_dB -70.05, vn_mVrms 0.09622, vos_mV -0.2933, tc_ppm 8.405, area 123.2, power_mW 0.3506; A exact re-solve (line 22): gain_dB 103, pm_deg 47.22, gbw_Hz 1.28e+06, ts_rise_us 0.8814, ts_fall_us 0.9098, ts_us 0.9098, sr_V_per_us 0.9976, psrr_pos_dB -80.12, psrr_neg_dB -73.6, cmrr_dB -70.05, vn_mVrms 0.09622, vos_mV -0.2933, tc_ppm 8.4, area 123.2, power_mW 0.3506; B search (call 7574): gain_dB 96.72, pm_deg 60.13, gbw_Hz 2.95e+06, ts_rise_us 0.6111, ts_fall_us 0.5071, ts_us 0.6111, sr_V_per_us 0.8893, psrr_pos_dB -75.81, psrr_neg_dB -70.72, cmrr_dB -66.6, vn_mVrms 0.1553, vos_mV -0.242, tc_ppm 9.578, area 131.6, power_mW 0.3762; B exact re-solve: gain_dB 96.72, pm_deg 60.13, gbw_Hz 2.95e+06, ts_rise_us 0.6111, ts_fall_us 0.5071, ts_us 0.6111, sr_V_per_us 0.8893, psrr_pos_dB -75.81, psrr_neg_dB -70.72, cmrr_dB -66.6, vn_mVrms 0.1553, vos_mV -0.242, tc_ppm 9.573, area 131.6, power_mW 0.3762

2 ns-step transient (same bench, circuit, load and stimulus): A rise 0.839 us, fall 0.833 us, end-window ptp 0 mV; B rise 0.574 us, fall 0.662 us, end-window ptp 0 mV.

A sizing (line 14): `C0=1.135p C1=10p Ib=37.57u 0_14_L_BIASCM_PMOS=0.2311 0_14_M_BIASCM_PMOS=12 0_14_W_BIASCM_PMOS=7.42 11_1_L_gm2_PMOS=0.2103 11_1_M_gm2_PMOS=14 11_1_W_gm2_PMOS=4.108 13_1_L_gmf2_PMOS=0.5 13_1_M_gmf2_PMOS=97 13_1_W_gmf2_PMOS=6.08 14_4_L_gm8_NMOS=0.509 14_4_M_gm8_NMOS=4 14_4_W_gm8_NMOS=7.262 16_4_L_gm5_NMOS=0.1571 16_4_M_gm5_NMOS=10 16_4_W_gm5_NMOS=1.541 18_1_L_gm3_NMOS=1 18_1_M_gm3_NMOS=17 18_1_W_gm3_NMOS=4.83 19_16_L_BIASCM_NMOS=0.7514 19_16_M_BIASCM_NMOS=24 19_16_W_BIASCM_NMOS=0.8588 22_1_L_gmb1_NMOS=0.2033 22_1_M_gmb1_NMOS=66 22_1_W_gmb1_NMOS=2.49 23_1_L_gmb2_NMOS=0.4783 23_1_M_gmb2_NMOS=87 23_1_W_gmb2_NMOS=2.155 9_2_L_gm1_PMOS=0.447 9_2_M_gm1_PMOS=3 9_2_W_gm1_PMOS=5.921 R0=153.1k R1=128.6k R2=223.1k`

B sizing: `C0=1.135p C1=12.21p Ib=37.57u 0_14_L_BIASCM_PMOS=0.2311 0_14_M_BIASCM_PMOS=12 0_14_W_BIASCM_PMOS=7.42 11_1_L_gm2_PMOS=0.2103 11_1_M_gm2_PMOS=14 11_1_W_gm2_PMOS=4.108 13_1_L_gmf2_PMOS=0.2871 13_1_M_gmf2_PMOS=97 13_1_W_gmf2_PMOS=3.493 14_4_L_gm8_NMOS=0.509 14_4_M_gm8_NMOS=4 14_4_W_gm8_NMOS=7.262 16_4_L_gm5_NMOS=0.1571 16_4_M_gm5_NMOS=10 16_4_W_gm5_NMOS=1.541 18_1_L_gm3_NMOS=0.5054 18_1_M_gm3_NMOS=17 18_1_W_gm3_NMOS=2.439 19_16_L_BIASCM_NMOS=0.7514 19_16_M_BIASCM_NMOS=24 19_16_W_BIASCM_NMOS=0.8588 22_1_L_gmb1_NMOS=0.2033 22_1_M_gmb1_NMOS=66 22_1_W_gmb1_NMOS=2.49 23_1_L_gmb2_NMOS=0.4783 23_1_M_gmb2_NMOS=87 23_1_W_gmb2_NMOS=2.155 9_2_L_gm1_PMOS=0.447 9_2_M_gm1_PMOS=2 9_2_W_gm1_PMOS=5.921 R0=153.1k R1=128.6k R2=223.1k`

A design note: r4: b3 with gm1 M 3 and C0 10p
