# T1 — amplifier and LDO sizing (ngspice + SkyWater sky130)

## Solver

- **ngspice 44.2**, built from source on trace (`/trace/home/wxu2/dopt/envs/ngspice/bin/ngspice`; override with `DOPT_NGSPICE`). AnalogGym's README warns that conda's ngspice-41 gives wrong results for some DC sweeps, so it is not used.
- **SkyWater sky130A** from open_pdks via volare c6d73a35 (`sky130_fd_pr` only; `DOPT_PDK`), BSIM4 models, corner tt, 27 °C.
- `trim_models.py` writes `dopt_tt.lib.spice`. This is the tt corner restricted to the device types the topologies instantiate: 1.8 V nfet/pfet including lvt, plus the r+c files for the MIM capacitors and poly resistors. The model cards are the PDK's own, untouched. On the NMCF amplifier it gives identical results to the full `sky130.lib.spice tt` at 1.7 s per call instead of 13 s. Set `DOPT_T1_FULL_LIB=1` to use the full library.

## Topologies

These are vendored from AnalogGym (BSD-3, `topologies/LICENSE`, commit 0a9d1390):
- **16 op-amps** (`topologies/amp`, three-stage and two-stage compensation schemes: NMCF, NMCNR, SMC, AFFC, IAC, PFC, CFCC, TCFC, DFCFC1/2, ACBC, AZC, DACFC, CLIA, AZ, RAFFC). AnalogGym also lists Qu_LEC, but its netlist file is empty upstream (0 bytes at 0a9d1390), so it is left out;
- **4 LDOs** (`topologies/ldo`: ldo_simple, ldo_folded_cascode, ldo_1, ldo_2).

The default sizes are AnalogGym's design-variable files. The SLIC tasks, pphilip/analog-circuits-sky130 rows and LOADBench archives come in through the ingest workstream as further problems, prior evaluations and witnesses on the same interface.

## Testbenches

These follow AnalogGym's own.

**Amplifier** (`TB_Amplifier_ACDC`):
- open-loop response through a 1 TH / 1 TF loop break, with the AC signal at the inverting input;
- PSRR+ from a buffer copy with AC on the supply;
- supply current from a unity-gain buffer copy;
- `op`, then `ac dec 20 1e-4 Hz–1 GHz` (the sweep starts far below the dominant pole, so its first point gives the DC phase).

**Phase margin** (amplifier open loop and LDO loop gain alike):
- the phase is unwrapped from the 1e-4 Hz point; the DC reference is ref = 180 · round(phase(1e-4 Hz) / 180);
- an odd multiple of 180° is negative feedback; an even multiple (DC phase 0, positive feedback) has no phase margin;
- at the first 0 dB crossing (linear in log f), PM = 180 − (ref − phase at the crossing);
- a value outside (−180°, 180°], no gain above 0 dB at DC, or no crossing in the sweep gives no PM, and a requirement PM ≥ x is then violated.

**LDO** (`ldo_*_acdc.cir`):
- loop response from the 1 TH / 1 TF break at the feedback input, at maximum and at minimum load;
- PSRR at 1 kHz;
- line regulation over AnalogGym's VDD range at maximum load;
- load regulation over the load range;
- quiescent current at minimum load.

## Verbs

| verb | arguments | effect |
|---|---|---|
| `SET_W(device, w)` | device group, 0.42–100 µm | Sets the gate width of every transistor in the group. |
| `SET_L(device, l)` | 0.15–20 µm | Sets the gate length. |
| `SET_M(device, m)` | integer 1–2000 | Sets the multiplier (parallel devices). |
| `SET_BIAS(source, value)` | `I0`/`Ib` in µA (0.05–500), `Vb`/`Vb1`/`Vb2` in V (0–VDD) | Sets a bias current or voltage. |
| `SET_CC(cap, value)` | amp `C0`/`C1`.. in pF (0.01–100); LDO `Cfb`/`C0`/`CL`.. as counts of 10×10 or 30×30 µm MIM units | Sets a compensation, feedback or output capacitor. |
| `SET_RZ(res, value)` | amp `R0`.. in kΩ (0.01–10000); LDO `Rfb`/`R0` as the parallel count of high-po poly units | Sets a resistor. |
| `MATCH(devA, devB)` | two groups of the same transistor type | Gives devB the W, L and m of devA. |
| `BUNDLE[...]` | | Applied or refused as a whole. |

A device group is one W/L/m parameter set:
- in an amplifier, the netlist shares it across several instances, e.g. `gm1_P` covers both input transistors and `BIASCM_P` the PMOS current mirrors;
- in an LDO, each Mx is its own group, and a topology-matched device (`W_M2=W_M1`) is sized with its partner. A verb on it is refused with that reason.

The brief prints the netlist and each group's instances (d/g/s nets, instance multiplier).

## Objective and constraints

| kind | objective | constraints |
|---|---|---|
| amplifier | minimise power (µW) | `gain_dB >=`, `UGF_MHz >=`, `PM_deg >=` |
| LDO | minimise quiescent current at minimum load (µA) | `loop_gain_dB >=` (worse of the two loads), `PM_maxload_deg >=`, `PM_minload_deg >=`, `PSRR_1kHz_dB >=`, `line_reg_mV_per_V <=`, `load_reg_mV_per_mA <=`, `Vout_error_mV <= 20` |

A failed operating point or AC run counts as one call and returns a failure. A loop that never crosses 0 dB has no UGF or PM, so its constraints are violated.

## Printout

`render` shows:
- the testbench conditions;
- the operating point of every transistor in the measured instance: id, vgs, vds, vth, vdsat, gm, gds and region (sat / triode / sub-vt);
- the AC summary and a decade Bode table (amplifier), or the loop, PSRR, line, load and Iq readout (LDO);
- the objective and the checks.

## Generator (`make_problem(index)`)

1. **Topology:** taken from the interleaved list (amplifiers, with an LDO every fourth). The amp load C_L is 0.5–2 × AnalogGym's; the LDO maximum load is 0.5–1 × AnalogGym's.
2. **Sampling:** 40 sizings are drawn log-uniformly (÷3..×3) around the AnalogGym default and simulated. If none is stable (PM ≥ 45° amp / 30° LDO), a second round enlarges the capacitors ×2..×10. If neither round finds a stable sizing, the next topology is used.
3. **Reference:** a stable sample with the best gain/UGF/power (amp) or loop-gain/Iq (LDO) trade-off.
4. **Spec:** set just inside the reference's measured performance (spec tightness is a generator knob), so the reference is feasible.
5. **Start:** even indices are *repair*, odd indices *headroom*; `make_problem(index, start=...)` forces the kind. (The LDOs sit at fixed parities of the 20-topology cycle, so parity alone gives ldo_simple only headroom starts and the other LDOs only repair starts; v4 forced 17 extra indices to get both kinds.)
   - *repair*: a sampled sizing that violates 1–2 requirements.
   - *headroom*: a feasible sample that draws more power or Iq than the reference. If there is none, the reference over-biased instead: bias currents ×1.3–1.8, tail-gate bias voltages +30–80 mV, kept only if still feasible.
6. **Witnesses:**
   - *ordinary*: the reference.
   - *better*: coordinate search from the reference (×0.8 / ×1.25 per parameter, 360 calls), keeping feasible objective gains. If it finds nothing strictly better, the next topology is used.
7. **Budget:** B = 40.

## W1 records (`records.py`, `dopt/scripts/fill_t1_records.py`)

The W1 ingest records load through the same `T1` env: `AnalogEnv.load` dispatches on `design0["format"]` to one backend per source convention. Each record runs on its own source's bench; PTM records never enter the sky130 pipeline.

| format | source | convention and bench | check against the source's own reading |
|---|---|---|---|
| `spectre_params` | SLIC (slic-agent @ 6f26623) | PTM 65 nm, Spectre-syntax netlists; `slic_worker.py` runs SLIC's `construct_netlist_from_dataset` + `NgspiceRunner.run_simulation` inside SLIC's own env and ngspice | identical to the stored metrics |
| `loadbench_params` | LOADBench (Zenodo 21759759) | `CombinedTestBench.cir` + `standalone_tb_extract.py` with LOADBench's own `reduced_sky130_combined` (continuous models; its sizes reach W ≈ 1 mm at nf = 1, outside the binned sky130 cards); `params.cir` W/L in µm, C in F | 8 of 8 probed records (all four stage types) match the released gain, ft, power, PM and area to the released precision |
| `spice_params` | AnalogGym amps and LDOs | AnalogGym's `TB_Amplifier_ACDC/Tran`, `ldo_*_acdc/tran` with the pinned sky130 tt library | amplifier: AnalogGym's ACDC bench run natively (full tt corner) on the Alfio_RAFFC default gives the same gain, power, CMRR, PSRR, TC and offset; LDO not cross-checked |
| `netlist_json` | pphilip/analog-circuits-sky130 rows | the row's own testbench with VDD AC set to 0 for gain/UGF/PM and a second AC run for PSRR | — |

Design values are in verb units (µm, µA, V, pF, kΩ, counts); each backend converts to its netlist's units. Parameters a topology ties to another are not editable.

The filler works per group:
- **Pool:** every record's design0 and every archive witness design of the group, solved once; a pool reading is rescored, not re-solved, under each record's constraints.
- **Limits:** sky130 rows carry no limits. They follow the generator's rule: the reference is the group-pool design with PM ≥ 45°, gain ≥ 5 dB and the best gain + 20 log UGF − 10 log power; then gain ≥ ⌊ref − U(0.5, 4)⌋ dB, UGF ≥ ref × U(0.6, 0.95), PM ≥ ⌊min(60, ref − U(0.5, 3))⌋° (draws seeded by problem id). Groups with fewer than 12 designs first add 16 log-uniform ÷2..×2 sizings around the starts. If none qualifies as the reference, the generator's further rounds follow: 40 sizings ÷3..×3, then 40 with the capacitors ×2..×10. These sampled sizings also serve as prior evaluations.
- **SLIC sweep and coverage search:** SLIC goals sit near the best known designs and the release has no reference solutions. Each SLIC group's pool therefore gains:
  - 3,000 sizings: half ÷4..×4 around the records' starts, half ÷2..×2 around the 50 designs meeting the most of the group's goals;
  - a coverage search of up to 6,000 calls: for each goal no pool design meets, a (1+4) evolution strategy on log-sizes (48 calls) from the least-violating pool design, with every new design checked against all the group's goals.

  The feasibility coordinate search then gets 60 calls per SLIC record.
- **Witnesses:** the archive pair (LOADBench) when both are feasible on the bench and better beats ordinary; otherwise pool median and pool best feasible; otherwise coordinate search (×0.8 / ×1.25, the generator's rule) for a feasible design and then 60 calls for a better one. A record with none gets `witnesses_private.missing`.
- **prior_evals:** 3 pool designs of the same group in the record's parameter set (other records' starts, archive witnesses, the sampled sizings of small groups; never search or sweep designs), excluding design0 and the witnesses, in sha256(problem_id|design) order.
- `budget_B` 40, `think_budget_tokens` 8000; `source_group`, the source constraints and the biased-sample flag are kept.
- **Excluded:** pphilip OCB groups (`sky130:ocb_101`, `sky130:ocb_301_bo`). The release bench drives VDD with AC 1 in the same AC analysis as the signal, so its gain label is supply feed-through. With the signal source alone, 0 of 80 sampled OCB rows have gain above 0 dB.

## Measured solve time

See `dopt/families/REPORT.md`.
