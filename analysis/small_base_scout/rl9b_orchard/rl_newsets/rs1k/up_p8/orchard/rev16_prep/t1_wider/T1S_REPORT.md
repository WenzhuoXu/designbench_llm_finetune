# T1s cell: the SLIC Standard cohort as a training cell of rev16 (12-24)

Built and installed in `R9/impl_rev16` and `R9/pool_t1s`; not launched. `R9` = Orchard `/project/community/wxu2/dopt_b1_9b`.
Checked on CPU: pool draw and resume, sessions through the installed harness worker for the 8 starts of update 1, launcher up to the
GPU wait. The trainer and the agent loop have not run on a GPU with this cell.

## Admission

| | tasks |
|---|---|
| SLIC Standard training tasks | 6,442 |
| with a stored design in the record | 3,315 |
| stored design outside SLIC's parameter ranges (common_gate_RL 12, common_gate_RL_pmos 31, CS_current_source_pmos 18, CS_degeneration_current_source_pmos 2) | 63 |
| stored design not feasible (fully_differential_cascode_pmos_LG_load) | 1 |
| **admitted** | **3,251, 32 topologies** |

| topology | admitted | easy | medium | hard | frontier |
|---|---|---|---|---|---|
| Fully_differential_folded_cascode_LG_nmos_l1_biasn_biasp_LV | 36 | 21 | 14 | 1 | 0 |
| Fully_differential_folded_cascode_pmos_LG_pmos_l1_biasn_biasp_LV | 152 | 48 | 45 | 37 | 22 |
| cascode_stage_with_current_source_load | 178 | 48 | 48 | 44 | 38 |
| cascode_stage_with_current_source_load_pmos_input | 186 | 48 | 48 | 47 | 43 |
| common_gate_amplifier_with_resistive_load | 142 | 28 | 26 | 51 | 37 |
| common_gate_amplifier_with_resistive_load_pmos_input | 137 | 32 | 54 | 29 | 22 |
| common_source_amplifier_with_current_source_load | 158 | 45 | 51 | 36 | 26 |
| common_source_amplifier_with_current_source_load_pmos_input | 165 | 48 | 41 | 44 | 32 |
| common_source_amplifier_with_diode_connected_nmos_load | 126 | 45 | 31 | 26 | 24 |
| common_source_amplifier_with_diode_connected_nmos_load_pmos_input | 182 | 48 | 47 | 47 | 40 |
| common_source_amplifier_with_pmos_diode_connected_load | 182 | 45 | 48 | 47 | 42 |
| common_source_amplifier_with_resistive_load | 97 | 40 | 23 | 21 | 13 |
| common_source_amplifier_with_resistive_load_pmos_input | 141 | 43 | 42 | 29 | 27 |
| common_source_resistive_degeneration_with_resistive_load | 81 | 13 | 24 | 23 | 21 |
| common_source_resistive_degeneration_with_resistive_load_pmos_input | 172 | 47 | 46 | 32 | 47 |
| common_source_resistive_source_degeneration_with_current_source_load | 190 | 48 | 48 | 47 | 47 |
| common_source_resistive_source_degeneration_with_current_source_load_pmos_input | 179 | 46 | 48 | 41 | 44 |
| common_source_with_nmos_cascode_current_source_load_pmos_input | 182 | 48 | 48 | 47 | 39 |
| fully_differential_LG_pmos_l1 | 45 | 29 | 8 | 4 | 4 |
| fully_differential_cascode_LG_load_biasp_LV_nmos_l1 | 10 | 10 | 0 | 0 | 0 |
| fully_differential_cascode_pmos_LG_load_biasn_LV_pmos_l1 | 49 | 32 | 12 | 4 | 1 |
| fully_differential_pmos_LG_nmos_l1 | 34 | 33 | 0 | 1 | 0 |
| single_ended_LG_nmos | 37 | 22 | 10 | 5 | 0 |
| single_ended_cascode_LG_nmos_l1_biasn_biasp_LV | 25 | 15 | 10 | 0 | 0 |
| single_ended_cascode_current_mirror_pmos_LG_pmos_l1_biasp_LV | 8 | 7 | 1 | 0 | 0 |
| single_ended_cascode_pmos_LG_pmos_l1_biasn_biasp_LV | 55 | 16 | 13 | 15 | 11 |
| single_ended_current_mirror_LG_nmos | 18 | 18 | 0 | 0 | 0 |
| single_ended_miller_compensated_pmos_LG_pmos | 70 | 19 | 26 | 23 | 2 |
| single_ended_pmos_LG_pmos | 66 | 34 | 27 | 5 | 0 |
| single_ended_telescopic_LG_nmos_biasp_LV | 36 | 24 | 12 | 0 | 0 |
| single_ended_telescopic_pmos_LG_pmos_biasn_LV | 13 | 13 | 0 | 0 | 0 |
| single_ended_two_stage_LG_pmos_l1 | 99 | 41 | 34 | 15 | 9 |
| all | 3251 | 1054 | 885 | 721 | 591 |

- Two topologies have no stored design and so no task: single_ended_current_mirror_pmos_LG_pmos, single_ended_miller_compensated_LG_nmos.
- 584 more op-amp tasks have no stored design, but another published start of the same topology passes them. They are out by the order's text.
- **Op-amp stored designs.** The ingest keyed readings by bias current only, so for 708 op-amp tasks the stored current had been measured at another
  row's W/L. The full sizing was taken from the group's own rows (741 of 754 op-amp tasks have a sizing that reproduces the stored power within
  1e-6, and all of these pass) or, failing that, from another published start of the same topology that passes the task. 753 of 754 are admitted.
- Designs used for admission are private: none is in the pool or a prompt.

## Starts

- Published initial state of the task: 2,287 valid, **964 invalid, all kept**. Every invalid one reads "gain not positive"; none fails to read.
  The installed repair return pays (0.3 + 0.7 (41 - c)/40) x 0.5 at the first feasible design, c = the call that reaches it. It uses no level of
  the first reading, so it is defined for them.
- Lines unmet at the start (of 3,251): gain 2,091, bandwidth 2,253, phase margin min 1,611 and max 1,593, power 2,020.
- All 3,251 starts were solved again on Orchard: 0 failures, 0 left out, median 0.072 s; 20 readings differ from trace by more than 1e-6
  (largest relative difference 0.195).

## Cell

- 8 fixed starts per update beside the batch of 96, 8 own sessions each, repair return `fcr1x`, H = 6, K = 4, first-decision credit.
- Draw: topology uniform, then task uniform without repeat until the topology's tasks are used; state saved with the checkpoint.
  No other cell's count changes. In a 200-update dry draw: 1,372 different tasks, 35 to 65 starts per topology.
- Own stratum with its own scale; no other cell's scale or clip moves. Outside the flat-progress series, recorded as `t1s: {n, mean}`.
- `RevLoopManager` splits the 104 items over the 16 workers as 6, 7, 6, 7, ...

## Nearest forms

- SLIC states ranges only for W (0.045 to 500 um) and L (0.045 to 100 um; lower caps on some topologies). R, C and bias current accept any positive
  value.
- The stored SlicEnv edited only the bias current and the capacitor of the op-amp topologies. Their devices now carry W and L too, named by
  netlist group.
- T1s starts are in their own directory `R9/pool_t1s`; `R9/pool_rev16` is still to be built.
- The harness worker's copy in `impl_rev16` gains one import line that registers the family. The harness itself is untouched.

## Rows and time per update

| | rev16 | with T1s |
|---|---|---|
| sessions, 8 per target start + 32 anchors | 544 | 608 |
| trained rows, capacity | 1,696 | 1,760 |
| mini-batch (config value x n = 8) | 212 x 8 = 1,696 | 220 x 8 = 1,760 |
| optimizer steps per update | 1 | **1** |

Time, estimated from mpr1 updates 2 to 12 (mean step 2,182 s; generation 1,458 s; 5.8 M reply tokens): 64 sessions at T1pub repair's 4.3 calls and
about 3,900 tokens a reply add 1.1 M tokens (+18 %), 1.5 M if every session uses all 6 calls (+26 %). With +6 % on the loss passes that is
**about +300 to +420 s, so 2,480 to 2,600 s on mpr1's basis**. Not measured on a GPU. rev16's extra trained turns on reverse starts are not in this figure.

## One task as the model sees it (first call, complete)

```text
<|im_start|>system
You are the optimizer for an engineering design problem. You have the problem's simulator as a tool: each call evaluates one design and returns its native output.

DESIGN BRIEF  amplifier sizing  (cascode_stage_with_current_source_load_pmos_input)
Technology: PTM 65 nm bulk CMOS (model card 65nm_bulk), VDD 1.2 V.
Circuit (Spectre netlist):
subckt cascode_current_source_load_pmos vb1 vb2 vdd vin vout vss
    M1 (vout vb1 net4 vdd) pch w=M1_w l=M1_l
    M0 (net4 vin vdd vdd) pch w=M0_w l=M0_l
    M2 (vout vb2 vss vss) nch w=M2_w l=M2_l
ends cascode_current_source_load_pmos
subckt cascode_current_source_bias_pmos vbcas vbn vdd vss
    M6 (vbn vbcas net5 vdd) pch w=M6_w l=M6_l
    M5 (net5 vbcas vdd vdd) pch w=M5_w l=M5_l
    M9 (vbcas vbcas net2 vdd) pch w=M9_w l=M9_l
    M3 (net2 vbcas vdd vdd) pch w=M3_w l=M3_l
    M4 (vbn vbn vss vss) nch w=M4_w l=M4_l
    I0 (vbcas vss) isource dc=iref type=dc
ends cascode_current_source_bias_pmos
X0 (vbcas vbn vdd 0) cascode_current_source_bias_pmos
X1 (vbcas vbn vdd vb_in vout 0) cascode_current_source_load_pmos
Sizable parameters: X0.I0: iref; X0.M3: M3_l, M3_w; X0.M4: M4_l, M4_w; X0.M5: M5_l, M5_w; X0.M6: M6_l, M6_w; X0.M9: M9_l, M9_w; X1.M0: M0_l, M0_w; X1.M1: M1_l, M1_w; X1.M2: M2_l, M2_w
Targets (each is met within 5 %, the limits below include it):
  gain_dB                    >= 46.9 dB
  bandwidth_MHz              >= 0.115 MHz
  phase_margin_deg           >= 30 deg
  phase_margin_deg           <= 90 deg
  power_uW                   <= 177.8 uW
A reading meets no target when the gain is not positive. Gain, bandwidth and phase margin do not count when the in-band flatness exceeds 6 dB. A stable response without a 0 dB crossing meets the phase margin.

CONSTRAINTS: gain_dB >= 44.555 dB; bandwidth_MHz >= 0.10925 MHz; phase_margin_deg >= 28.5 deg; phase_margin_deg_max <= 94.5 deg; power_uW <= 186.69 uW
In readings, margin = (value − limit)/|limit| for >=, (limit − value)/|limit| for <=: a fraction of the limit, positive = satisfied.

NATIVE EDITS
- SET_W(device, w): set the gate width of the device
    device: enum in {X0.M3, X0.M4, X0.M5, X0.M6, X0.M9, X1.M0, X1.M1, X1.M2}
    w: float in [0.045, 500.0] [um]
- SET_L(device, l): set the gate length of the device
    device: enum in {X0.M3, X0.M4, X0.M5, X0.M6, X0.M9, X1.M0, X1.M1, X1.M2}
    l: float in [0.045, 100.0] [um]
- SET_BIAS(element, value): set a bias current
    element: enum in {X0.I0}
    value: float [uA] - positive
- MATCH(devA, devB): give devB the W and L of devA (same transistor type)
    devA: enum in {X0.M3, X0.M4, X0.M5, X0.M6, X0.M9, X1.M0, X1.M1, X1.M2}
    devB: enum in {X0.M3, X0.M4, X0.M5, X0.M6, X0.M9, X1.M0, X1.M1, X1.M2}
- BUNDLE[EDIT; EDIT; ...]: applies several edits in one call, all or none; if any element is refused the whole bundle is refused and the state of each element is reported.
Values are applied exactly as written; a value outside its range is refused.

CALLS
- You have a budget of 40 simulator calls. Every reply costs one call: an evaluated design, a refused edit and a reply without a valid ACTION and PARENT all count.
- An edit that reproduces a design already in the tree costs nothing; its stored reading is returned.
- Any design in the tree (#ids) can be the PARENT of your next edit at no cost.
- The episode runs until the budget is used. Your result is a feasible design in the tree.

REPLY FORMAT
Think first. Then write your rationale for this call, then exactly one line
ACTION: <one native edit, or BUNDLE[...]>
and exactly one line
PARENT: #<id of the design the edit applies to>
with nothing after it.<|im_end|>
<|im_start|>user
SUPPLIED DESIGNS (already evaluated, free)
#0 (initial design)
DESIGN (W, L in um; bias in uA or V; C in pF; R in kohm)
X0.M3          pfet  W 124.2 L 2.628
X0.M4          nfet  W 111.7 L 18.04
X0.M5          pfet  W 107.6 L 11.91
X0.M6          pfet  W 128.1 L 14.61
X0.M9          pfet  W 134.9 L 12.43
X1.M0          pfet  W 237.4 L 10.15
X1.M1          pfet  W 192.2 L 20
X1.M2          nfet  W 68.61 L 20
X0.I0 145.3 uA
SLIC EVALUATOR (ngspice, PTM 65nm card, Spectre-syntax netlist)  topology cascode_stage_with_current_source_load_pmos_input
OPERATING POINT
device       type   id[uA]    vgs[V]   vds[V]   vth[V]   vdsat[V] gm[uS]    gds[uS]   region
X0.M3               -144.1    -1.23    -0.07704 -0.365   -0.7614  117.8     1769      -
X0.M4               55.42     0.5771   0.5771   0.423    0.1666   558.7     0.7689    -
X0.M5               -69.36    -1.23    -0.2172  -0.365   -0.7621  65.54     265.5     -
X0.M6               -69.35    -1.013   -0.4056  -0.4065  -0.5631  148.9     74.13     -
X0.M9               -144.1    -1.153   -1.153   -0.3803  -0.6929  301.3     0.8702    -
X1.M0               -26.87    -0.5519  -0.3864  -0.365   -0.1972  246.3     0.8707    -
X1.M1               -26.87    -0.8438  -0.1655  -0.4359  -0.4005  73.8      119.1     -
X1.M2               30.73     0.5771   0.6481   0.423    0.1666   309.8     0.3909    -
MEASUREMENTS: bandwidth_MHz 0.002443; gain_dB 47.89; phase_margin_deg 47.83; power_uW 289.8
bandwidth kind f3db; in-band flatness 0 dB; phase margin status measured; offset - V; CMRR - dB; PSRR+ - dB; PSRR- - dB
gain_dB                      >= 44.555 : 47.89 ok (margin +0.0749)
bandwidth_MHz                >= 0.10925 : 0.00244297 VIOLATED (margin -0.9776)
phase_margin_deg             >= 28.5 : 47.83 ok (margin +0.6782)
phase_margin_deg_max         <= 94.5 : 47.83 ok (margin +0.4939)
power_uW                     <= 186.69 : 289.83 VIOLATED (margin -0.5525)
FEASIBLE: no

INCUMBENT: no feasible design yet.
BUDGET: 0 of 40 calls used, 40 remaining.<|im_end|>
<|im_start|>assistant
<think>

```
