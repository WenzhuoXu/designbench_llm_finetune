# What is on disk for a wider T1 training pool: LOADBench and SLIC, 2026-12-24

Read-only. No solver was run. Counts come from the stored files (`inv17.py`, `inv17b.py`; outputs
`TR/rs16/inv17/{out,outb}.txt`) and from `INVENTORY_public_benchmarks_20261211.md` section 1 (called INV below).

- `TR` = trace `/trace/scratch/biosimmlab/wxu2/dopt`
- `OR` = Orchard `/project/community/wxu2/dopt`
- `GD` = Drive `gdrive:dopt_backup/orchard/community/dopt/data`

## 1. LOADBench (Zenodo 21759759, arXiv 2610.21591, CC BY 4.0)

### What is stored

| Item | Where | State |
|---|---|---|
| 101 netlists with the authors' bench, extractor (holds the sizing rules) and example sizes | `TR/data/loadbench_tb`, `OR/solvers/t1/loadbench_tb` | complete, 8.7 MB |
| Model library `reduced_sky130_combined` (continuous models) | same folders | complete |
| Pareto fronts `FinalPOFfull.csv` | `TR/inv/lb_release/<family>/<topology>/` | 87 of 101 topologies |
| Intermediate designs, first 7-20 generations | same folders, `all_sims_head.csv` | 2,394,112 rows, all 101 topologies |
| Intermediate designs, full `all_sims.zip` | Drive only: `GD/raw/loadbench/*.zip` (33.8 GB) | no longer on Orchard; total rows not measured |
| Problem records | `TR/data/records/T1.jsonl.gz`; with our own readings `T1_filled_loadbench.jsonl.gz` | 1,957 records on 85 topologies |

| Family | Topologies | With a Pareto front | Pareto points | MOS devices | Capacitors | Input pair PMOS / NMOS |
|---|---|---|---|---|---|---|
| One stage | 31 | 30 | 30,607 | 6-18 | 0 | 9 / 22 |
| Symmetrical | 8 | 8 | 8,176 | 12-19 | 0 | 6 / 2 |
| Two stage | 44 | 38 (2 of them with 3 and 2 points) | 36,762 + 5 | 8-23 | 1 | 15 / 29 |
| Three stage | 18 | 11 | 11,200 | 12-25 | 2 | 15 / 3 |

The W1 records split the 85 topologies 54 train / 11 dev / 20 held-out problem (1,222 / 255 / 480 records). That split is
W1's own; it is not the T1pub split.

### Metrics carried by the stored pairs

- Pareto files (12): DC gain, ft, power, phase margin, SR+, SR-, offset, ICMR min and max, output min and max, area.
- `all_sims` adds CMRR, one PSRR, ICMR and output range, each sizing rule, and the feasible flag.
- Not stored anywhere: settling time, output noise, temperature coefficient, PSRR of the negative supply.
- Area is the sum of W x L in um2. T1pub's area is a square root that also counts R and C, so the two are not comparable.

### Wrapper

`LoadbenchEnv` exists: `dopt/families/t1_analog/records.py` (on Orchard under `OR/solvers/code/`), family `T1_analog`,
chosen by `design0.format = loadbench_params`.

- It runs the authors' bench and extractor unchanged.
- Verbs: SET_W, SET_L, SET_M, SET_CC, MATCH. The bias is fixed at 10 uA.
- Objective: minimum power. Limits: gain, ft, PM >= 60 deg and all sizing rules met. The gain and ft limits are W1's own
  Pareto quantiles; the release publishes no per-topology specification.
- Against the archive: 1,741 of 1,775 compared start designs agree on gain, ft, power, PM and area within 1e-3; 182 further
  starts gave no output (INV 1.6).

### Does a LOADBench netlist run under the T1pub bench as it stands? No

No such run is on record. What stops it, from the files:

| Point | T1pub bench (`agfeas_20261211`) | LOADBench netlist |
|---|---|---|
| Loader | reads an AnalogGym netlist and design-variable file; parameters must be named `MOSFET_a_b_W_name_NMOS`, `CAPACITOR_n`, `CURRENT_n_BIAS` | `param_w1`, `param_cc1`, ...: no variable would be found |
| Ports | `gnda vdda vinn vinp vout` | `ibias in1 in2 out sourceNmos sourcePmos`; in1 is the non-inverting input |
| Bias | current source inside the circuit, a design variable of 1-40 uA | ibias pin, 10 uA drawn to ground by the bench |
| Device models | `nfet_01v8`, `pfet_01v8` | `nfet_01v8_lvt`, `pfet_01v8_lvt` only. The T1pub model file includes both cards; the PMOS lvt card starts at L 0.35 um, below which T1pub's 0.15 um floor has no model |
| Size box | W 0.42-10 um, L 0.15-1 um, M 1-100 | observed W 0.42-1,010 um at M = 1, L 0.15-20.2 um |
| Operating-point table | instances named `xm...` | instances named `X1`, `XNormalTransistor...`: the table would be empty |
| Input level | common mode 0.45 V, step 0.3 to 0.5 V | common mode 0.9 V |
| Load | paper Table 6 value per circuit | 1 pF for all; no Table 6 value exists |

Settling time itself is not an obstacle: the T1pub transient bench would compute it. No stored LOADBench pair holds it.

Ports, bias, names and load can be bridged by a wrapper file. The size box, the lvt minimum length and the input level change
the problem itself.

### Stored Pareto points against the T1pub lines that both sides measure

Measured under LOADBench's own bench (1 pF load; gain, PM and offset at 0.9 V common mode). "Topologies" = those with at least
one such point.

| Condition | One stage | Symmetrical | Two stage | Three stage |
|---|---|---|---|---|
| fronts with more than 10 points | 30 | 8 | 36 | 11 |
| gain > 100 dB | 0 points | 0 points | 301 points, 10 topologies | 4,870 points, 10 topologies |
| input range covers 0.3-0.5 V | 5,508 points, 25 topologies | 2,511, 8 | 6,753, 26 | 1,138, 6 |
| gain, PM 45-90 deg and input range together | 0 | 0 | 267 points, 10 topologies | 632 points, 4 topologies |
| every L inside 0.15-1 um | 2,764 points, 13 topologies | 269, 8 | 2,184, 17 | 0 |

These fronts come from LOADBench's own search, which did not aim at T1pub's limits. They do not show that the other
topologies cannot meet them.

### ngspice seconds per call (our backend, one core, start designs)

| Family | n | Median | Mean | 90th percentile | Max |
|---|---|---|---|---|---|
| One stage | 674 | 2.9 | 5.5 | 13.9 | 76.8 |
| Symmetrical | 192 | 12.3 | 13.9 | 27.0 | 37.1 |
| Two stage | 827 | 13.2 | 17.6 | 38.6 | 96.8 |
| Three stage | 264 | 3.4 | 7.5 | 16.2 | 63.5 |

Seconds under the T1pub bench: not measured (its own circuits take 23.3-40.0 CPU-s).

## 2. SLIC training cohort (slic-data @55645752)

Paths: `TR/data/records/T1.jsonl.gz` (10,794 records); SLIC's own files in
`/trace/scratch/biosimmlab/wxu2/dopt_bench/repo/slic-agent/data` and `OR/solvers/t1/slic-agent/data`; `GD/raw/slic`.
Task sets CC BY 4.0; the PTM model cards are free for research use only.

### Topologies and task counts

34 topologies. Every one has 128 `hard` tasks; the `standard` count is in brackets. Total 6,442 standard + 4,352 hard.

- **Simple stages (16):**
  - cascode_stage_with_current_source_load (190), ..._pmos_input (190)
  - common_gate_amplifier_with_resistive_load (190), ..._pmos_input (190)
  - common_source_amplifier_with_current_source_load (189), ..._pmos_input (189)
  - common_source_amplifier_with_diode_connected_nmos_load (190), ..._pmos_input (189)
  - common_source_amplifier_with_pmos_diode_connected_load (186)
  - common_source_amplifier_with_resistive_load (189), ..._pmos_input (188)
  - common_source_resistive_degeneration_with_resistive_load (190), ..._pmos_input (187)
  - common_source_resistive_source_degeneration_with_current_source_load (190), ..._pmos_input (190)
  - common_source_with_nmos_cascode_current_source_load_pmos_input (190)
- **Fully differential (6):**
  - Fully_differential_folded_cascode_LG_nmos_l1_biasn_biasp_LV (190)
  - Fully_differential_folded_cascode_pmos_LG_pmos_l1_biasn_biasp_LV (189)
  - fully_differential_LG_pmos_l1 (189), fully_differential_pmos_LG_nmos_l1 (190)
  - fully_differential_cascode_LG_load_biasp_LV_nmos_l1 (190)
  - fully_differential_cascode_pmos_LG_load_biasn_LV_pmos_l1 (190)
- **Single-ended (12):**
  - single_ended_LG_nmos (189), single_ended_pmos_LG_pmos (189)
  - single_ended_current_mirror_LG_nmos (190), single_ended_current_mirror_pmos_LG_pmos (190)
  - single_ended_cascode_LG_nmos_l1_biasn_biasp_LV (190), single_ended_cascode_pmos_LG_pmos_l1_biasn_biasp_LV (190)
  - single_ended_cascode_current_mirror_pmos_LG_pmos_l1_biasp_LV (190)
  - single_ended_telescopic_LG_nmos_biasp_LV (190), single_ended_telescopic_pmos_LG_pmos_biasn_LV (190)
  - single_ended_miller_compensated_LG_nmos (189), single_ended_miller_compensated_pmos_LG_pmos (190)
  - single_ended_two_stage_LG_pmos_l1 (190)

They hold 1-24 MOS devices. Two have a compensation capacitor (the Miller pair). None has three stages.

### The four targets

One form on all 10,794 tasks:

| Target | Range | Median |
|---|---|---|
| gain >= | 3.1-91.4 dB | 31.8 |
| bandwidth >= | 0.00141-493,000 MHz | 0.259 |
| phase margin within | 30-90 deg, the same on every task | - |
| power <= | 0.1-12,067 uW | 20.8 |

- SLIC itself has no objective, only the four targets. Minimum power was added by our ingest.
- Goal level, standard: easy 1,566, medium 1,667, hard 1,613, frontier 1,596. Hard: gain 1,462, bandwidth 1,462, power 1,428.
- Start design marked invalid by SLIC: 1,898 of 6,442 standard, 2,210 of 4,352 hard.
- After our search, 4,210 tasks on 32 topologies hold an `ordinary` / `better` pair (3,315 standard, 895 hard); 6,584 have
  none. Every start is infeasible. File: `TR/data/records/T1_filled_slic_sweep6k.jsonl.gz`. (`T1_filled_slic.jsonl.gz` is
  truncated.)

### What the wrapper does

`SlicEnv` in the same `records.py`, with `slic_worker.py` running SLIC's own evaluator (PTM 65 nm, ngspice-41) in its own
environment. Median 0.08 s, mean 0.18 s per call (444,376 calls).

- Verbs: SET_W, SET_L, SET_M (where the netlist has it), SET_BIAS, SET_CC, SET_RZ, MATCH.
- State text: operating point per device; gain, bandwidth, phase margin and power; one line with bandwidth kind, in-band
  flatness, offset, CMRR and both PSRR; objective; each limit with its margin.

### What differs from T1pub

| | SLIC wrapper | T1pub |
|---|---|---|
| Technology | PTM 65 nm, 1.2 V | sky130, 1.8 V |
| Netlist text | Spectre syntax | SPICE syntax |
| Objective | minimum power | maximum FOML + FOMS |
| Limits | 5 lines from 4 targets, different on every task | the same 11 lines on every circuit |
| Not measured by its evaluator output | slew rate, settling time, noise, temperature coefficient, area | - |
| Device names | instance path, one per transistor (`X0.M0`) | device group shared by matched transistors |
| MATCH | same verb and meaning | same |
| Parameter ranges | our own (W 0.065-500 um, L 0.065-50 um); the ingest records none from SLIC | paper Eq. 7 box |
| Prompt | no testbench paragraph, no range line, no area formula | all three present |

SLIC's own agent interface (relative steps of 1-100 %) is not used by our wrapper.

## 3. Device graphs against the 13 T1pub circuits

- **On record:** the ingest hashes each circuit's device-net graph. No hash is shared between sources: the 85 LOADBench, 34 SLIC
  and 18 AnalogGym circuits are all different groups. All 13 T1pub circuits were in that comparison.
- **Limit of that record for LOADBench:** the hash counts current sources. AnalogGym netlists hold their bias source inside and
  LOADBench netlists do not, so those two could never have matched.
- **Same hash with current sources left out (`inv17b.py`):** no match between any of the 101 LOADBench or 34 SLIC topologies and
  any of the 13 circuits, held-out or training. None even has the same numbers of NMOS, PMOS, capacitors and resistors.
- **Not compared:** near matches, such as the same compensation scheme with another bias network. LOADBench's
  1_1_4 three-stage netlist, for example, has two capacitors from the first- and second-stage outputs to the output, as
  Leung_NMCF does.

## 4. Free CPU on trace after the board generation

- **Cap:** 128 cores for the whole group on `biosimmlab`, so 3,072 core-hours a day at most.
- **In use now:** nothing of ours; the board generation and value jobs finished at 19:52 (271 core-hours today).
- **Rest of the group:** 2,639 core-hours in the last 14.9 days, about 177 a day, uneven (none since 12-21).
- **Free: about 2,900 core-hours a day** on average, with 128 cores at once as the limit.
- At 22:55, 124 cores were idle on the partition. A 64-core job at 17:32 started at once.
- `cpuonly` comes on top: 224 idle cores and 6 waiting jobs at 22:55. Its waits vary (a 32-core job waited 8 hours today), so
  no daily figure is given.
