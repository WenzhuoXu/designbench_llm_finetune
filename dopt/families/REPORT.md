# Trained solver families T1–T4: build report (2026-12-02)

All four families implement the spec v1 §3 `DesignEnv` (`dopt/env.py`):
- `load`, `grammar`, `apply`, `solve`, `render`, `key`;
- `render_design` and `brief` in addition.

The registry is `dopt.families` (`get_env`, `load_env(record)`, `make_problem(family, index)`).

`apply` takes a verb or a `BUNDLE[...]`:
- a bundle is applied or refused as a whole, and `last_apply_report` gives each element's state;
- `apply` never calls the solver;
- it refuses unknown verbs, wrong arity, out-of-range values, family-specific illegal states, and no-op changes.

The other methods:
- `solve` is the one counted call. It returns a `Result`: objective, constraints with value, limit, margin and relative margin, feasible, valid, diagnostics, failure reason, the native output, solver version and settings, and wall seconds.
- `key` is the sha256 of the problem's static spec plus the canonical design. Solver version and settings are matched separately (spec §3).

Each family has a README with its verbs, objective, constraints, printout and generator: `t1_analog/`, `t2_airfoil/`, `t3_frame/`, `t4_thermal/`.

## Where things are on trace

Everything runs on trace; nothing ran on the PC.

| what | path |
|---|---|
| code checkout | `/trace/home/wxu2/dopt/repo/solver_families/dopt` (same tree as this branch) |
| python env (3.11, numpy 2.4.6, scipy 1.17.1, scikit-fem 12.0.2) | `/trace/home/wxu2/dopt/envs/dopt` → scratch |
| ngspice 44.2 (source build, KLU) | `/trace/home/wxu2/dopt/envs/ngspice/bin/ngspice` → scratch |
| XFOIL 6.99 (MIT source, gfortran) | `/trace/home/wxu2/dopt/envs/bin/xfoil` |
| sky130A (volare c6d73a35, `sky130_fd_pr`) + `dopt_tt.lib.spice` | `/trace/home/wxu2/dopt/data/pdk` → scratch |
| AnalogGym clone (0a9d1390) | `/trace/home/wxu2/dopt/data/src/AnalogGym` |
| 20 sample problems per family | `/trace/home/wxu2/dopt/data/families/v1/{T1,T2,T3,T4}/problems.jsonl` (+ `calls.jsonl`, `summary.json`) |
| backup copy | `/trace/scratch/biosimmlab/wxu2/dopt/backup/families_v1` |
| run script | `/trace/home/wxu2/dopt/repo/solver_families/run_samples.sh FAMILY N WORKERS TAG` |

The trace home quota (25 GB) hit "Disk quota exceeded" during the build. Envs and solver builds therefore live on `/trace/scratch/biosimmlab/wxu2/dopt` and are symlinked into `dopt/envs` and `dopt/data`.

## Sample problems (20 per family) and measured solve time

Per-call solve time is wall time of `env.solve()` on trace node trace123 (partition cpuonly-debug, 1 thread per call, 8 calls running in parallel on the node). Per problem it covers seven calls: design0, both witnesses, and the native edits (three single verbs and one bundle) applied to design0 through `apply()`. These are 139–140 calls per family; T4 has 81, because the sampled edits are often refused there (overlap, rail).

| family | solver | problems | starts (repair / headroom) | solve time per call: median / mean / p90 / max | generation per problem | better vs ordinary witness |
|---|---|---|---|---|---|---|
| T1 amp + LDO | ngspice 44.2 + sky130 tt | 20 (17 amp, 3 LDO; 19 topology groups) | 12 / 8 | 1.65 / 1.74 / 1.94 / 3.86 s | 306 s | power or Iq −0.5 % to −74 % (median −21 %) |
| T2 airfoil | XFOIL 6.99 | 20 | 8 / 12 | 0.153 / 0.209 / 0.525 / 0.98 s | 46 s | L/D +8.8 % to +76 % (median +31.5 %) |
| T3 frame (heavy) | frame3d2 | 20 (16 groups: family × bays) | 10 / 10 | 0.30 / 0.32 / 0.48 / 0.63 ms | 1.1 s | mass −1.9 % to −15.5 % (median −8.4 %) |
| T4 thermal | scikit-fem P1 (9–18 k nodes) | 20 (14 groups) | 10 / 10 | 0.051 / 0.051 / 0.058 / 0.063 s | 30 s | cost −20 % to −99.7 % (median −81 %) |

Across all 80 problems, both witnesses are feasible. Each "repair" design0 is infeasible and each "headroom" design0 is feasible.

`summary.json` per family is in `dopt/families/samples_v1/`.

## Choices made while building

1. **T1 model library.** Loading the full `sky130.lib.spice tt` costs about 12 s of a 13 s call. `trim_models.py` writes a tt library that keeps the PDK's own cards for the device types the topologies use and drops the others. Same netlist, same numbers (NMCF: 95.13 dB, 4.062 MHz, PM −10.89°, 398.5 µW both ways), 1.7 s per call.
2. **T1 ngspice version.** AnalogGym warns that conda's ngspice-41 is wrong for some DC sweeps, so 44.2 is built from source. On SourceForge it now sits under `old-releases/`.
3. **T1 topologies.** AnalogGym's `Qu_LEC_Pin_3` netlist is empty upstream, which leaves 16 amplifiers. In this sample:
   - `ldo_1` had no stable sizing (PM ≥ 30°) in 80 samples around its default, so index 11 fell to the next topology (DFCFC2 appears twice);
   - in amplifier problems the PM spec is ≥ 45°, because a reference must reach PM ≥ 45° (amp) or 30° (LDO).
4. **T3 verbs.** These are the owner's frame3d2 verb surface (2026-10-23): `SET_RADIUS`, `SET_MATERIAL`, `INSTALL_MEMBER`, `REMOVE_MEMBER`, `MOVE_JOINT`. The legacy observation's what-if hints (redundancy, deflection share, needed radius, joint sensitivities, "HOW CHANGES ACT") are not printed; `render` shows member forces, stresses, FOS and displacements only.
5. **T4 backend.** EngiBench HeatConduction2D runs dolfin-adjoint/FEniCS in `quay.io/dolfinadjoint/pyadjoint:master` (EngiBench `heatconduction2d/v0.py`). T4 is scikit-fem + scipy and shares neither code nor geometry with it. Beams2D (numpy/scipy/cvxopt SIMP) shares only scipy's sparse solver.
6. **T4 objective.** It is cost in USD, per the resolution ("judged on cost past feasibility"), with an added-mass budget as a constraint. Two calibrations keep the objective meaningful:
   - With mass as the objective, the better witness reached about 0.1 g: placement plus one thin graphite strip removed nearly everything.
   - Components may not sit on the cold-plate rail (the clamp zone), and the power is calibrated so that even a layout-optimised board without hardware misses its worst limit by 8–30 K.

   In the current sample, better reaches $0.13–43 against ordinary $4.7–93.
7. **Start mix.** T1 and T4 assign the start kind by index parity; T2 and T3 draw it at random. If a headroom start cannot be built, the problem falls back to a repair start (T1: 2 of 10).
8. **`prior_evals`.** Left empty by these generators. The ingest workstream fills them, with the count and selection rule fixed per family, from LOADBench, RAE2822, SLIC and AirfRANS on the same interface.
9. **Budget and thinking.** `budget_B` is 40 for every family. `think_budget_tokens` is 16384 (`common.DEFAULT_THINK_BUDGET`); the harness may override it.

## Reproduce

    ssh trace; cd /trace/home/wxu2/dopt/repo/solver_families
    sbatch -p cpuonly-debug --qos=cpuonly-debug-qos -c 8 --wrap "bash run_samples.sh T1 20 8 v1"
