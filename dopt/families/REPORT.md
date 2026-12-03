# Trained solver families T1–T4: build report (2026-12-02, samples v3)

All four families subclass the harness's `dopt.env.DesignEnv` through `dopt.families.common.FamilyEnv`:
- `load`, `grammar`, `apply` (via each family's `apply_edit`), `solve`, `render`, `key`;
- `describe`, `legal_edits`, `vector_space` / `to_vector` / `from_vector` for the reference optimisers.

The registry is `dopt.families` (`make_env`, `load_env(record)`, `make_problem(family, index)`). Family ids are `T1`–`T4`; the long names (`T1_analog`, ...) are aliases.

`apply` takes a parsed `Edit` or `Bundle` (`dopt.parse`, plain-text actions):
- it writes the given values exactly or refuses; nothing is clipped, snapped or normalised;
- a bundle is applied or refused as a whole, and the refusal names each element's state;
- `apply` never calls the solver;
- it refuses unknown verbs, wrong arity, out-of-range values and family-specific illegal states;
- a no-op edit is not refused: the design and its key stay the parent's, and the harness counts it as a free revisit.

The other methods:
- `solve` is the one counted call. It returns the harness `Result`: objective, `ConstraintValue`s (value, limit, margin), feasible, diagnostics with the native output, failure reason, and wall seconds. A solver error or timeout becomes a failure result; the call still counts.
- `key` is the sha256 of the problem's static spec plus the canonical design, so a no-op edit gives the parent's key. Solver version and settings are matched separately (spec §3).
- Records carry `reading0 = {"result": Result.to_json(), "text": render}` and `witnesses_private.{ordinary,better} = {"objective", "design", "feasible", "worst", "construction", "key"}`.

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
| 20 sample problems per family | `/trace/scratch/biosimmlab/wxu2/dopt/data/families/v3/{T1,T2,T3,T4}/problems.jsonl` (+ `calls.jsonl`, `summary.json`) |
| run script | `/trace/home/wxu2/dopt/repo/solver_families/run_samples.sh FAMILY N WORKERS TAG` (writes to scratch) |

The trace home quota (25 GB) hit "Disk quota exceeded" during the build. Envs and solver builds therefore live on `/trace/scratch/biosimmlab/wxu2/dopt` and are symlinked into `dopt/envs` and `dopt/data`.

## Sample problems (20 per family) and measured solve time

Per-call solve time is wall time of `env.solve()` on trace node trace123 (partition cpuonly-debug, 1 thread per call, 8 calls running in parallel on the node). Per problem it covers seven calls: design0, both witnesses, and the native edits (three single verbs and one bundle) applied to design0 through `apply()`. That is 140 calls per family; T4 has 131, because 9 sampled edits were refused (overlap, rail).

| family | solver | problems | starts (repair / headroom) | solve time per call: median / mean / p90 / max | generation per problem | legal edits at design0 | better vs ordinary witness |
|---|---|---|---|---|---|---|---|
| T1 amp + LDO | ngspice 44.2 + sky130 tt | 20 (17 amp, 3 LDO; 19 topology groups) | 12 / 8 | 1.75 / 1.86 / 1.96 / 4.61 s | 303 s | 29–123 | power or Iq −0.7 % to −78 % (median −24.6 %) |
| T2 airfoil | XFOIL 6.99 | 20 (4 groups) | 10 / 10 | 0.186 / 0.243 / 0.560 / 1.16 s | 73 s | 27–28 | L/D +9.1 % to +240 % (median +22.5 %) |
| T3 frame (heavy) | frame3d2 | 20 (16 groups: family × bays) | 11 / 9 | 0.28 / 0.30 / 0.45 / 0.58 ms | 0.9 s | 268–1143 | mass −3.8 % to −18.4 % (median −9.7 %) |
| T4 thermal | scikit-fem P1 (9–18 k nodes) | 20 (12 groups) | 10 / 10 | 0.051 / 0.049 / 0.058 / 0.064 s | 29 s | 100–150 | cost −22.7 % to −99.0 % (median −69.5 %) |

Across all 80 problems, both witnesses are feasible. Each "repair" design0 is infeasible and each "headroom" design0 is feasible.

`summary.json` per family is in `dopt/families/samples_v3/` (`samples_v1/` holds the pre-harness build).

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
8. **`prior_evals`.** Left empty by these generators. For the W1 T1 records, `dopt/scripts/fill_t1_records.py` fills them (see below).
9. **Budget and thinking.** `budget_B` is 40 for every family. `think_budget_tokens` is 8000 (`common.DEFAULT_THINK_BUDGET`); the harness may override it.

## Reproduce

    ssh trace; cd /trace/home/wxu2/dopt/repo/solver_families
    sbatch -p cpuonly-debug --qos=cpuonly-debug-qos -c 8 --wrap "bash run_samples.sh T1 20 8 v3"

## Problem set v4.1 (heldout better witnesses, T1 / T3 / T4)

Coordinator order 12-03: base Qwen3.8-27B beat the v4 `better` witness on almost every heldout problem, so q capped at 1. For v4.1, the heldout `better` of T1, T3 and T4 is the best feasible design known for the problem. Problem ids, design0, specs and the ordinary witness are as in v4, and train is unchanged. Code: `dopt/scripts/witness_v41.py` (collect, search, write, rescore).

**Known designs:**
- the v4 witnesses and design0;
- every design an episode recorded as feasible in the 30 base episodes (Orchard `v4_heldout_base`) and the 120 gate episodes (trace `runs/harness/v4/gates_<F>`).

All 1,691 (T1), 1,964 (T3) and 2,245 (T4) distinct designs were re-solved on trace. Every recorded objective was reproduced exactly, and no feasibility flipped.

**Searches.** Each search is seeded from the 3 best re-solved designs (all from base episodes) and uses every native verb. A second, longer run per family starts from those 3 seeds plus the first run's result.

| family | method | budget, run 1 | budget, run 2 |
|---|---|---|---|
| T1 | batched (1+4) ES on the parameter vector (subset log steps, full-vector steps, bias cuts) plus random single legal edits incl. MATCH | 2,160 ngspice calls (6× the old cap of 360) | 4,320 calls (12×) |
| T3 | iterated local search: the old member-wise search as local step; perturbations INSTALL_MEMBER, continuous MOVE_JOINT, SET_MATERIAL, radius scaling | 10× the old search's measured calls | 100× |
| T4 | iterated local search: per region the cheapest feasible of sheet removed, each material at least thickness, least SET_REGION_K (sheet kept or removed); perturbations SET_REGION_K to the maximum, PLACE / ROTATE / MOVE_SINK, the margin layout search | 5× the old search's measured calls | 20× |

The witness is the best of all of these. It is re-solved before it is written, and it records its provenance (search budget, seed episodes).

**Result.** On all 30 problems the new better comes from search and is below every episode design.

| family | v4.1 better / v4 better | base S_B v4 → v4.1 | gate S_B v4 → v4.1 (evo / greedy / phi_select / uniform) |
|---|---|---|---|
| T1 | 0.022–0.90 (median 0.18) | 0.848 → 0.719 | .339/.404/.357/.325 → .302/.355/.328/.305 |
| T3 | 0.63–0.87 | 0.922 → 0.772 | .253/.258/.251/.250 → .251/.253/.251/.250 |
| T4 | 0.004–0.083 | 0.952 → 0.928 | .257/.277/.250/.250 → .253/.266/.250/.250 |

T4 stays near 1 for a different reason than a weak witness:
- q is linear in cost between ordinary ($5.2–67) and better ($0.008–0.24);
- base ends at $0.01–6.2 (mean over 3 seeds). On 9 of 10 problems that is within 5 % of the span from better, and on 4 of them within 1 %.

Per-problem tables: `/trace/scratch/biosimmlab/wxu2/dopt/data/families/v4.1/report/REPORT.md`. The files are on trace and Orchard under `.../data/families/v4.1/<F>/` and on Drive under `gdrive:dopt_backup/trace/scratch/dopt/data/families/v4.1`.
