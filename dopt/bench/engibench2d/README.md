# EngiBench Beams2D / HeatConduction2D — held-out evaluation path

Spec: `analysis/scope_20261202/spec_v1.md` §1 (split i, primary), §3 (DesignEnv), §8; resolution `r2_resolution.md` §4(a).
These two simulators are evaluation only. No training row, backend or dataset row of either may enter training.

## 1. Pins

| item | pin | why |
|---|---|---|
| EngiBench | commit `0a028c03d02b266cb4394968c386e45781f4605b` (reports 0.2.0) | EngiOpt's CI force-installs exactly this commit (`.github/workflows/lint.yaml:51`): its committed eval specs are frozen against it. The newest release, v0.3.0 (2026-11-25), renamed HeatConduction2D's `volume` condition to `volfrac` and moved it to `heat_conduction_2d_v1` (commit 27055ae), so the leaderboard spec `heatconduction2d/v2` does not resolve under v0.3.0. |
| EngiOpt | commit `9cc4bfa23f926327b96b3269a59dd4399788cff8` (2026-11-25) | holds the frozen specs, the metric suite and the leaderboard code |
| Eval spec | `beams2d/v2` (digest `f65e2c02551e7e08`), `heatconduction2d/v2` (digest `40030d1b2482e003`) | n = 50 test conditions, `condition_seed` 1, drawn with replacement; `volfrac_tol` 0.01 |
| Datasets | `IDEALLab/beams_2d_50_100_v0` @ `ccb64d4f09cf66a5ed9ba2081438d695b9e2438d`; `IDEALLab/heat_conduction_2d_v0` @ `9f07c1e70d244f783e34a71c96db621173871dc1` (CC BY-NC-SA 4.0) | revisions pinned inside the specs |
| HeatConduction2D solver | `quay.io/dolfinadjoint/pyadjoint:master`, pulled as a SIF (sha256 in `images/pyadjoint_master.sif.sha256`) | EngiBench runs FEniCS/dolfin-adjoint in this container |

Simulation code (`beams2d/backend.py`, the `heatconduction2d/templates/`) is identical between the pin and EngiBench HEAD c41f1c1 (2026-12-01); the differences are condition names, dataset ids, optimisation-history fields and container plumbing.

## 2. Where it lives (trace)

Trace home (`/trace/home/wxu2`) is at its 25 GB quota, shared with the other dopt sessions, so everything sits on scratch, with symlinks from `/trace/home/wxu2/dopt/bench/`.

| what | path |
|---|---|
| install script (ran it) | `/trace/scratch/biosimmlab/wxu2/dopt_bench/scripts/install_engibench.sh` (copy: `install.sh` here) |
| env (Python 3.10.9 from `anaconda3/2023.03-1`; the `python/3.11.2` module lacks `_ctypes`) | `/trace/scratch/biosimmlab/wxu2/dopt_bench/envs/engibench_py310` |
| SIF | `/trace/scratch/biosimmlab/wxu2/dopt_bench/images/pyadjoint_master.sif` |
| adapter code | `/trace/scratch/biosimmlab/wxu2/dopt_bench/code/dopt/bench/engibench2d/` (`PYTHONPATH=.../code`) |
| problem records | `/trace/scratch/biosimmlab/wxu2/dopt_bench/data/engibench/engibench_{beams2d,heatconduction2d}_v2.jsonl` |
| reference designs (scoring only) | `.../data/engibench/*_reference_designs_PRIVATE.npz` |
| sample run | `/trace/scratch/biosimmlab/wxu2/dopt_bench/scripts/engibench_sample.sh` (copy: `sample.sh` here) → `.../runs/engibench/` (`check_beams2d.txt`, `check_heatconduction2d_quiet.txt`, `official_design0_*.json`) |

## 3. DesignEnv adapter (`env.py`)

Interface: spec §3 (`load`, `grammar`, `apply`, `solve`, `render`, `key`). `Result` and `VerbSpec` are defined locally with the spec's field names until `dopt.env` lands (families workstream).

- **One counted call = one `solve` = one EngiBench `simulate`.** `apply` never touches the solver. Beams2D: one Q4 plane-stress FE solve (cvxopt CHOLMOD). HeatConduction2D: one FEniCS P1 solve in the dolfin-adjoint container.
- **Feasibility** is EngiOpt's own rule (`EvaluationContext.is_infeasible`): EngiBench `check_constraints` passes and |mean − volume target| < 0.01. The volume fraction is reported as a constraint with value, target and margin.
- **Native printout** (`render`): objective, volume fraction with target and margin, solver failure if any, feasible yes/no, and the design itself as a digit map (one digit per s×s block = floor(10·mean); Beams2D s = 2 → 50×25, HeatConduction2D s = 3 → 34×34). Nothing else: no sensitivities, no displacement or temperature fields, no hints.
- **Brief** (`brief()`): domain, supports/boundaries, load or source, material law, objective, constraint and the case conditions, all as EngiBench defines them.
- **Grammar** (region edits on the density field; coordinates x right, y up, origin bottom-left, in each simulator's units — Beams2D element widths 0..100 × 0..50, HeatConduction2D the unit square):

| Beams2D | HeatConduction2D | effect |
|---|---|---|
| `SET_RECT(x0,y0,x1,y1,rho)` | `SET_RECT(x0,y0,x1,y1,a)` | set every element/node in the rectangle |
| `SET_DISK(cx,cy,r,rho)` | `SET_DISK(cx,cy,r,a)` | same for a disk |
| `ADD_MEMBER(x0,y0,x1,y1,width,rho=1)` | `ADD_CHANNEL(x0,y0,x1,y1,width,a=1)` | straight member / conductive channel; value 0 cuts a slot |
| `SCALE_RECT(x0,y0,x1,y1,factor)` | same | multiply values in the rectangle, clip to [0,1] |
| `FILTER(radius)` | same | cone density filter over the whole field (radius 1–10 elements / 0.01–0.1) |
| `THRESHOLD(t)` | same | solid/void at threshold t |
| `MATCH_VOLUME([v])` | same | one uniform offset (bisection) so the mean equals v (default: the target) |

  `BUNDLE[A; B; ...]` is applied or refused whole; a refusal lists each element's state. Refusals: unknown verb, wrong arity, non-finite or out-of-range argument, point outside the domain, a region containing no element/node.
- **key**: sha1 over family, shape, the float64 field (rounded to 1e-12), the conditions and the EngiBench pin — for exact-match archive answers.
- HeatConduction2D runs its container from a work folder holding a `pyadjoint_master.sif` link (`workdir`, `sif_path`). `CONTAINER_RUNTIME=apptainer` is set before EngiBench is imported, since trace's Podman would otherwise be picked. `CONTAINER_RUNTIME=enroot` switches to an enroot runner for Orchard GPU nodes (`use_enroot_runtime`, not yet exercised there).

## 4. Problem records (`problems.py`)

One record per spec draw (50 per simulator, spec §2 schema), `split = heldout_sim`, `group_id` = family.
- **Instances** = EngiOpt's frozen test conditions (`Evaluator.for_problem(pid, spec=pid/v2).resolved`, digest-checked), so every number is comparable with EngiOpt's metric definitions. Draws repeat conditions where the spec does (sampling with replacement); records keep the spec's 50 draws.
- **design0** = the uniform field at the volume target, which is the start EngiBench's own `optimize()` uses (feasible, with headroom).
- **reading0** = the counted solve of design0, precomputed.
- **prior_evals** = [] (no shared prior evaluations: EngiBench training rows are held out from our side entirely).
- **witnesses_private**: `better` = the dataset-optimal design for that condition simulated at the pin (exactly EngiOpt's `reference_optimum`, the baseline of iog/cog/fog); `ordinary` = design0's objective. Reference designs stay in the PRIVATE npz.
- `budget_B` and `think_budget_tokens` are left to the coordinator / harness (CLI flags `--budget`, `--think`).

Built on trace (job 774307, 2026-12-02; Beams2D 90 unique solves in 26 s, HeatConduction2D 58 unique solves in 84 s with 8 workers):

| | draws | distinct conditions (= distinct test rows) | reference feasible (EngiOpt rule) | ordinary / better, median (range) | re-simulated reference vs dataset objective column |
|---|---|---|---|---|---|
| Beams2D | 50 | 45 | 50 / 50 | 18.8 (7.1–114.7) | within 0.04 % |
| HeatConduction2D | 50 | 29 | 48 / 50 | 9.4 (3.2–28.2) | 0.92–1.08 × for `length` ≥ 0.4; 1.7–6.7 × for `length` ≤ 0.35 (rows test[1,2,3,4,25,29]) |

- HeatConduction2D draws 17 and 23 (test[21], volume 0.495) have a reference design whose maximum is 1.0000000000000002, outside the design space, so EngiOpt's own rule marks the reference infeasible. Its objective is still the `better` level for those draws, flagged `feasible: false` in the record.
- For small insulated-window lengths the dataset's stored objective is 1.7–6.7 × the objective the pinned solver gives the same design. The dataset optima were therefore not produced by this exact simulator configuration for those rows. EngiOpt's gaps use the re-simulated value (as do our witnesses), so the official numbers stay internally consistent, but on those rows the reference design need not be optimal for the solver it is scored with.

## 5. Official scores

EngiOpt's spec v2 metric suite (`engiopt/evaluation/metrics/builtin.py`, aggregation = mean over the 50 draws):
- `viol` — share of returned designs that are infeasible (rule in §3);
- `iog` — objective(returned design) − objective(reference optimum), before any re-optimisation;
- `cog` — gap summed over EngiBench's own optimiser run warm-started from the returned design; `fog` — gap at the end of that run;
- `gap_after_calls`, `calls_to_near_optimum`, `reaches_reference_rate` — the same warm-started run read at 1, 2, 5, 10 optimiser calls;
- distribution and retrieval columns: `mmd`, `coverage`, `vendi`, `dpp`, `per_condition_distance`, `cond_sens`, `train_distance`, `volume_error`; cost columns `generation_seconds`, `n_parameters`, `train_minutes`.

One sample of the official scorer (job 774307): the 50 design #0s (uniform fields) scored as if returned —

| | viol | iog | cog | fog | gap after 1 / 2 / 5 / 10 optimiser calls | calls_to_near_optimum | reaches_reference_rate | mmd | train_distance_ratio |
|---|---|---|---|---|---|---|---|---|---|
| Beams2D (all metrics) | 0.0 | 3003.3 | 7619.2 | 0.0107 | 3003.3 / 1309.2 / 371.2 / 131.1 | 18.2 | 0.10 | 0.558 | 8.69 |
| HeatConduction2D (simulator-free metrics only) | 0.0 | – | – | – | – | – | – | 0.340 | 1.45 |

The Beams2D row is also EngiBench's own optimiser warm-started from design #0, read at 1, 2, 5, 10 calls: the native comparator curve at equal calls for this start. The HeatConduction2D optimiser-backed columns were not run (50 container optimisations).

`official.py` scores any 50 returned designs (in draw order) through EngiOpt's own `Evaluator.context_for_designs` + `score_context(include_expensive=True)`, i.e. the code path that scores leaderboard models. For our optimiser the returned design per draw is the best feasible design at budget B (and at the 20-call prefix), and the anytime score S (spec §5) is reported next to these official columns. The cost of producing the design (counted solver calls, tokens, wall time) is reported with it, since EngiOpt's columns do not count solver calls spent before the design is returned.

## 6. Comparison / submission route

- **EngiOpt leaderboard** (`LEADERBOARD.md` at the pin): rows are pushed with `python -m engiopt.evaluate ... --push-to IDEALLab/engiopt-leaderboard` (a Hugging Face dataset repo), which **needs write access to that repo**. A no-access route (a pending manifest opened as a Hugging Face Community PR) is tracked in [IDEALLab/EngiOpt#78](https://github.com/IDEALLab/EngiOpt/issues/78) — open, last updated 2026-09-16. Rows land `verified=false` and are ranked only after a runner (`ideallab-ci`, run by hand) re-fetches the checkpoint from the Hub at the recorded revision, rebuilds it through a **registered generator adapter** and re-scores it; every entry needs seeds 1, 2, 3.
- The board ranks one-shot conditional generators; our method is an optimiser that spends counted solver calls, which no registered adapter can rebuild or re-run. So the result is a **labelled published comparison**: pinned versions (this file), the 50 conditions per spec, returned layouts, physical objectives, feasibility, full call traces, matched baseline curves (EngiBench's own optimiser at equal calls; the comparators of spec §6), and the official columns from `official.py`.
- On 2026-12-02 the Hub API returned 401 for `IDEALLab/engiopt-leaderboard` to an anonymous request (private or not yet created), and the GitHub repo of that name is not public, so the current board could not be read.

## 7. Base-model run (pending a GPU slot)

Orchard has no network path to trace (checked: Orchard login → trace:22 fails; trace cannot resolve Orchard), so the episode loop runs on the CPUs of the Orchard GPU allocation next to vLLM (spec §9 allows solver calls there). Beams2D needs only the env. HeatConduction2D needs the dolfin-adjoint image on Orchard via enroot (`enroot import docker://quay.io#dolfinadjoint/pyadjoint:master`, `enroot create -n pyadjoint_master ...`, then `CONTAINER_RUNTIME=enroot`).
