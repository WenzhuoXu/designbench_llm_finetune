# SLIC analog circuit sizing (arXiv 2611.13452): evaluation path on trace

Status 2026-12-02. "Verified" = run or read on trace in this session; anything else is labelled.

## 1. Installed evaluator

| item | value (verified) |
|---|---|
| code | `slic-agent` commit `6f266231252c6462d7785a879ed1b728b3edd900` (2026-12-01), Apache-2.0 |
| data | HF `slic-agent/slic-data` revision `55645752eee51f059a71dc3c248608814dc428ac` (lastModified 2026-12-01), 17 MB; all files pass the release's `SHA256SUMS` |
| env | conda-forge Python 3.12.14, pip 26.2.1, **ngspice-41** (as `environment.yml`); 187 of the 225 pins of `requirements.txt` + torch 2.10.0+cpu / torchvision 0.25.0 / torchaudio 2.10.0 (CPU index), repo installed editable; 2.8 GB |
| PTM cards | 22nm_bulk_v2, 32nm_HP, 45nm_HP, 90nm_bulk, 130nm_bulk copied into `circuit/dataset/` (as `slic data --cards`); the release's `65nm_bulk.scs` is byte-identical to the repo's |
| `pip check` | 2 lines: xgrammar wants apache-tvm-ffi and triton (both CUDA-side, left out on purpose) |

Paths. Trace home is at its 25 GB quota, so everything lives on scratch; the documented home paths are symlinks:

| documented path | real location |
|---|---|
| `/trace/home/wxu2/dopt/bench/repo/slic-agent` | `/trace/scratch/biosimmlab/wxu2/dopt_bench/repo/slic-agent` |
| `/trace/home/wxu2/dopt/bench/envs/slic` | `/trace/scratch/biosimmlab/wxu2/dopt_bench/envs/slic` (`MANIFEST.txt`, `freeze.cpu.txt`, `pip-check.txt`, `requirements-cpu.txt`) |
| `/trace/home/wxu2/dopt/bench/data/slic` | `/trace/scratch/biosimmlab/wxu2/dopt_bench/data/slic` (`REVISION`, `MANIFEST.cohorts.txt`); `repo/slic-agent/data` links here |
| `/trace/home/wxu2/dopt/bench/runs/slic` | `/trace/scratch/biosimmlab/wxu2/dopt_bench/runs/slic` |
| `/trace/home/wxu2/dopt/bench/scripts/install_slic.sh` | `/trace/scratch/biosimmlab/wxu2/dopt_bench/scripts/slic/install.sh` (all files of this folder are there) |
| paper TeX source (read for section 3) | `/trace/scratch/biosimmlab/wxu2/dopt_bench/data/slic_paper/` |

Activate: `export PATH=/trace/scratch/biosimmlab/wxu2/dopt_bench/envs/slic/bin:$PATH; unset PYTHONPATH PYTHONHOME` (`slic`, `ngspice`, `python` are there).

`install.sh` (this folder; md5 `d48fdc00600e5cc8302fb2a198ae721c`) is the script that ran: trace job 774296 (cpuonly-debug, 11 min,
log `/trace/scratch/biosimmlab/wxu2/dopt_bench/logs/slic_install-774296.out`). It is re-runnable and parameterised:

```bash
bash install.sh --profile cpu                        # trace (what ran)
SLIC_STORE=/some/dir BENCH_ROOT=/some/dir bash install.sh --profile gpu [--hopper]   # GPU allocation elsewhere
```

`--profile gpu` is exactly `environment.yml` (`pip install -r requirements.txt` with deps, then `pip install -e .`; `--hopper` adds
`requirements-hopper.txt`, triton 3.7.1). It was **not run** (trace has no GPUs). What was checked: PyPI still serves vllm 0.19.1 and
torch 2.10.0, and both pinned GitHub wheel URLs (flash-attn 2.8.1, causal-conv1d 1.7.0; cu12/torch2.10/cp312) return HTTP 200.
It needs a conda on PATH (or `CONDA_MODULE`) and internet to github, conda-forge, PyPI, download.pytorch.org and huggingface.co.

## 2. One sample through the released evaluation code

Scripts: `run_one_sample.sh` (job 774314) and `run_one_turn.sh` (job 774325); outputs under `runs/slic/one_sample/`.

**`slic check`** (the repo's install check; resets the CircuitOp env on `standard/test_iid` row 0 = one ngspice simulation):
`8 PASS / 2 WARN / 0 FAIL`; WARN = vllm not importable and no CUDA device (both expected on the CPU profile).
`[PASS] simulation: Fully_differential_folded_cascode_LG_nmos_l1_biasn_biasp_LV (..._f3db_eval_iid__00000) at 65nm: gain 49.35 dB, power 2290.01 uW`.

**`one_sample.py`** builds the episode exactly as `slic solve`/`slic eval` do (`web_ui.streaming_inference.episode_config`, i.e.
`env_evaluation.yaml` + `scripts/eval/run_eval.sh` overrides; `CircuitopWorker` behind `CircuitopEnvironmentManager`), resets on one
task (the evaluator's own start simulation) and scores with the evaluator's function `verl.trainer.main_env_eval._compute_core_success_from_step_info`.

| task | goal | start state re-simulated (stored in row) | four-spec success |
|---|---|---|---|
| `standard/test_iid` row 0, 65 nm, `Fully_differential_folded_cascode_LG_nmos_l1_biasn_biasp_LV__f3db_eval_iid__00000` | gain ≥ 61.7 dB, power ≤ 85.2 µW, BW ≥ 43.1 kHz, 30° ≤ PM ≤ 90°, 5 % tolerance each | gain 49.35 dB, power 2290.0 µW, BW 11.93 kHz (f3db), flatness 0.0 dB, PM −66.83° (identical to the stored values to 8 digits) | false (perf score 0.169) |
| `nodes/test_ood_22nm` row 0, 22 nm card, `Fully_differential_current_mirror_LG_nmos__f3db_eval_ood__00000` | gain ≥ 25.4 dB, power ≤ 100.4 µW, BW ≥ 167 kHz, PM 30–90° | gain 52.0 dB, power 13.06 µW, BW 45.2 kHz, PM −75.13° (identical to stored) | false (perf score 0.571) |

**One turn** (`run_one_turn.sh`): a hand-written reply (`turn1_response_iid0.txt`, not a model output) with three `<action>` edits in one
response went through the projection and `env.step`: valid, gain 46.81 dB, power 1222.6 µW, BW 18.0 kHz, PM −75.94°, not successful,
`done=false`. An `NGSPICE_BIN` wrapper logged exactly **one ngspice call for the reset and one for the turn**, so a multi-edit turn
is one simulator call. The first-turn prompt (system 4,662 chars + user 7,239 chars) is in `runs/slic/one_sample/standard_iid_0/turn1_messages.json`.

## 3. Cohorts and the 8-turn Pass@1

### Release (row counts verified from the parquet files; topology counts from `extra_info.env_kwargs.topology`, `cohorts.py`)

| cohort | file | rows | topologies × tasks | simple / complex rows | valid / invalid starts |
|---|---|---:|---|---|---|
| IID | `standard/test_iid.parquet` | **832** | 34: 33 × 24 + `single_ended_telescopic_pmos_LG_pmos_biasn_LV` × 40 | 384 / 448 (16 / 18 topologies) | 592 / 240 |
| OOD (held-out topologies) | `standard/test_ood.parquet` | **280** | 7 × 40 | 80 / 200 (2 / 5) | 196 / 84 |
| node OOD, 22/32/45/90/130 nm | `nodes/test_ood_<node>.parquet` | 280 each | 7 × 40; task ids = `standard/test_ood` | 80 / 200 | 196 / 84 |
| node ID, 22/32/45/90/130 nm | `nodes/validation_<node>.parquet` | 408 each | 34 × 12; task ids = `standard/validation` (a subset of `test_iid`) | 192 / 216 | 291 / 117 |
| (training-time validation) | `standard/validation.parquet` | 408 | 34 × 12 | | |
| (train pool) | `standard/train.parquet` | 6,442 | 34 topologies, 186–190 each | | |
| not in paper | `hard/test_iid`, `hard/test_ood` | 436 / 280 | 33 × 12 + 1 × 40 / 7 × 40 | | |
| not in paper | `diverse_goal/test_iid`, `test_ood` | 2,040 / 560 | 34 × 60 / 7 × 80 | | |

Held-out topologies (release): `Fully_differential_current_mirror_LG_nmos`, `common_gate_amplifier_with_current_source_load`,
`common_source_with_pmos_cascode_current_source_load`, `single_ended_cascode_current_mirror_LG_nmos_l1_biasn_LV`,
`single_ended_telescopic_cascode_LG_nmos_l1_biasn_biasp_LV`, `single_ended_telescopic_cascode_pmos_LG_nmos_l1_biasn_biasp_LV`,
`single_ended_two_stage_LG_nmos`. Train and test_iid share the same 34 topologies; no held-out topology appears in train.
The 65 nm point of the node sweep is `standard/test_ood` (OOD) and `standard/validation` (ID) (`configs/eval/node_*.yaml` notes).
All parquet files together hold 19,172 rows; without `diverse_goal` (added to the repo 2026-11-30) they hold 16,572, the figure in the project notes.
There is no `ngspice-ready/` folder in this dataset revision (top level: standard, hard, diverse_goal, nodes, ptm-cards, topologies, topologies.csv).

### Paper (TeX source, `appendix/implementation_details.tex` Table "standard_hard_stats", main text Sec. 4.1, Tables 1–2)

| | paper | release |
|---|---|---|
| topologies ID / held-out | 35 / 6 | 34 / 7 |
| ID test | **840** = 16 simple (384) + 19 complex (456), 71.0 % valid starts | **832** = 16 simple (384) + 18 complex (448), 71.2 % valid |
| OOD test | **240** = 2 simple (80) + 4 complex (160), 70.0 % valid | **280** = 2 simple (80) + 5 complex (200), 70.0 % valid |
| train | 6,632 | 6,442 |
| hard ID / OOD | 420 / 240 | 436 / 280 |
| node transfer | Fig. 2: a 420-task subset of the 840 ID tasks + the 240 OOD tasks, PTM 22–130 nm, TSMC 65 nm | `nodes/validation_<node>` (408) + `nodes/test_ood_<node>` (280) |

The paper's held-out abbreviations (appendix): CG-CSL, SE-2S, CS-PCSL, "SE-TP, single-ended telescopic PMOS amplifier", SE-CCM, FD-CM.
Which topology changed sides is **not determined**: both "SE-TP (`single_ended_telescopic_pmos_LG_pmos_biasn_LV`, which keeps 40 tasks)
moved to ID and two telescopic-cascode topologies moved to OOD" and "one ID topology moved to OOD and the telescopic one grew from 24 to 40"
give exactly 832 / 280.
The release says the numbers are not comparable: the dataset card and `standard/README.md` state that the paper used an earlier version
"that contained errors in some circuits and in the measurement"; `docs/REPRODUCE.md` says the authors only spot-checked similarity.

### What "8-turn Pass@1" is in the code (`scripts/eval/run_eval.sh`, `verl/trainer/main_env_eval.py`, `circuitop/env.py`; read)

- **Turn**: one model response = one `env.step`. All `<action>` edits in the response are applied in sequence, then **one** simulation
  (verified above). A turn rejected before simulation (format/projection error, geometry-bounds error) still counts as a turn (`self.t += 1`)
  but makes no simulator call; the reset adds one start simulation per episode (not a turn). Budget `env.max_steps=8`.
- **Stop**: preset `sparse_constraint_done_4spec_hint` ends the episode at the first state meeting the goal; otherwise at turn 8.
- **Pass**: `check_core_success` on the final step: gain ≥ min·0.95, power ≤ max·1.05, BW ≥ min·0.95, PM in [min·0.95, max·1.05],
  with the domain-validity gates (positive gain, in-band peaking ≤ 6 dB).
- **Samples**: `rollout.n=3` per task, T = 0.7, top-p 0.9, top-k −1, max 2,048 response tokens per turn, prompt cap 13,072 (middle
  truncation), `history_length=1`, `env.seed=42` (eval envs `seed+1000`). Pass@k is the unbiased estimator 1 − C(n−c,k)/C(n,k) per task,
  averaged over tasks (`success_pass@1`, `success_pass@3` in `results.json`); with n = 3, Pass@1 = mean success of the 3 samples.
  The "± std over three evaluation runs" of the paper / model card = the std over the 3 sample indices (`tools/analysis/passk_turns`).
- **"S"**: no metric named S exists in the paper's Metrics paragraph (Sec. 4.1, read in full: four-spec Pass@k at turn budget T) nor in
  the evaluator's outputs (`success_rate`, `performance_success_rate`, `any_turn_success_rate`, `success_pass@k`, per-topology and
  per-complexity breakdowns, `perf_score_post` per episode). The paper's success-conditional score (unsuccessful < 1, successful in
  [1, 1.5] with a slack bonus) is a training reward. What S denotes has to come from the project's resolution.
- TuRBO (context only): Tables 1–2 captions, "Bayesian Optimization uses 96 and 192 simulator calls per topology to match SLIC's total
  simulation budget" (turn 4 / turn 8 columns). No TuRBO code or settings in the release.
- Teacher data: SFT corpus = 1,568 DeepSeek-V4.1-Flash episodes (paper I.1); not released (HF org holds only `slic-data` and `slic-models`;
  `docs/REPRODUCE.md`: the SFT checkpoint is not released either).

## 4. Endpoint profile for Qwen3.8-27B (thinking on)

**The official evaluator cannot use an endpoint.** `slic eval` runs `verl.trainer.main_env_eval`, which loads the checkpoint into an
in-process engine (`rollout.name` ∈ {hf, vllm, sglang, sglang_async}, `verl/workers/fsdp_workers.py`); the SLIC-Random model card says
"stop the server: evaluation loads the model itself". The only endpoint clients are `slic solve` (one episode, streamed) and `slic serve`
(browser UI), provider `local` = any OpenAI-compatible server.

Files (repo formats; copies on trace under `scripts/slic/configs/`):
- `configs/eval/qwen3.8_27b_{standard_iid,standard_ood,node_ood,node_validation}.yaml` (format of `configs/eval/*.yaml`): official protocol
  values unchanged; `model_path: ${QWEN38_27B_PATH}`, `output_dir: ${SLIC_RUNS}/...`; infrastructure keys `tensor_parallel: 4` +
  `trainer.n_gpus_per_node=4` (a guess for 27B bf16, **not run**). `slic eval --dry-run` resolves all 12 cohort commands (job 774314).
- `configs/solve/qwen3.8_27b_endpoint.yaml` (format of `configs/solve/example.yaml`): `provider: local`, `base_url: http://HOST:PORT/v1`,
  `name: Qwen3.8-27B`, protocol sampling (0.7 / 0.9 / 2,048). Not run against a server (none started).

Official 8-turn Pass@1, per cohort, inside a GPU allocation after `install.sh --profile gpu` (`CFG` = this folder's `configs`):

```bash
export PATH=$SLIC_STORE/envs/slic/bin:$PATH QWEN38_27B_PATH=<HF dir of Qwen3.8-27B> SLIC_RUNS=<runs dir>
unset PYTHONPATH CIRCUITOP_DISABLE_THINKING
cd $SLIC_STORE/repo/slic-agent
slic eval --config $CFG/eval/qwen3.8_27b_standard_iid.yaml          # IID, 832
slic eval --config $CFG/eval/qwen3.8_27b_standard_ood.yaml          # OOD, 280 (= the 65 nm node-OOD point)
slic eval --config $CFG/eval/qwen3.8_27b_standard_iid.yaml --tasks data/standard/validation.parquet --set batch_size=204 \
    --set run_tag=qwen3.8_27b_think_validation_65nm --set output_dir=$SLIC_RUNS/qwen3.8_27b_think_validation_65nm   # 65 nm node-ID point
for n in 22nm 32nm 45nm 90nm 130nm; do
  slic eval --config $CFG/eval/qwen3.8_27b_node_ood.yaml --tasks data/nodes/test_ood_$n.parquet --set tech_node=$n \
      --set run_tag=qwen3.8_27b_think_test_ood_$n --set output_dir=$SLIC_RUNS/qwen3.8_27b_think_test_ood_$n
  slic eval --config $CFG/eval/qwen3.8_27b_node_validation.yaml --tasks data/nodes/validation_$n.parquet --set tech_node=$n \
      --set run_tag=qwen3.8_27b_think_validation_$n --set output_dir=$SLIC_RUNS/qwen3.8_27b_think_validation_$n
done
python -m tools.analysis.eval_ci --rollout-dir $SLIC_RUNS/<run>/rollouts --rollouts-per-problem 3 --max-turn 8   # CI per cohort
```

Endpoint route (one episode per call, not the official aggregation): `slic solve --config $CFG/solve/qwen3.8_27b_endpoint.yaml --index <i> --jsonl <file>`.

How the loop treats thinking (read in `rollout_loop.py`, `env_manager.py`, `projection.py`, `streaming_inference.py`):
- Prompt per turn: system = fixed header + circuit XML; user = goal, hint, current observation, last 1 step (`history_length=1`), action
  space, format instructions. Earlier thinking is never fed back.
- In-process (official): `tokenizer.apply_chat_template(add_generation_prompt=True)` with the template defaults (thinking on unless
  `CIRCUITOP_DISABLE_THINKING=1`, which passes `enable_thinking=False`); no `reasoning_effort` is passed. The generated text, think block
  included, goes to the projection.
- Projection (`require_think_tags=true`): the reply must contain `<think>` and `</think>`, `<action>` only after `</think>`, think text
  essentially ASCII English (> 25 or > 2 % non-allowlisted non-ASCII characters = invalid). `think_prefilled=true` only prepends `<think>`
  when the reply lacks it, so it is safe whether or not the Qwen3.8 template prefills the tag (not checked for Qwen3.8).
- **Response cap 2,048 tokens per turn covers thinking + actions.** A reply cut before `</think>` is an invalid turn (no simulation).
  Raising `max_response_length` is a protocol change and breaks comparability with the release's numbers.
- Endpoint route: `slic solve` reads only `delta.content`. The shared dopt endpoint (`dopt/bench/endpoints/serve_qwen38_vllm.sh`) uses
  `--reasoning-parser qwen3`, which moves the think block out of `content`, so every SLIC turn would fail the tag check; SLIC needs its own
  server without a reasoning parser. That script also uses `--generation-config auto` (model top-k 20); `slic solve` sends no top-k, so
  `--generation-config vllm` is needed to match the evaluator's top-k −1. Both flags are written into the solve profile's header.

## 5. Comparison route

No leaderboard or submission process exists: none in the repo README/docs, the dataset and model cards, the project page
(slic-agent.github.io, which shows the paper's fixed comparison table), or the HF org (no Spaces). Results are a **published comparison**.
A comparable report must state:
- cohort: release file + dataset revision (`55645752…`) and row count (832 IID / 280 OOD / node files 408 + 280), code commit `6f26623`;
- budget: 8 turns (`max_steps=8`), one simulation per turn, episode stops at first success;
- pass definition: four-spec `core_success` at 5 % tolerance with validity gates, preset `sparse_constraint_done_4spec_hint`;
- sampling: n = 3 samples per task, T = 0.7, top-p 0.9, top-k −1, 2,048 response tokens per turn, `history_length=1`, `env.seed=42`;
  Pass@1 (unbiased, = mean of 3) ± std over sample indices, Pass@3; simulator ngspice-41 with the PTM card of the node.

Reference numbers on matching cohorts and budget exist only in the model card of SLIC-Random (Qwen3.5-4B), release data:
`standard/test_iid` 832: Pass@1 89.5 ± 0.4, Pass@3 95.1; `standard/test_ood` 280: 76.1 ± 0.9, 82.9 (also diverse_goal and hard).
The paper's tables (840 / 240, e.g. SLIC-Random 87.1 / 70.6, GPT-6-Astra 90.6 / 86.2, TuRBO 61.6 / 31.8 at turn 8) are on the earlier
data version and are context only. Spectre / TSMC 65 nm is out of reach (licences).

## 6. Open issues

1. GPU profile and the official run are untested: whether vLLM 0.19.1 / transformers 5.16.1 (the release pins) load Qwen3.8-27B
   (architecture `qwen3_5`, the class of the release's Qwen3.5-4B per `configs/model/qwen38_27b.yaml`) and whether TP 4 on 4 GPUs fits the
   colocated FSDP copy + vLLM engine. The shared endpoint uses vLLM 0.29.0, a newer stack than the release's pins.
2. Thinking at the template default (`xhigh` per `dopt/bench/endpoints/README.md`) against a 2,048-token per-turn cap: expect truncated
   think blocks to become invalid turns under the official protocol.
3. Where to run: trace has no GPUs; Orchard and trace have no network path (endpoints README). The official route needs this install
   reproduced on the GPU cluster (`install.sh --profile gpu`, conda required there).
4. The paper-to-release topology move (section 3) is not identified.
5. "S" in the project resolution has no counterpart in the paper or evaluator. It is the project's own anytime score
   (`analysis/scope_20261202/spec_v1.md` §5, S = 0.7·(1/B)·Σ q_j + 0.3·q_B), computed by the project harness from each episode's
   per-turn trace in the rollouts (B = 8 turns here, feasibility = four-spec `core_success`), and reported next to the official Pass@1.
   Its levels past feasibility need a per-task witness pair, which the harness/score workstream defines (spec §2, §5).

## Files in this folder

`install.sh` (ran on trace), `run_one_sample.sh`, `run_one_turn.sh`, `one_sample.py`, `ngspice_logged.sh`, `turn1_response_iid0.txt`,
`cohorts.py` (cohort table), `configs/eval/*.yaml` and `configs/solve/qwen3.8_27b_endpoint.yaml` (profiles).
