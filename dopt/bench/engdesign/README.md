# EngDesign-Open on trace

EngDesign ("Toward Engineering AGI: Benchmarking the Engineering Design Capabilities of LLMs",
arXiv 2509.16204, NeurIPS 2025 D&B, MIT licence). Repo `AGI4Engineering/EngDesign`, clone at
`/trace/home/wxu2/dopt/bench/repo/EngDesign`, HEAD `c8ec338cc5f846d792d93728b00c9448111139e5`
(2025-10-16). Everything below was run on trace CPU nodes (cpuonly-debug, node trace123) on
2026-12-02. No GPU job was submitted and no model server was started.

| item | status |
|---|---|
| Install | Apptainer image built from the repo's own Dockerfile recipe (`install.sh`), 2.2 min, 1.08 GB |
| Task count | 67 task folders in `EngDesign-Open/`, each with `LLM_prompt.txt`, `output_structure.py`, `evaluate.py` (101 in `tasks/`) |
| Official CLI end to end | `evaluation/evaluate_llm.py` + the Qwen/vLLM patch, all 67 tasks, k=1, fixed answers from a replay endpoint: 66/67 trial logs written, 64/67 scores identical to the scoring-only pass |
| Scoring-only, all 67 | 67/67 evaluators run on trace; 2,285 of 2,340 saved responses re-scored without error |
| Endpoint profile | `engdesign_qwen_vllm.patch` (OpenAI client + `base_url`, instructor `MD_JSON`, thinking on); needs no function calling or guided decoding |
| Leaderboard / submission | none found; comparison is against the paper's EngDesign-Open tables |

## Paths on trace

The 25 GB home is at quota, so everything except the clone lives on scratch; the home paths
are symlinks (`/trace/home/wxu2/dopt/bench/envs/engdesign`, `.../runs/engdesign`).

| what | path |
|---|---|
| image | `/trace/scratch/biosimmlab/wxu2/dopt_bench/envs/engdesign/engdesign.sif` |
| def file, pip manifest | `.../envs/engdesign/engdesign.def`, `.../envs/engdesign/manifest.txt` |
| scripts (= this folder) | `/trace/scratch/biosimmlab/wxu2/dopt_bench/envs/engdesign/scripts/` |
| scoring-only run | `/trace/scratch/biosimmlab/wxu2/dopt_bench/runs/engdesign/scoring_saved/out/` (`summary.json`, `by_model.json`, `results.jsonl`, `answers.json`, `rows/`, `task_logs/`) |
| official CLI + replay run | `/trace/scratch/biosimmlab/wxu2/dopt_bench/runs/engdesign/e2e_replay/` (`shards/`, `requests.jsonl`, `e2e_vs_scoring.json`, `metrics_Qwen3.8-27B.json`) |
| job logs | `/trace/scratch/biosimmlab/wxu2/dopt_bench/logs/engdesign_*` (install 774289, scoring 774349, e2e 774350) |

## 1. Install

`install.sh` writes `engdesign.def` (the Dockerfile translated line by line) and runs
`apptainer build --fakeroot` (apptainer 1.5.5, user namespaces) on a CPU node:

```bash
sbatch -p cpuonly-debug -c 8 --mem=32G -t 01:30:00 \
  /trace/scratch/biosimmlab/wxu2/dopt_bench/envs/engdesign/install.sh   # FORCE=1 rebuilds
```

Re-runnable: it skips the build when the image exists, then rewrites `manifest.txt`. Caches go
to `/trace/scratch/biosimmlab/wxu2/dopt_bench/cache/{apptainer,pip}`, the build sandbox to node-local `/tmp`.
On another cluster: copy `engdesign.sif`, or run `install.sh` with `SCR`/`ENV`/`REPO` set
(needs apptainer with fakeroot or root). Clusters without apptainer (Orchard: enroot + pyxis)
were not tried.

Image contents (from `manifest.txt` and `apptainer inspect`):

- base `cyberbotics/webots:R2023b-ubuntu22.04`, digest `sha256:3ed195249ecb12d887e8c1674aff8de36934d1bfcbc1d5e07b9c815567ad8159`
- Ubuntu 22.04.2, Python 3.10.12, Webots R2023b, Icarus Verilog 11.0, GNU Octave 6.4.0, `xvfb-run`
- the 14 pins of `docker_requirements.txt` exactly: anthropic 0.50.0, control 0.10.1,
  google-generativeai 0.8.5, instructor 1.7.9, matlab 0.1 (a PyPI placeholder, no MATLAB),
  matplotlib 3.10.1, numpy 2.2.4, openai 1.74.0, opencv-python 4.11.0.86, pydantic 2.11.3,
  scikit-image 0.25.2, scikit-learn 1.6.1, cvxopt 1.3.2, oct2py 5.8.0
- unpinned dependencies resolved on 2026-12-02 (e.g. scipy 1.15.3, httpx 0.29.0); the base
  image itself carries pandas 2.0.0, ipython, torch-tb-profiler

Differences from the Dockerfile route:

1. The repo is bind-mounted at `/app` at run time instead of `COPY . .` (the repo README also
   mounts it over `/app`); every run works on a fresh copy of the clone.
2. Transitive pip dependencies are whatever PyPI served on the build date (the Dockerfile pins
   only the 14 direct packages, so a 2025 docker build would differ the same way).
3. Runs as the user, not root: `--cleanenv`, `HOME` set to a per-run folder, and
   `/tmp/.X11-unix` pre-created on the host (non-root Xvfb will not create it).
4. `pip install --no-cache-dir` (no effect on the installed set).
5. Nothing was added beyond the Dockerfile: no evaluator needed a missing package.

Two quirks inside the official image: the XZ_03 Webots world was saved by Webots R2025a while
the image has R2023b (warning only; XZ_03/XZ_04 simulate), and Webots runs on Mesa software
rendering under Xvfb (~10 s per XZ_04 response).

## 2. Scripts run on trace

### 2a. Official entry point, end to end, fixed answers

`e2e_replay_job.sh` starts `replay_endpoint.py`, a stdlib OpenAI-compatible stub on
127.0.0.1 that answers each task's prompt with one fixed answer (the best re-scored saved
answer per task from 2b, written as a ```json block); no model is involved. It then runs
`run_open67.sh`, i.e. the patched official CLI on all 67 tasks exactly as for the real model
(`--model Qwen3.8-27B --base_url http://127.0.0.1:PORT/v1 --k 1`, 8 shards, images sent).

Result (job 774350, 2.3 min):

- 71 requests for 67 tasks; every request carried only `model`, `messages`,
  `chat_template_kwargs={"enable_thinking": true}` (no `tools`, no `response_format`, no sampling
  fields); messages were instructor's MD_JSON system prompt + the task prompt; the 11 image
  tasks sent 22 PNGs as `image_url` data URLs.
- 66/67 trial logs written in the official format (`<task>/logs/<task>_log_Qwen3.8-27B_0.jsonl`);
  64/67 scores identical to the scoring-only pass on the same answer.
- CY_03: same answer scored 68 here and 58 in 2b (the evaluator is not deterministic).
- JY_01 and XW_03: the fixed answer's JSON strings contain triple backticks; instructor's
  MD_JSON extraction (regex ```` ```(?:json)?\s*(.*?)\s*``` ````, non-greedy) cuts the JSON at
  the inner fence, the three attempts (1 + 2 re-asks, 3 requests each in `requests.jsonl`) all
  fail, and `query_llm` returns the string `"LLM API call failed: ..."`. JY_01's evaluator then
  logs passed=False, score=None; XW_03's evaluator raises `AttributeError: 'str' object has no
  attribute 'config'`, which kills that task's subprocess, so no log is written.

### 2b. Scoring-only pass over the repo's saved outputs, all 67 tasks

The repo has no scoring-only mode. `score_saved.py` (run by `score_saved_job.sh`, job 774349,
14.5 min with 8 parallel task processes) does the second half of `run_task_k_times` for every
saved log in `EngDesign-Open/<task>/logs/`: cwd = task folder, evaluator loaded with the
official `load_evaluator`, `output_structure.py` loaded with the same importlib code as the
official `load_output_structure`, response object rebuilt from the saved text (restricted eval:
no builtins, only the task's own classes, numpy, nan/inf), then
`passed, details, score, _ = evaluate_llm_response(obj)`. Each task folder is restored from the
clone before every response (see the XZ_03 finding below), and one evaluation is capped at
300 s.

Saved logs: 2,340 files, 12 model labels, two formats (2,058 Python-repr dicts, 272 JSON lines
with `response = str(pydantic object)`), 10 empty files.

| | count |
|---|---|
| tasks whose evaluator ran on at least one saved response | **67 / 67** |
| saved responses | 2,340 |
| not rebuildable | 50 = 10 empty files + 32 saved API-error strings + 7 saved responses that violate the current `output_structure.py` (AV_03 3, XZ_01 4) + 1 unparseable repr (XW_03) |
| evaluated | 2,290 |
| evaluator returned | 2,285 |
| evaluator raised | 5 = 4 XW_04 `SyntaxError` (model code with literal `\n` sequences, `exec`'d by the evaluator) + 1 XZ_03 300 s timeout |
| same verdict (score and pass flag) as saved | 2,210 / 2,285 |

`summary.json` and `by_model.json` were rebuilt with `--summarize_only` after the run to count a
pass flag of `1` as a pass (ZC_02/ZC_03 return `1`, not `True`); `rows/` are from job 774349.

Evaluator facts found on the way:

- **XZ_03 keeps state between responses.** `evaluate.py` rewrites
  `controllers/robot_controller/robot_controller.py` with each response's path (a regex
  replacement on the previous content). A response whose path points are strings
  (gemini_flash_0: `['[0, 0]', ...]`) leaves a controller with a `SyntaxError`; Webots then never
  quits and the official code has no timeout (`Popen.communicate()` without a limit). In an
  earlier pass without the restore, that response and the 4 XZ_03 responses after it all hit
  the 300 s cap, and the controller file on disk no longer compiled; that pass was stopped.
  In a k=3 run the trials share the folder, so a bad trial 0 hangs trials 1-2.
- **An evaluator that raises on a failed parse ends the task's remaining trials.** The official
  loop runs all k trials of a task in one subprocess and does not catch evaluator exceptions
  (seen for XW_03 in 2a).
- **Pass flags are not always booleans**: ZC_02/ZC_03 (octave) return `1`. `aggregate.py` and
  `score_saved.py` count non-zero numbers as a pass.
- **Re-scoring differs from the saved verdict** on these tasks (count of evaluated responses):
  CY_03 18/33 (non-deterministic, see 2a), NS_PA_SS_03 18/36 (saved 0, now 35 or 70), WJ_01
  20/30 (scores 1.7 to 23 points apart, pass flips both ways), XW_01 15/25 (saved 20, now 100),
  XW_04 1/30 (saved 40, now 100) plus the 4 `SyntaxError`s (3 of them saved as 100/pass),
  RK_01 and RK_02 1 each (score 80 both, pass flag True then, False now), HJ_01 1 (score None
  then, 0 now). The cause (evaluator edits after the logs were written, library versions) was
  not determined.

### Per-task table

Columns: saved logs / not rebuildable / evaluator returned / raised / same verdict as saved;
"CLI" = official CLI with a fixed answer (2a). "needs": tools beyond numpy/scipy/pydantic.

| task | img | needs | logs | n.r. | ok | raised | same | runs on trace | CLI | note |
|---|---|---|---|---|---|---|---|---|---|---|
| AB_01 | | | 36 | 0 | 36 | 0 | 36 | y | y | |
| AB_02 | 2 | cv2 | 30 | 3 | 27 | 0 | 27 | y | y | 3 saved API errors |
| AB_03 | 2 | cv2 | 30 | 0 | 30 | 0 | 30 | y | y | |
| AM_02 | | | 36 | 0 | 36 | 0 | 36 | y | y | 2.4 s/response |
| AM_03 | | | 36 | 0 | 36 | 0 | 36 | y | y | 3.5 s/response |
| AV_02 | | | 36 | 0 | 36 | 0 | 36 | y | y | |
| AV_03 | | | 36 | 3 | 33 | 0 | 33 | y | y | 3 saved responses lack field `order` |
| CY_03 | | runs model code | 36 | 3 | 33 | 0 | 15 | y | y (68 vs 58) | non-deterministic score; 3 saved API errors |
| DL_01 | 1 | | 30 | 0 | 30 | 0 | 30 | y | y | |
| DL_02 | 1 | | 30 | 0 | 30 | 0 | 30 | y | y | |
| HC_03 | | | 36 | 0 | 36 | 0 | 36 | y | y | |
| HJ_01 | | | 36 | 0 | 36 | 0 | 35 | y | y | 3.5 s/response |
| JY_01 | | | 36 | 0 | 36 | 0 | 36 | y | parse fail | answer contains ``` (MD_JSON) |
| JY_02 | | cv2, skimage | 36 | 0 | 36 | 0 | 36 | y | y | |
| JY_03 | | cv2, skimage | 36 | 4 | 32 | 0 | 32 | y | y | 4 saved API errors |
| KV_02 | 2 | | 30 | 0 | 30 | 0 | 30 | y | y | |
| KV_03 | 2 | | 30 | 0 | 30 | 0 | 30 | y | y | |
| libin2_01 | | | 36 | 0 | 36 | 0 | 36 | y | y | |
| libin2_02 | | | 36 | 0 | 36 | 0 | 36 | y | y | |
| libin2_03 | | | 36 | 0 | 36 | 0 | 36 | y | y | |
| LX_02 | | octave | 36 | 0 | 36 | 0 | 36 | y | y | |
| NS_PA_SS_02 | | iverilog | 36 | 0 | 36 | 0 | 36 | y | y | |
| NS_PA_SS_03 | | iverilog | 36 | 0 | 36 | 0 | 18 | y | y | saved 0, re-scored 35/70 |
| NS_PA_SS_04 | | iverilog | 36 | 0 | 36 | 0 | 36 | y | y | |
| NS_PA_SS_05 | | iverilog | 36 | 0 | 36 | 0 | 36 | y | y | |
| NS_PA_SS_06 | | iverilog | 36 | 1 | 35 | 0 | 35 | y | y | 1 empty log |
| NS_PA_SS_07 | | iverilog | 36 | 1 | 35 | 0 | 35 | y | y | 1 empty log |
| NS_PA_SS_08 | | iverilog | 36 | 0 | 36 | 0 | 36 | y | y | |
| NS_PA_SS_09 | | iverilog | 36 | 0 | 36 | 0 | 36 | y | y | |
| NS_PA_SS_10 | | iverilog | 36 | 0 | 36 | 0 | 36 | y | y | |
| RK_01 | | | 36 | 0 | 36 | 0 | 35 | y | y | 1 pass-flag change |
| RK_02 | | | 36 | 0 | 36 | 0 | 35 | y | y | 1 pass-flag change |
| RK_03 | | | 36 | 0 | 36 | 0 | 36 | y | y | |
| RK_04 | | | 36 | 0 | 36 | 0 | 36 | y | y | |
| RS_01 | | | 36 | 0 | 36 | 0 | 36 | y | y | 15 s/response |
| RS_02 | | | 36 | 0 | 36 | 0 | 36 | y | y | |
| RS_03 | | | 36 | 0 | 36 | 0 | 36 | y | y | |
| WJ_01 | 1 | cv2, runs model code | 30 | 0 | 30 | 0 | 10 | y | y | scores differ from saved |
| XG_08 | 8 | | 30 | 0 | 30 | 0 | 30 | y | y | |
| XG_13 | 1 | python-control | 30 | 0 | 30 | 0 | 30 | y | y | |
| XW_01 | | runs model code | 36 | 11 | 25 | 0 | 10 | y | y | saved 20, re-scored 100; 1 empty, 10 saved API errors |
| XW_02 | | runs model code | 36 | 6 | 30 | 0 | 30 | y | y | 6 saved API errors |
| XW_03 | | runs model code | 32 | 3 | 29 | 0 | 29 | y | no log | evaluator raises on a failed parse; 2 empty logs |
| XW_04 | | runs model code | 34 | 0 | 30 | 4 | 29 | y | y | 4 `SyntaxError` on literal `\n` code |
| XY_01 | | | 36 | 0 | 36 | 0 | 36 | y | y | |
| XY_03 | | | 36 | 1 | 35 | 0 | 35 | y | y | 1 empty log |
| XY_04 | | | 36 | 0 | 36 | 0 | 36 | y | y | |
| XY_05 | | | 36 | 0 | 36 | 0 | 36 | y | y | |
| XZ_01 | | | 36 | 4 | 32 | 0 | 32 | y | y | 4 saved responses put None in a float field |
| XZ_02 | | | 36 | 0 | 36 | 0 | 36 | y | y | |
| XZ_03 | | Webots | 36 | 0 | 35 | 1 | 35 | y | y | stateful controller file; 1 hang (string path) |
| XZ_04 | | Webots | 36 | 0 | 36 | 0 | 36 | y | y | 10 s/response |
| Yiqi_01 | 1 | | 30 | 0 | 30 | 0 | 30 | y | y | |
| Yiqi_02 | 1 | | 30 | 0 | 30 | 0 | 30 | y | y | |
| YJ_01 | | | 36 | 2 | 34 | 0 | 34 | y | y | 2 saved max_tokens failures |
| YJ_02 | | cvxopt | 36 | 1 | 35 | 0 | 35 | y | y | 1 empty log |
| YJ_03 | | cvxopt | 36 | 1 | 35 | 0 | 35 | y | y | 23 s/response; 1 empty log |
| Yuqi_01 | | | 36 | 4 | 32 | 0 | 32 | y | y | 4 saved API errors |
| YX_01 | | | 36 | 0 | 36 | 0 | 36 | y | y | |
| YX_02 | | | 36 | 0 | 36 | 0 | 36 | y | y | |
| YX_03 | | | 36 | 0 | 36 | 0 | 36 | y | y | |
| ZC_02 | | octave | 36 | 1 | 35 | 0 | 35 | y | y | pass flag `1`; 1 empty log |
| ZC_03 | | octave | 36 | 1 | 35 | 0 | 35 | y | y | pass flag `1`; 1 empty log |
| ZH_02 | | | 36 | 0 | 36 | 0 | 36 | y | y | |
| ZH_03 | | | 36 | 0 | 36 | 0 | 36 | y | y | |
| ZH_04 | | | 36 | 0 | 36 | 0 | 36 | y | y | |
| Ziheng_02 | | octave | 36 | 0 | 36 | 0 | 36 | y | y | |

No EngDesign-Open evaluator needs MATLAB, Cadence, network access or an LLM judge (the MATLAB
and LLM-judge lines in these `evaluate.py` files are commented out).

## 3. The official score

- **Unit**: one task, one trial. The model gets `LLM_prompt.txt` (plus `images/*.png` for the
  11 image tasks) in a single user turn and must return the task's pydantic `Response_structure`
  (a `reasoning` string plus task fields), enforced by `instructor`. `evaluate_llm_response`
  returns `(passed, details, score, _)`: `score` is the task rubric's 0-100 partial credit
  (e.g. AB_01: 5 items x 20 points), `passed` is the task's own criterion (AB_01: all 5 items).
- **Trials**: k = 3 independent trials per task (`--k` default 3; paper App. D.3: N = 3); no
  feedback between trials. Parse failures are retried inside one trial by instructor
  (`max_retries=3` default = 3 attempts with the validation error fed back; verified in the
  instructor 1.7.9 source and in `requests.jsonl`). If all attempts fail, or the API errors, the
  trial's "response" is the string `LLM API call failed: ...`, which is still passed to the
  evaluator. Output truncated by `max_tokens` (`finish_reason=length`) is such a failure.
- **Metrics** (paper App. D.3, aggregated per task first, then over tasks with equal weight):
  Average Pass Rate (APR, %) = mean over tasks of passed trials / N; Average Score (AS) = mean
  over tasks of the mean trial score; Reasoning Robustness RR = (#tasks all trials pass) /
  (#tasks any trial passes). The **headline metric is the average pass rate** (main Table 2;
  EngDesign-Open in Table 9), with average score alongside (Table 6; EngDesign-Open Table 10).
  Paper defaults: "default configuration for each LLM"; o3/o4-mini at medium and high reasoning
  effort; Claude-3.7 thinking budget 16,000 tokens (`max_tokens` 20,000 in the code).
- **Iterative protocol**: a separate experiment, not the headline: 71 tasks, GPT-4o/o1/o3/o4-mini,
  up to 10 rounds, each round gets the previous design and its evaluation results; o3 reaches
  about 60% after ten rounds. The repo has only its logs (`iterative_result/`, e.g. o3: 71 tasks
  at round 0 down to 30 at round 9), no driver code.
- `aggregate.py` computes APR, AS (with SD across tasks), RR and failure counts from the official
  logs; a missing trial log, an API failure or a `None` score counts as fail/0 and is reported.

Paper EngDesign-Open numbers next to the same metric recomputed from the repo's saved logs
(`by_model.json`; "saved" = the logged verdict, "re-scored" = today's evaluators on trace):

| paper row | log label | tasks | APR paper (T9) | APR saved | APR re-scored | AS paper (T10) | AS saved | AS re-scored |
|---|---|---|---|---|---|---|---|---|
| GPT-4o | 4o | 67 | 14.74 | 12.44 | 13.93 | 36.03 | 38.70 | 39.87 |
| DeepSeek-v3 | deepseek_chat | 55* | 8.94 | 12.73 | 12.73 | 31.50 | 37.79 | 39.06 |
| Gemini-2.0-Flash | gemini_flash | 67 | 10.34 | 16.42 | 16.42 | 34.74 | 41.92 | 42.45 |
| Claude-3.7-Sonnet | claude3_7 | 67 | 22.52 | 21.89 | 21.39 | 38.71 | 44.81 | 44.86 |
| o1 | o1 | 67 | 36.54 | 32.84 | 32.34 | 51.64 | 53.46 | 54.42 |
| o3 | o3 | 67 | 35.90 | 34.33 | 34.83 | 47.48 | 51.30 | 52.02 |
| o3-high | o3_high | 67 | 36.77 | 35.32 | 35.32 | 49.61 | 53.82 | 53.96 |
| o4-mini | o4_mini | 67 | 36.54 | 33.83 | 34.33 | 52.08 | 54.67 | 56.70 |
| o4-mini-high | o4_mini_high | 67 | 40.52 | 34.83 | 37.81 | 54.02 | 54.54 | 57.35 |
| Gemini-2.5-Pro | gemini_pro | 67 | 30.00 | 30.35 | 28.86 | 47.88 | 51.48 | 50.22 |
| DeepSeek-R1 | deepseek_r1 | 55* | 22.03 | 21.82 | 22.42 | 45.66 | 50.09 | 51.17 |
| Claude-3.7-Thinking | claude3_7_thinking | 67 | 19.74 | 21.89 | 20.90 | 34.74 | 42.69 | 42.51 |

\* DeepSeek logs exist for the 56 text-only tasks (55 under `deepseek_chat`/`deepseek_r1`, one
task under `deepseek-chat`/`deepseek-reasoner`); none for the 11 image tasks. Table 10 marks the
DeepSeek rows with an asterisk. The paper's Table 9/10 values are not reproduced from the
shipped logs under the stated aggregation; the cause was not determined (a per-domain macro
average was not checked: the 9 domain labels are in the HF dataset `opt1zer/EngDesign`,
column `Engineering Domain`, which was not downloaded).

## 4. Endpoint profile for Qwen3.8-27B (thinking on)

How the repo queries models (`evaluation/evaluate_llm.py`): `instructor` around each provider
SDK, chosen by `--model` name: OpenAI SDK for gpt-4o/o1/o3/o4-mini (`instructor.from_openai`
default mode `TOOLS` = function calling), DeepSeek through the OpenAI SDK with
`base_url=https://api.deepseek.com` and `Mode.MD_JSON` (DeepSeek gets no images), Gemini via
`google-generativeai`, Claude via `anthropic` (`ANTHROPIC_JSON`). No sampling parameters are
set except Claude's `max_tokens`/thinking budget and the OpenAI `reasoning_effort`.

`engdesign_qwen_vllm.patch` (applies cleanly to c8ec338; `patch -p1`) adds a `Qwen*` route in
the DeepSeek style:

- `init_client`: `OpenAI(api_key, base_url=--base_url or $ENGDESIGN_BASE_URL (default placeholder
  http://HOST:PORT/v1), timeout=$ENGDESIGN_TIMEOUT or 7200 s)` wrapped by
  `instructor.from_openai(..., mode=instructor.Mode.MD_JSON)`; refuses to start unless
  `ENGDESIGN_SEND_IMAGES` is `1` or `0`.
- `query_llm`: one user message (text, plus `image_url` data URLs when
  `ENGDESIGN_SEND_IMAGES=1`), `extra_body={"chat_template_kwargs": {"enable_thinking": True}}`,
  `max_tokens` only if `ENGDESIGN_MAX_TOKENS` is set; `completion_tokens` from the usage block.
- CLI: `--base_url`, forwarded to the per-task subprocesses. Logs are named
  `<task>_log_Qwen3.8-27B_<i>.jsonl`.

What the server must do (template, not run here):

```bash
vllm serve <Qwen3.8-27B weights> --served-model-name Qwen3.8-27B \
  --reasoning-parser qwen3 --max-model-len <MAX_LEN> --port <PORT> [--tensor-parallel-size N]
```

- MD_JSON needs no server-side structured output: instructor puts the JSON schema in a system
  message and parses the first ```` ``` ```` block of `message.content` (verified in 2a).
- The reasoning parser is needed so the thinking goes to `reasoning_content`; without it the
  `<think>` text sits in `content` and any code block inside it is parsed first. Assumption, not
  verified: Qwen3.8 uses Qwen3's `<think>` tags and `enable_thinking` template switch.
- Not used, for reference: `Mode.TOOLS` sends `tools` + a named `tool_choice` (vLLM serves named
  tool choice through its structured-output backend, per its docs; not verified here);
  instructor 1.7.9 `Mode.JSON_SCHEMA` sends `response_format={"type": "json_object",
  "schema": ...}` (verified in the source), which is not OpenAI's `json_schema` form, so a
  vLLM server would at most constrain to generic JSON (not verified). All three JSON modes share
  the code-block extraction, so an answer whose strings contain triple backticks fails in each.
- Sampling: the request sends none, so vLLM applies the model's `generation_config.json`
  defaults (vLLM's default `--generation-config auto`; from its docs, not verified here).

Exact command for the 67 open tasks (from any node that reaches the server; the image and
scripts are on trace scratch, or copy them):

```bash
BASE_URL=http://HOST:PORT/v1 MODEL=Qwen3.8-27B ENGDESIGN_SEND_IMAGES=<0|1> K=3 SHARDS=8 \
  bash /trace/scratch/biosimmlab/wxu2/dopt_bench/envs/engdesign/scripts/run_open67.sh
```

`run_open67.sh` copies the clone to a new run folder, applies the patch, renames the authors'
`logs/` to `logs_authors/` (the repo README asks for this), splits the 67 tasks over `SHARDS`
disjoint `--task_list` groups (the official CLI runs its list one task at a time) and runs, per
shard, the official command:

```bash
apptainer exec --cleanenv --bind <run>/EngDesign:/app --pwd /app \
  --env ENGDESIGN_SEND_IMAGES=<0|1> engdesign.sif \
  xvfb-run -a -e /dev/stdout --server-args="-screen 0 1024x768x24" \
  python3 evaluation/evaluate_llm.py --model Qwen3.8-27B --api_key EMPTY \
    --base_url http://HOST:PORT/v1 --task_dir ./EngDesign-Open --task_list <tasks...> --k 3
```

then `aggregate.py` writes `metrics_Qwen3.8-27B.json` and `per_task_Qwen3.8-27B.csv` into the
run folder. Without sharding, drop `--task_list` to run all 67 in one process.

## 5. Comparison route

- No leaderboard submission process exists in the repo README, the paper text, the HF dataset
  page, or the project page (agi4engineering.github.io/Eng-Design). The project page shows a
  "Leaderboard" section (APR / AS / RR by domain, last updated 2025-06-18) with no submission
  instructions; it lists the corresponding authors.
- The project page states 53 open / 48 licensed tasks; the repo README and the paper state 67 /
  34, and the repo has 67 folders in `EngDesign-Open/`.
- So this is a published comparison against Table 9 (APR) and Table 10 (AS) for EngDesign-Open;
  the full 101-task Tables 2/6 need MATLAB and Cadence. A comparable report states: task set
  (67, or the 56 text-only tasks if no images are sent, as for the DeepSeek rows); k = 3; APR
  (headline), AS, RR, and per-domain APR/AS over the paper's 9 domains (AICD, Arch, Ctrl, DHD,
  Mech, OS, Robo, SigP, Stru); the model and serving configuration (thinking on, max model length
  / max tokens, sampling defaults, images on/off); instructor mode (MD_JSON) and retries; repo
  commit and image digest; counts of API/parse failures, truncations and missing trial logs.

## Open issues and decisions

1. **Images**: 11 of the 67 tasks carry PNGs. `ENGDESIGN_SEND_IMAGES` must be set to match the
   served model; with 0 the comparable set is the 56 text-only tasks (the DeepSeek rows).
2. **Token budget**: `--max-model-len` / `ENGDESIGN_MAX_TOKENS` has no paper value for open
   models; output cut by the limit is logged as a failed trial.
3. **XZ_03 hang**: the evaluator rewrites its controller file and never times out; one response
   with non-numeric path points makes Webots run forever for the remaining trials of that task.
4. **Lost trials**: an evaluator that raises on a failed-parse string (XW_03 seen) ends its
   task's remaining trials, with no log; `aggregate.py` counts them as missing.
5. **Non-reproducing evaluators**: CY_03 scores vary run to run; NS_PA_SS_03, WJ_01, XW_01,
   XW_04, RK_01, RK_02, HJ_01 disagree with the authors' saved verdicts on some responses.
6. The repo's saved logs do not reproduce the paper's EngDesign-Open table under the stated
   aggregation (section 3).

## Files in this folder

| file | role |
|---|---|
| `install.sh` | builds the image (exactly the script run as job 774289, with `FORCE=1`) |
| `engdesign_qwen_vllm.patch` | endpoint profile for `evaluation/evaluate_llm.py` |
| `run_open67.sh` | all 67 tasks against an endpoint with the official CLI, sharded, then `aggregate.py` |
| `aggregate.py` | APR / AS / RR from the official per-trial logs |
| `score_saved.py`, `score_saved_job.sh` | scoring-only pass over saved responses |
| `replay_endpoint.py`, `e2e_replay_job.sh` | fixed-answer OpenAI-compatible stub and the end-to-end CLI run |
