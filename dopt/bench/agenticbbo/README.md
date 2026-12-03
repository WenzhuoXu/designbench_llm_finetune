# AgenticBBO-Bench on trace: install, frontier cases, scorer, endpoint profile

Benchmark: AgenticBBO-Bench, arXiv 2610.12183, MIT, github.com/lamda-bbo/agentic-bbo.
Pinned commit: `a93ba3fc1b53246a81646552f1af54881c349493` (2026-10-12). On 2026-12-02 the GitHub API
still reports it as the only and latest commit on `main` after the 2026-10-06 release commit `6a08b73`.

Labels used below: **verified** = observed on trace in the jobs/files named; **from source** = read in the
pinned repository (file:line given); **not verified** = stated from documentation or expectation only.

## 1. Status

| Item | State |
| --- | --- |
| Python env (uv, repo `uv.lock`, extras `hpo` + `molecular`) | installed, verified |
| Codex CLI 0.153.4 (native musl ELF) | installed, verified runs inside the agent container |
| Agent image `agentic-bbo-frontier-agent:v2` as apptainer SIF | built, verified |
| docker CLI shim -> apptainer (no Docker daemon on trace) | installed, verified with the harness's own `docker run` argv |
| BBOPlace host service, DBTune Python 3.7 surrogate service (SIF) + `SYSBENCH_all.joblib` | installed, verified health and task endpoints |
| HPO, GuacaMol, BBOB evaluators | in the env (scikit-learn 1.8.0, RDKit 2026.3.1, coco-experiment 2.8.2); BBOB evaluated in the sample run; HPO/GuacaMol evaluators not called |
| One-sample evaluator + official scorer | done: random search on `bbob_f15_d10` seed 2, composite **0.3242** |
| Endpoint profile for Qwen3.8-27B on vLLM | written; validated by the repository's `--dry-run`; upstream request captured against a stub |
| Model runs | none (no GPU job, no model server, as instructed) |

Install jobs (cpuonly-debug, node trace123): **774294** (first full run, 17:31-17:33) and **774299**
(the final `install.sh` in this folder, all stages including `wire`, 17:42-17:43; exit 0).
Logs: `/trace/home/wxu2/dopt/bench/logs/agenticbbo_install-774294.{out,err}`, `...-774299.{out,err}`.

## 2. Paths on trace

Home is at its quota, so everything large is on scratch; the documented home paths are symlinks.

| What | Path |
| --- | --- |
| Scripts (this folder, byte-identical copies) | `/trace/home/wxu2/dopt/bench/scripts/agenticbbo/` |
| Original clone (untouched) | `/trace/home/wxu2/dopt/bench/repo/agentic-bbo` |
| Env root (`envs/agenticbbo` symlink) | `/trace/scratch/biosimmlab/wxu2/dopt_bench/envs/agenticbbo/` |
| - exact source export of a93ba3f (editable install points here) | `.../envs/agenticbbo/src/agentic-bbo/` |
| - venv (uv-managed CPython 3.11.18) | `.../envs/agenticbbo/venv/` |
| - uv + gdown bootstrap venv | `.../envs/agenticbbo/bootstrap/` |
| - Codex ELF | `.../envs/agenticbbo/codex/0.153.4/codex` |
| - docker shim + image map | `.../envs/agenticbbo/shim/docker`, `.../shim/images.conf` |
| - installed versions log | `.../envs/agenticbbo/VERSIONS` |
| Images | `/trace/scratch/biosimmlab/wxu2/dopt_bench/images/agentic-bbo-frontier-agent_v2.sif` (147 MB), `.../agentbbo-surrogate-http-py37_v1.sif` (123 MB) |
| Data (`data/agenticbbo` symlink) | `/trace/scratch/biosimmlab/wxu2/dopt_bench/data/agenticbbo/dbtune_assets/` (knob JSONs + `SYSBENCH_all.joblib`, 45.7 MB) |
| Runs (`runs/agenticbbo` symlink) | `/trace/scratch/biosimmlab/wxu2/dopt_bench/runs/agenticbbo/` |
| Caches | apptainer `/trace/scratch/biosimmlab/wxu2/dopt_bench/cache/apptainer`, uv `.../cache/uv`, pip `.../cache/pip` |

## 3. Installation (deliverable 1)

### 3.1 What `install.sh` does (stages; re-runnable, each stage skips finished work)

`bash install.sh` or `STAGES="venv codex" bash install.sh`. All paths come from `env.sh`
(`ABBO_ROOT`, `ABBO_REPO`, cache variables), so the same script runs inside a GPU allocation elsewhere.

| Stage | Action |
| --- | --- |
| `dirs` | scratch dirs, home symlinks, checks the clone is at a93ba3f |
| `uv` | bootstrap venv from `module python/3.11.2` (only for uv 0.13.12 and gdown 6.5.2) |
| `venv` | `git archive a93ba3f` to `envs/.../src`, then `uv sync --frozen --python 3.11.18 --python-preference only-managed --extra hpo --extra molecular` with `UV_PROJECT_ENVIRONMENT=envs/.../venv` |
| `codex` | `rust-v0.153.4/codex-x86_64-unknown-linux-musl.tar.gz` from github.com/openai/codex releases; sha256 `56ef98ab...d62da`; `codex --version` = `codex-cli 0.153.4` |
| `images` | `apptainer build --fakeroot` of `agent_process_control.def` and `dbtune_surrogate_py37.def` (line-by-line translations of the repo's two Dockerfiles) |
| `shim` | installs `docker-apptainer-shim.sh` as `docker`, writes `images.conf` (tag, SIF, sha256) |
| `dbtune_data` | copies the bundled knob JSONs, downloads only `SYSBENCH_all.joblib` from the Google Drive folder named in `bbo/tasks/dbtune/assets/README.md` (sha256 `19df5bad...128b5a9`) |
| `check` | `python -m bbo.experiments.verify_assets`; `check_container.py`; start/stop both services and query them |
| `dryrun` | `python -m bbo.frontier.run --dry-run` for the five cases with the Qwen profile |
| `sample` | random search on one frozen case + official scorer (section 5) |
| `wire` | captures the exact upstream request for the Qwen profile against a loopback stub (section 6.3) |

Installed versions (`VERSIONS`, verified): CPython 3.11.18 (uv-managed; it has `_ctypes`, unlike the trace
`python/3.11.2` module, which is used only for the bootstrap venv), agentic-bbo-benchmark 0.1.0, numpy 1.26.4,
scipy 1.17.1, cma 4.4.4, coco-experiment 2.8.2, matplotlib 3.11.2, scikit-learn 1.8.0, joblib 1.5.3, rdkit 2026.3.1.
Agent image contents (verified, `pip list` in the SIF): numpy 1.26.4, scipy 1.17.1, scikit-learn 1.8.0,
joblib 1.5.3, rdkit 2026.3.1, Pillow 13.0.0, threadpoolctl 3.8.0; procps (`ps`, `pgrep`, `pkill`), `setsid`,
`timeout`, bash. No matplotlib, pandas or torch in the agent image (same as the Dockerfile's pip line).

Not installed: the `bo` extra (torch 2.11, botorch, gpytorch, optuna), `git-bo`, `dev`. The frontier cases run
with tool menu T0, which has no optimizer tools (`bbo/experiments/agent.py:12-16`, frontier
`context_tools.json` lists only the six T0 tools); the random baseline and the scorer do not import torch
(lazy imports, verified by the sample run). The frozen GP references are numbers in
`anchor_inventory.csv`, so GP baselines need not be rerun.

`verify_assets` output (verified): `Verified 505 bundled frozen files and 397 task/seed contracts; no objective calls.`

### 3.2 Docker substitute and exactly what differs from the official setup

The harness hard-requires Docker for the agent (`execution_backend="isolated_docker"`,
`raw_agentic_bbo.py:16`; `_native_isolation_backend` refuses without `docker info`,
`general_agent_engines.py:247-268`; `IsolatedDockerRuntime.command` raises "Docker unavailable; refusing host
fallback", `isolated_docker.py:144-146`). The repo has a `direct_workspace` backend, but `bbo.run`/
`bbo.frontier.run` cannot select it and it removes the boundary, so it was not used.

The harness calls exactly four docker commands; `docker-apptainer-shim.sh` implements those four and refuses
anything else:

| docker call (source) | shim |
| --- | --- |
| `docker info --format {{.ServerVersion}}` (`general_agent_engines.py:254`) | prints `apptainer-shim-1.5.5-1.el8`, rc 0 |
| `docker image inspect agentic-bbo-frontier-agent:v2` (`:229`) | looks the tag up in `images.conf` |
| `docker run ...` (`isolated_docker.py:158-172`) | `apptainer exec --containall --no-mount bind-paths --net --network none --bind <private tmp>:/tmp --bind <each --mount> --home <host dir of /state/home>:/state/home --pwd /workspace <SIF> python3 /opt/bbo-entry.py <codex argv>`; `--env K=V` passed as `APPTAINERENV_K` |
| `docker rm -f NAME` (`isolated_docker.py:177`) | kills the recorded process group, removes the private /tmp |

Verified on trace through the harness's own argv (`check_container.py`, result
`runs/agenticbbo/install_check_container.json`): container runs as the invoking uid:gid (2692968:100);
only interface `lo`; `1.1.1.1:443` unreachable (`Network is unreachable`), DNS fails; `/trace` not visible;
`/`, `/usr`, `/opt` read-only; `/workspace`, `/state`, `/tmp` writable; the model path
container `127.0.0.1:38080` -> `bbo-entry.py` relay -> host Unix socket -> `ModelGateway` works, and the
gateway injects `Authorization: Bearer <key>` (the container only holds `HOST_GATEWAY_ONLY`). The
wire capture (6.3) then ran Codex 0.153.4 itself through this path.

Differences from the official Docker setup:

| Official (Docker) | On trace | Effect |
| --- | --- | --- |
| `--memory 4g`, `--cpus 32`, `--pids-limit 256` (cgroups) | not enforced: trace has cgroup v1 and rootless apptainer cannot set cgroup limits | agent processes are bounded only by the SLURM allocation; the run contract still records `docker_cpus: 32, memory_gib: 4` |
| `--tmpfs /tmp:...,noexec,size=512m` | private host directory under `$TMPDIR` bound at `/tmp` (exec allowed, no size cap), deleted at `docker rm -f` | |
| `--cap-drop ALL`, `--security-opt no-new-privileges`, `--init` | apptainer unprivileged container (no capabilities), its default no-new-privs, its PID-namespace init from `--containall` | the capability/no-new-privs equivalence is apptainer's documented default, not separately probed |
| image built by `docker build` from `docker/agent_process_control/Dockerfile` | `apptainer build` of the same instructions on 2026-12-02 (`python:3.11-slim-bookworm` as of that day, same pip pins) | Debian and base-image patch levels are those of the build date, not the authors' |
| `docker compose up placement` | `python -m bbo.tasks.bboplace.local_service --host 127.0.0.1 --port 8070` (the README's documented direct alternative) | same code and repair bundles |
| `docker compose --profile dbtune up dbtune` | the same Dockerfile as SIF, `apptainer run`, assets bound read-only at `/app/assets`, port 8090 | host network: the Flask server listens on `0.0.0.0:8090` of the compute node (compose publishes only `127.0.0.1`) |
| no model catalog shipped (README:97) | none used (`BBO_CODEX_MODEL_CATALOG` unset) | identical to a public reproduction |

Requirement for other clusters (not verified there): apptainer must allow unprivileged `--net --network none`
and `--fakeroot` builds (or copy the two SIFs and skip `images`).

## 4. The five frozen frontier cases (deliverable 2)

Source: `bbo/experiments/assets/frontier.json` and `assets/frontier/<id>/` (task.md, instructions.md,
space.json, parameter_catalog.json, shared_initial.json, objective.json, task_details.json,
context_tools.json). All five use **seed 2** only (one seed per case). `--suite frontier` is the default of
`python -m bbo.frontier.run` (README:67); `bbo.run` defaults to the `main` suite, whose contracts differ.

| Case id | Family | Visible id | Metric | Space (space.json) | Shared initial | New evals B | Total | Evaluator dependency (installed) |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- |
| `hpo_bayesmark_digits_mlp_sgd__s2` | HPO | same | accuracy, maximize | 8 (6 float, 2 int) | 5 | 25 | 30 | scikit-learn MLP (`solver="sgd"`) on bundled `digits.npz` (extra `hpo`) |
| `knob_http_surrogate_sysbench_all__s2` | DBTune | same | throughput, maximize | 196 float | 50 | 200 | 250 | HTTP surrogate service (Py3.7, sklearn 0.21.3) + `SYSBENCH_all.joblib`, knobs `knobs_mysql_all_197.json` |
| `guacamol_median1_smiles_demo__s2` | GuacaMol | same | median1_loss, minimize | 1 string (SMILES) | 50 | 200 | 250 | RDKit (extra `molecular`) |
| `bbob_f15_d10__s2` | BBOB | `task_005` (anonymous) | value, minimize | 10 float | 20 | 100 | 120 | coco-experiment 2.8.2; seed 2 -> COCO instance 3 |
| `bboplace_bigblue1_n32__s2` | BBOPlace | same | hpwl, minimize | 64 float | 50 | 200 | 250 | placement service, bundled `repair_bundles/bigblue1__s2.json`, policy `geometry_repair_worst_initial_v1` |

Shared initial evaluations are the frozen `shared_initial.json` rows; the runner refuses any other prefix
(`bbo/experiments/tasks.py:110-118`) and records its sha256 in `settings.json`.

Frozen scoring references (`anchor_inventory.csv`, panel `frontier`, method `GP reference`, seed 2; quality
orientation b = best initial, r = matched GP final, u = upper bound). b was cross-checked against
`shared_initial.json` and u for BBOB against COCO's own f_opt (both verified):

| Case | b | r (GP) | u | Mode |
| --- | --- | --- | --- | --- |
| HPO digits MLP-SGD | -0.12527 (= -(1 - 0.87473 best initial accuracy)) | -0.033408 | - | gp_linear_smooth_exponential_tail |
| DBTune sysbench_all | 369.3586 | 540.8679 | - | gp_linear_smooth_exponential_tail |
| GuacaMol median1 | -0.87261 | (none) | -0.42 | molecular_linear |
| BBOB f15 d10 | -443.3724 | -67.2519 | 48.22 (COCO f_opt = -48.22) | bounded_gp_piecewise |
| BBOPlace bigblue1 | -1000212.45 | -335505.18 | - | gp_linear_smooth_exponential_tail |

The frontier-panel GP references differ from the main-suite rows for BBOB (main r = -48.2029) and BBOPlace
(main r = -377496.95); HPO, DBTune and GuacaMol rows are the same as main. `score_frontier.sh` uses the
frontier rows.

## 5. One-sample evaluator and official scorer (deliverable 3)

Commands (run in job 774294; re-scored identically in 774299):

```bash
source env.sh; cd $ABBO_RUNS
python -m bbo.frontier.run --task bbob_f15_d10 --seed 2 --algorithm random --output $ABBO_RUNS/sample_random_bbob_f15_d10_s2
bbo-score $ABBO_RUNS/sample_random_bbob_f15_d10_s2/trials.jsonl --family BBOB --metric value \
  --direction minimize --initial 20 --budget 100 --gp-loss 67.25188900955797 --upper-loss -48.22
```

Run directory `/trace/scratch/biosimmlab/wxu2/dopt_bench/runs/agenticbbo/sample_random_bbob_f15_d10_s2/`
(`settings.json`, `trials.jsonl` with 120 rows, `host_evaluations/`, `rounds/`, `summary.json`, `score.json`).
Best value 214.476 at trial 41. Scorer output (`score.json`, `normalized_checkpoints` omitted here: 10 x 0.0,
11 x 0.16593, 79 x 0.36514):

```json
{
  "version": "rsi_unified_exponential_v2_20260923",
  "result": {
    "normalization_status": "valid",
    "normalization_mode": "bounded_gp_piecewise",
    "gp_anchor_used": true,
    "initial_loss": 443.37238541667534,
    "gp_reference_loss": 67.25188900955797,
    "upper_reference_loss": -48.22,
    "final_loss": 214.4763534956211,
    "observed_new": 100,
    "budget": 100,
    "filled_checkpoints": 0,
    "anytime_score": 0.30671506043359953,
    "final_score": 0.36514260845805285,
    "composite_score": 0.3242433248409355
  },
  "reference": {"family": "BBOB", "b": -443.37238541667534, "r": -67.25188900955797, "u": 48.22,
                "status": "valid", "mode": "bounded_gp_piecewise", "gp_anchor_used": true}
}
```

`composite = 0.7 x anytime + 0.3 x final`, with anytime = mean of the B normalized incumbents (shared prefix
included in the incumbent), i.e. S = 0.7·(1/B)·Σq_j + 0.3·q_B. Normalization per family
(`docs/scoring.md`, `bbo/experiments/scoring.py`): HPO, DBTune and BBOPlace use the task/seed/budget-matched
GP value as the q = 0.6 anchor, linear from the best initial value b, then a 1 - 0.4·exp tail (no upper
anchor); BBOB is piecewise linear through (b,0), (r,0.6), (u = COCO optimum,1), r being the matched GP value;
GuacaMol uses q = min(1,(y-b)/(u-b)) with no GP anchor (u = 0.58 raw score for Median1, i.e. loss 0.42).
If the GP does not improve on b, an IQR-scaled exponential replaces the GP anchor (`scoring.py:24-41`);
none of the five frontier rows is in that mode.

`score_frontier.sh RUN_DIR TASK` wraps `bbo-score` with the table above for all five cases; for HPO it passes
`--gp-loss -0.9665916569879984` because `bbo-score --direction maximize` uses loss = -accuracy while the CSV
stores 1 - accuracy (an additive shift applied to both, allowed by `docs/scoring.md:3-5`). Only the BBOB branch
has been executed.

Aggregation (`docs/scoring.md:33-38`): average seeds within a task, tasks within a family, then families with
equal weight. With one task and one seed per family, the frontier score is the mean of the five composites.
Paper Figure 1 (`docs/assets/frontier-model-comparison.png`, 0-100 scale): GPT-6 Astra 59.1, DeepSeek V4.1
Flash 58.4, GPT-5.6 Sol 51.2, Gemini 3.1 Pro 50.7, GLM-5.3 43.4, Kimi-K3 40.2, DeepSeek V4 Pro 36.8. That the
figure equals 100 x the mean of the five composites is my reading of scoring.md, not checked against the paper
text. In `anchor_inventory.csv` the DeepSeek V4.1 Flash frontier rows are labelled `(main T1/high)`, and
`Gemini 3.8 Flash` has frontier rows but is not in Figure 1.

## 6. Endpoint profile and API requirements (deliverable 4)

### 6.1 Profile (repository format)

`qwen38_27b_vllm.json` (copy and replace `HOST:PORT`; keys validated by `load_profile`, `bbo/experiments/run.py:45-65`):

```json
{
  "model": "Qwen3.8-27B",
  "reasoning_effort": "xhigh",
  "explicit_thinking_enabled": false,
  "approved_response_model_ids": ["Qwen3.8-27B"],
  "api_base": "http://HOST:PORT/v1",
  "api_key_env": "BBO_MODEL_API_KEY"
}
```

All five `--dry-run`s with this profile passed (verified; `runs/agenticbbo/dryrun_qwen38_27b/<case>/`
holds `settings.json`, `runtime_audit.json`, `first_prompt.txt`).

### 6.2 Command for the five cases, official seeds

```bash
source /path/to/agenticbbo/env.sh          # ABBO_ROOT/ABBO_REPO set for the cluster
export BBO_MODEL_API_KEY=EMPTY              # any non-empty value; must equal vLLM --api-key if one is set
cp qwen38_27b_vllm.json my-qwen.json        # set api_base, e.g. http://127.0.0.1:8000/v1
bash run_frontier.sh my-qwen.json $ABBO_RUNS/qwen38_27b_frontier
#  = start_services.sh start, then for each case in frontier.json order:
#    python -m bbo.frontier.run --task <case> --seed 2 --model-profile my-qwen.json --output <root>/<case>__s2
#    then score_frontier.sh on each completed run directory
```

Defaults that make this the frontier protocol: `--suite frontier`, `--algorithm agentic`, `--tools T0`,
`--information full`, `--docker-image agentic-bbo-frontier-agent:v2` (run.py:20-42). Resume with the same
arguments plus `--resume`; `settings.json` stores the whole profile including `api_base`, and resume refuses
any change (run.py:129-134), so keep `api_base` identical across allocations. `run_frontier.sh` has not
been executed (no model).

### 6.3 What the harness sends upstream (verified by capture)

Only Chat Completions reaches the endpoint. Codex speaks the Responses API to a host bridge
(`codex_responses_compat.py`, `native_round_guard.relay_guarded`), which translates every turn to
`POST {api_base}/chat/completions` (`native_round_guard.py:221`). vLLM's own `/v1/responses` is not used.

Captured first request for this profile through the full path (job 774299,
`runs/agenticbbo/wire_capture_qwen38_27b/`, stub answered 400, run stopped before any submission; trials.jsonl
kept its 20 initial rows, no `host_evaluations/`):

- path `/v1/chat/completions`, `Authorization: Bearer <BBO_MODEL_API_KEY>` present
- top-level keys exactly: `model` ("Qwen3.8-27B"), `messages`, `stream` (true), `stream_options`
  ({"include_usage": true}), `tools`, `tool_choice` ("required"), `parallel_tool_calls` (true),
  `reasoning_effort` ("high"). No `max_tokens`, `temperature`, `top_p`, `thinking`, `chat_template_kwargs`.
- messages: system (19,527 chars: Codex 0.153.4 base instructions + harness capability text), user (Codex
  environment context), user (round prompt, 6,859 chars)
- tools: Codex's unified-exec pair only, `strict: false`:
  `exec_command` {cmd (required), justification, login, max_output_tokens, prefix_rule, sandbox_permissions,
  shell, tty, workdir, yield_time_ms} and `write_stdin` {session_id (required), chars, max_output_tokens,
  yield_time_ms}. Codex 0.153.4 advertises these for the unknown slug `Qwen3.8-27B` without a model catalog,
  which is what the round guard requires (`native_round_guard.py:105-108`).

From source, the rest of the contract:

- Request shaping: `apply_effort` deletes `reasoning`, `thinking`, `reasoning_effort`,
  `chat_template_kwargs`, `separate_reasoning` and sets `reasoning_effort` from the profile; adds
  `thinking: {"type": "enabled"}` only if `explicit_thinking_enabled` (`transport.py:12-19`). `max_tokens` is
  removed (`summary_checkpoint.py:14-15`). Tools are filtered to `exec_command`, `write_stdin`.
- `tool_choice` is "required" until a submission is accepted in the round; it falls back to "auto" only if a
  400 body contains "tool_choice" and "unsupported"/"not support"/"invalid" (`native_round_guard.py:229-237`).
  Context-compaction requests carry no tools and `tool_choice: "none"` (`summary_checkpoint.py:17-24`).
- Stream: SSE `text/event-stream`, must end with `data: [DONE]`; `finish_reason` "length" or "content_filter"
  counts as incomplete (`codex_responses_compat.py:676-679`); incomplete or 429/5xx responses are retried up
  to 5 times with backoff, other 4xx stop the run (`runtime_reliability.py:14-16`, `native_round_guard.py:238-282`).
- Parsed delta fields: `content`, `reasoning_content`, `tool_calls[index,id,function.name,function.arguments]`,
  `finish_reason`; usage from `prompt_tokens`, `completion_tokens`, `completion_tokens_details.reasoning_tokens`,
  `prompt_tokens_details.cached_tokens` (`codex_responses_compat.py:317-366`).
- Every chunk's `model` must be in `approved_response_model_ids` (`transport.py:54`), so vLLM must serve
  `--served-model-name Qwen3.8-27B`.
- Every non-compaction reply must contain a tool call; a text-only reply gets up to 2 corrections in the same
  request, then the run stops with `AgentRoundPolicyError` (`native_round_guard.py:17,143-146,254-273`;
  `general_agent.py:1005-1012`).
- History replay: assistant turns as `tool_calls` with `content: null`, tool results as `role: tool`, prior
  reasoning as `reasoning_content` on assistant messages (`codex_responses_compat.py:89-113,205-213`).
- Codex context settings for this provider path: `model_context_window = 65_536`,
  `model_auto_compact_token_limit = 52_000` (`general_agent.py:4299-4300`; `build_agent` always uses provider
  `chat_completions`, so this held for every frontier model). With `max_tokens` omitted, vLLM generates up to
  `max-model-len` minus the prompt, so `--max-model-len` must exceed 65,536 with room for thinking.

### 6.4 Does vLLM's OpenAI server satisfy it

Checked against vLLM source at `main` on 2026-12-02 (latest release v0.34.0, 2026-11-16),
`vllm/entrypoints/openai/chat_completion/protocol.py`, `vllm/renderers/params.py`,
`vllm/entrypoints/generate/base/protocol.py`:

- `reasoning_effort` accepts none, minimal, low, medium, high, xhigh, max; when set and the request has no
  `enable_thinking` in `chat_template_kwargs`, vLLM sets `enable_thinking = (reasoning_effort != "none")` for
  the chat template. The harness strips `chat_template_kwargs`, so `reasoning_effort: "high"` turns thinking on
  in templates that read `enable_thinking`. Older tags restrict the value: v0.10.2 and v0.15.0 accept only
  low/medium/high, v0.20.0 none/low/medium/high (so "max" is rejected there with HTTP 400, which stops the
  run); their `protocol.py` has no `enable_thinking` derivation (other files of those versions not checked),
  so with them thinking depends on the template default.
- `tool_choice: "required"` with tools, and `tool_choice: "none"` without tools, pass vLLM validation.
- Unknown fields (`strict`, `thinking`) are accepted and ignored with a warning (`OpenAIBaseModel`
  `extra="allow"`); `reasoning_content` on input messages is renamed to `reasoning`.
- **Mismatch:** vLLM streams thinking as `delta.reasoning`. `DeltaMessage` has only `reasoning` at tags
  v0.20.0, v0.25.0, v0.30.0, v0.34.0; only `reasoning_content` at v0.10.2 and v0.11.0; both fields (with
  `reasoning_content` marked deprecated) at v0.11.2-v0.15.0 (whether both are filled in the stream was not
  checked). The bridge reads only `delta.reasoning_content` (`codex_responses_compat.py:341`). On current
  vLLM the run still works, but the thinking text is dropped by the bridge: Codex receives no reasoning
  items, later requests in the session carry no prior reasoning, and the audit logs zero reasoning chars.
  Closing this needs one of: a vLLM version that streams `reasoning_content`; an SSE rewrite between harness
  and vLLM copying `delta.reasoning` into `delta.reasoning_content`; or a one-line harness change at
  `codex_responses_compat.py:341` (a modified harness, to be disclosed).

vLLM server flags implied (not verified for Qwen3.8-27B, whose chat template and parsers I have not seen):
`--served-model-name Qwen3.8-27B`, `--enable-auto-tool-choice --tool-call-parser <the model's parser>`,
`--reasoning-parser <the model's parser>`, `--max-model-len` well above 65,536. How vLLM combines
`tool_choice: "required"` with a reasoning parser in streaming was not verified.

## 7. Free tools, what is charged, invalid proposals (deliverable 5)

Free (no evaluation charge), all inside the network-less agent container:

- Codex native tools `exec_command` and `write_stdin` only (unified exec: a bash shell with PTY option);
  `apply_patch` is not advertised (`native_round_guard.py:16-24,96-108`; capture 6.3). Codex runs with
  `-s danger-full-access` inside the container (`general_agent_engines.py:726-727`).
- Python 3.11 with numpy, scipy, scikit-learn, joblib, RDKit (sklearn datasets and RDKit data dirs removed),
  procps, setsid, timeout (`docker/agent_process_control/Dockerfile`; 3.1). No matplotlib, no network,
  no package installs (instructions forbid it; no network anyway).
- Six host-mediated BBO tools via `python3 bbo_tool.py TOOL '<json>'` (`general_agent_engines.py:987-1018`):
  `get_task_context`, `get_search_space`, `get_trial_history` (can export all observations to
  `scratch/*.json`), `get_incumbent`, `write_candidate` (validate and save a draft), `submit_candidate`
  (`agent.py:12-16`, `tools/context_io.py:440-452`).
- Workspace files: `task.md`, `instructions.md`, `space.json`, `parameter_catalog.json`, `objective.json`,
  `task_details.json`, `history.jsonl`, `incumbent.json`, `context_tools.json`, `manifest.json`; writable
  `scratch/` (verified in the dry-run workspace snapshot).
- No limit on native tool calls (`max_tool_calls=0`) and no wall-clock timeout (`timeout_seconds=None`)
  (`raw_agentic_bbo.py:20-21`; dry-run `runtime_audit.json`: `native_tool_limit 0`, `timeout null`).
- Disabled: web search (`web_search_provider="disabled"`), host code interpreter, memory, BBO skills
  (`raw_agentic_bbo.py:28-33`), external research (`agent.py:56-57`). The boundary text forbids recreating the
  objective; surrogate models fitted to visible observations are allowed (`agent.py:17-26`).

Charged: one evaluation per round, and only for an accepted `submit_candidate`. The host evaluates the
committed candidate once, journaled under `host_evaluations/`, only for trial ids in
[initial, total) (`bbo/experiments/tasks.py:157-172`). Budgets per case are in section 4.

Invalid proposals are corrected before any charge:

- `submit_candidate` validates: every parameter exactly once, each value against its type/bounds, coerced;
  duplicates of evaluated configurations are rejected; budget exhaustion is rejected
  (`tools/context_io.py:152-157,332-350,393-425`). A rejection returns
  `{"ok": false, "error": ..., "message": ...}` to the agent and nothing is evaluated
  (`general_agent_engines.py:93-98`); the agent may resubmit in the same round.
- A round that ends without an accepted submission is retried with a "Submission correction" message, up to
  `max_retries=3` extra attempts per round (`agent.py:34`, `general_agent.py:905,1040-1047,1416`).
- README:81: "Only accepted evaluations consume the task budget; invalid submissions can be corrected within
  the same round."

## 8. Comparison / submission route (deliverable 6)

- No leaderboard: README and CONTRIBUTING describe none; `docs/assets/README.md:5-6` says the figures
  "reproduce the paper's results, rather than a live leaderboard". The GitHub repo has issues, discussions
  and pages disabled and no homepage (GitHub API, 2026-12-02).
- PRs exist only for code: CONTRIBUTING invites changes to evaluators, algorithms, task descriptions,
  documentation, tooling, and says not to commit "API keys, model traces, downloaded checkpoints, local
  results" (CONTRIBUTING.md:32-33). Frozen files in `provenance.json` must not change.
- A published comparison therefore reports against the paper's numbers and should include, per the repo:
  the intact run directories ("The output directory is the unit of resume and comparison; keep it intact",
  README:152) with `settings.json`, task context, append-only `trials.jsonl`, `host_evaluations/` journal,
  tool and transport audits (`requests.jsonl`, `provider_usage*.jsonl`, `wire_audit/`); the profile, returned
  model IDs, evaluation journal and package versions (docs/validation.md:26-27); the official seeds (seed 2
  for the frontier); commit a93ba3f, scoring version `rsi_unified_exponential_v2_20260923`, codex-cli 0.153.4,
  and no model catalog; the aggregation rule of docs/scoring.md:33-38. For this setup also disclose the
  apptainer substitute and its differences (3.2), the image build date, and the reasoning-field handling (6.4).

## 8a. Serving facts checked on Orchard (parent session, 2026-12-02)

- Orchard's vLLM is **0.29.0** (`/project/community/wxu2/envs/kshot`). Its `ChatCompletionRequest.build_chat_params` passes `reasoning_effort` into the chat template and sets `enable_thinking = reasoning_effort != "none"` (`vllm/entrypoints/openai/chat_completion/protocol.py:570-590`); `DeltaMessage` carries `reasoning` (line 71) and renames incoming `reasoning_content` to `reasoning` (lines 530-546). So the `delta.reasoning` vs `delta.reasoning_content` mismatch of 6.4 holds for the vLLM we would serve with.
- Qwen3.8-27B's `chat_template.jinja` (snapshot `1d4bf0f2`) raises `Unexpected reasoning effort ...` unless `reasoning_effort` is `xhigh` (its default), `medium` or `low` (lines 46-50). With `"high"` every request would fail at template rendering (HTTP 400, which stops the run). **The profile now uses `"xhigh"`**, the model's own default; `load_profile` accepts any non-empty string (`bbo/experiments/run.py:45-65`). The template emits tool calls as `<tool_call><function=...><parameter=...>` (Qwen3-Coder XML): in vLLM 0.29 that is `--tool-call-parser qwen3_coder`, with `--reasoning-parser qwen3`.
- Decision for the reasoning field: put an SSE relay between the harness and vLLM that copies `delta.reasoning` into `delta.reasoning_content` (and `message.reasoning` into `message.reasoning_content`), so the harness stays unmodified: `dopt/bench/endpoints/reasoning_relay.py`.

## 9. Open issues

1. Reasoning field: current vLLM streams `delta.reasoning`, the harness reads `delta.reasoning_content`
   (6.4). A choice among the three options there is needed before model runs.
2. Qwen3.8-27B specifics not seen: chat template (does it read `enable_thinking` / `reasoning_effort`),
   tool-call and reasoning parser names, behaviour under `tool_choice: "required"` with thinking.
3. `reasoning_effort`: the profile uses "high", accepted at every vLLM tag checked (v0.10.2, v0.15.0, v0.20.0,
   main). Most paper profiles used "max" (`configs/*.example.json`), which only recent vLLM accepts; for a
   template without effort handling, both values only switch `enable_thinking` on in vLLM main.
4. cgroup limits (4 GB, 32 CPUs, 256 PIDs) are not enforced under apptainer on trace; the GPU-cluster job's
   own CPU/memory request bounds the agent.
5. Codex's system prompt in the capture states "Network access is enabled" (it reflects
   `-s danger-full-access`); the container has no network. The official Docker path passes the same flag
   (`general_agent_engines.py:726-727`), so the same text is expected there (not observed).
6. Wall-clock time and token use for the 725 rounds (25+200+200+100+200) were not measured.

## 10. Reproducing inside a GPU allocation on another cluster

```bash
git clone https://github.com/lamda-bbo/agentic-bbo && git -C agentic-bbo checkout a93ba3fc1b53246a81646552f1af54881c349493
export ABBO_ROOT=/scratch/.../dopt_bench ABBO_REPO=$PWD/agentic-bbo HOME_LINK_ROOT=/nonexistent
export APPTAINER_CACHEDIR=... PIP_CACHE_DIR=... UV_CACHE_DIR=...
# optional: copy the two SIFs into $ABBO_ROOT/images to skip the builds
bash install.sh                      # needs internet; stages dirs..wire, about 2-3 min on trace
# start vLLM (Qwen3.8-27B, flags in 6.4), set api_base in a copy of qwen38_27b_vllm.json, then 6.2
```

`env.sh` defaults point at trace paths; every one of them is overridable from the environment.
