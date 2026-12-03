# Serving base Qwen3.8-27B (thinking on) to the four target benchmarks

## Endpoint

`serve_qwen38_vllm.sh` (runs inside a GPU allocation; submits nothing):
- vLLM 0.29.0 from `/project/community/wxu2/envs/kshot` (Orchard), weights `Qwen/Qwen3.8-27B` snapshot `1d4bf0f2` in `/project/community/wxu2/hf`.
- `--served-model-name Qwen3.8-27B`, 4 GPUs as 2 × TP2 replicas, `--max-model-len 131072` (model max 262,144), prefix caching.
- `--reasoning-parser qwen3`, `--enable-auto-tool-choice --tool-call-parser qwen3_coder` (the chat template emits `<tool_call><function=...><parameter=...>`).
- Sampling: no overrides; `--generation-config auto` applies the model's `generation_config.json` (temperature 1.0, top_p 0.95, top_k 20 — Qwen's thinking-mode setting). Thinking is the template default (`enable_thinking` on, `reasoning_effort` xhigh). The template **raises an error for any `reasoning_effort` other than `xhigh`, `medium`, `low`**, and vLLM 0.29 forwards that field into the template, so a client sending `high` gets HTTP 400.
- `reasoning_relay.py` on `RELAY_PORT` passes every request through and copies vLLM's `reasoning` field to `reasoning_content` (stream and non-stream). vLLM ≥ 0.20 only emits `reasoning`; AgenticBBO's Codex bridge reads only `reasoning_content`.

Clients use `http://127.0.0.1:${RELAY_PORT}/v1`, model `Qwen3.8-27B`, any API key unless vLLM is started with `--api-key`.

## Per-benchmark profile

| benchmark | client | profile | notes |
|---|---|---|---|
| EngiBench Beams2D / HeatConduction2D | our episode harness (W3) over `dopt.bench.engibench2d` | base_url + model; no `reasoning_effort` (template default xhigh) | spec §4 contract (thinking budget, rationale, ACTION/PARENT) is the harness's |
| SLIC | official `slic eval` loads the model into its own in-process vLLM (release pins vLLM 0.19.1), so it takes no endpoint; `slic solve` (one episode) does | `slic/configs/eval/qwen3.8_27b_*.yaml`; `slic/configs/solve/qwen3.8_27b_endpoint.yaml` | an endpoint for `slic solve` must run **without** `--reasoning-parser` (the projection needs `<think>…</think>` in `content`) and with `--generation-config vllm` (protocol top-k −1); the protocol caps each turn at 2,048 tokens, thinking included |
| AgenticBBO-Bench | Codex 0.153.4 through the harness's Chat Completions bridge | `agenticbbo/qwen38_27b_vllm.json` (`reasoning_effort: xhigh`) | needs the relay; Codex context window 65,536 |
| EngDesign-Open | repo's OpenAI client (its DeepSeek route), patched | `engdesign/engdesign_qwen_vllm.patch`, `engdesign/run_open67.sh` | needs `--reasoning-parser qwen3` (JSON is parsed from `content`); images sent on the 11 image tasks (`ENGDESIGN_SEND_IMAGES=1`, served with `MM_LIMIT` image 4), as the paper did for its multimodal models; no paper value for `max_tokens` |

## Where the clients run

Orchard and trace have no network path to each other (2026-12-02: Orchard login → `trace.cmu.edu:22` times out; trace cannot resolve Orchard's internal name `orchard-login-001.c.cmu-gpu-cloud.internal`). So with vLLM on Orchard, every benchmark client and solver must run on the CPUs of the same Orchard GPU allocation (spec §9 allows solver calls there). What that needs on Orchard (208 CPUs and 8 GPUs per node; enroot + pyxis, no apptainer, no usable docker):
- EngiBench: the env (`engibench2d/install.sh`); HeatConduction2D's dolfin-adjoint image through enroot (`CONTAINER_RUNTIME=enroot`, `use_enroot_runtime`).
- AgenticBBO-Bench: its agent container is run through a docker→apptainer shim on trace; Orchard needs an enroot translation, and enroot shares the host network, so the official "no network" sandbox property would not hold there.
- SLIC, EngDesign: see their READMEs.

Trace compute nodes do reach DRC (`drc.lan.local.cmu.edu`, port 22 open from trace123), so a vLLM endpoint on a DRC GPU could serve clients running on trace, where all four benchmarks are already installed. Whether the vLLM port itself is reachable from trace was not tested.
