#!/bin/bash
# Serve base Qwen3.8-27B (thinking on) as an OpenAI-compatible endpoint for the four target
# benchmarks, plus the reasoning relay. Runs INSIDE a GPU allocation; it submits nothing.
#
#   endpoint for clients:  http://127.0.0.1:${RELAY_PORT}/v1   model name: Qwen3.8-27B
#   (the relay passes everything through and also exposes `reasoning` as `reasoning_content`)
#
# Defaults are Orchard's (vLLM 0.29.0 env and the Qwen3.8-27B snapshot under /project/community/wxu2).
set -euo pipefail
VLLM_ENV=${VLLM_ENV:-/project/community/wxu2/envs/kshot}
export HF_HOME=${HF_HOME:-/project/community/wxu2/hf_home}
export HF_HUB_CACHE=${HF_HUB_CACHE:-/project/community/wxu2/hf}
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
MODEL=${MODEL:-Qwen/Qwen3.8-27B}
TP=${TP:-2}
DP=${DP:-2}                      # 4 GPUs = 2 x TP2 replicas
MAXLEN=${MAXLEN:-131072}         # AgenticBBO's Codex path assumes a 65,536-token window plus thinking room
MM_LIMIT=${MM_LIMIT:-'{"image":4,"video":0}'}   # EngDesign-Open sends images on 11 tasks (22 PNGs); Qwen3.8-27B is multimodal
PORT=${PORT:-8000}
RELAY_PORT=${RELAY_PORT:-8001}
LOGDIR=${LOGDIR:-$PWD/logs}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$LOGDIR"

# Sampling: no overrides. --generation-config auto applies the model's own generation_config.json
# (temperature 1.0, top_p 0.95, top_k 20: Qwen's thinking-mode recommendation). Thinking is the
# chat template's default (enable_thinking on, reasoning_effort xhigh); the template accepts only
# reasoning_effort in {xhigh, medium, low}.
setsid "$VLLM_ENV/bin/vllm" serve "$MODEL" \
  --served-model-name Qwen3.8-27B \
  --host 127.0.0.1 --port "$PORT" \
  --dtype bfloat16 --tensor-parallel-size "$TP" --data-parallel-size "$DP" \
  --max-model-len "$MAXLEN" --gpu-memory-utilization 0.92 --enable-prefix-caching \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --generation-config auto \
  --limit-mm-per-prompt "$MM_LIMIT" > "$LOGDIR/vllm.log" 2>&1 &
VLLM_PID=$!

for i in $(seq 1 180); do
  curl -sf "http://127.0.0.1:${PORT}/v1/models" > /dev/null 2>&1 && break
  kill -0 $VLLM_PID 2>/dev/null || { echo "vLLM exited"; tail -40 "$LOGDIR/vllm.log"; exit 7; }
  sleep 10
done
echo "vLLM ready on :$PORT"

setsid "$VLLM_ENV/bin/python" "$HERE/reasoning_relay.py" --listen "127.0.0.1:${RELAY_PORT}" --upstream "http://127.0.0.1:${PORT}" > "$LOGDIR/relay.log" 2>&1 &
echo "relay on :$RELAY_PORT (pids vllm=$VLLM_PID relay=$!)"
