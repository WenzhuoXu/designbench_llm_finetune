#!/bin/bash
# Infra check on one trace A40 before the train-pool shards: driver, vLLM 0.29.0 serving the Qwen3.5-9B snapshot with the
# shards' flags (max-model-len 131072, gpu-memory-utilization 0.92, max-num-seqs 32), one completion, KV size; then exit.
set -uo pipefail
S=/trace/scratch/biosimmlab/wxu2/dopt
VPY=$S/envs/vllm/bin/python
SNAP=$S/hf/home/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
L=$S/tmp/gpucheck_vllm.log
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
PORT=$($VPY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
( export VLLM_CACHE_ROOT=$S/cache/vllm VLLM_NO_USAGE_STATS=1 HF_HOME=$S/hf/home HF_HUB_OFFLINE=1
  exec setsid $VPY -m vllm.entrypoints.openai.api_server --model $SNAP --served-model-name base --host 127.0.0.1 \
    --port $PORT --dtype bfloat16 --max-model-len 131072 --gpu-memory-utilization 0.92 --max-num-seqs 32 \
    --enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' ) > $L 2>&1 &
SP=$!
T0=$(date +%s)
until curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
  kill -0 $SP 2>/dev/null || { echo "vLLM exited:"; grep -iE 'error' $L | tail -5; exit 7; }
  [ $(( $(date +%s) - T0 )) -lt 1800 ] || { echo "not ready in 30 min"; kill -- -$SP; exit 7; }
  sleep 10
done
echo "ready after $(( $(date +%s) - T0 )) s"
grep -E 'GPU KV cache size|Maximum concurrency|version' $L | tail -4
curl -s -H 'Content-Type: application/json' http://127.0.0.1:$PORT/v1/completions \
  -d '{"model": "base", "prompt": [9707, 11, 1879], "max_tokens": 32, "return_token_ids": true}' | head -c 400; echo
nvidia-smi --query-gpu=memory.used --format=csv,noheader
kill -TERM -- -$SP; sleep 5; kill -KILL -- -$SP 2>/dev/null
