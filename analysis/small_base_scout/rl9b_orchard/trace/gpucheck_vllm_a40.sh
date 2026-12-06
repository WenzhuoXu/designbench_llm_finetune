#!/bin/bash
# Infra check on one trace A40 before the train-pool shards: driver, vLLM 0.29.0 serving the Qwen3.5-9B snapshot with the
# shards' flags (max-model-len 131072, gpu-memory-utilization 0.92, max-num-seqs 32), one sampled completion with the
# shards' sampling settings, KV size; then exit.
# VARIANT=nvcc   : CUDA_HOME + nvcc from the trace cuda/12.8 module, so FlashInfer can JIT its top-k/top-p sampler
# VARIANT=native : VLLM_USE_FLASHINFER_SAMPLER=0 (vLLM's own top-k/top-p + Gumbel sampling)
set -uo pipefail
S=/trace/scratch/biosimmlab/wxu2/dopt
VPY=$S/envs/vllm/bin/python
SNAP=$S/hf/home/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
VARIANT=${VARIANT:-nvcc}
L=$S/tmp/gpucheck_vllm_$VARIANT.log
case $VARIANT in
  nvcc) export CUDA_HOME=/trace/packages/cuda/12.8; export PATH=$CUDA_HOME/bin:$PATH ;;
  native) export VLLM_USE_FLASHINFER_SAMPLER=0 ;;
esac
echo "variant $VARIANT on $(hostname)"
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
grep -E 'GPU KV cache size|Maximum concurrency|Available KV' $L | tail -3 | sed 's/.*\] //'
for i in 1 2; do
  curl -s -H 'Content-Type: application/json' http://127.0.0.1:$PORT/v1/completions \
    -d '{"model": "base", "prompt": "The factor of safety of a steel column is", "max_tokens": 48, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}' | head -c 500; echo
done
T1=$(date +%s)
curl -s -H 'Content-Type: application/json' http://127.0.0.1:$PORT/v1/completions \
  -d '{"model": "base", "prompt": "Explain buckling of a slender column in detail.", "max_tokens": 1024, "ignore_eos": true, "n": 16, "temperature": 1.0, "top_p": 0.95, "top_k": 20}' > $S/tmp/gpucheck_$VARIANT.n16.json
echo "16 x 1024 tokens in $(( $(date +%s) - T1 )) s; $(grep -E 'Avg generation throughput' $L | tail -1 | sed 's/.*Avg generation/Avg generation/' | cut -c1-80)"
nvidia-smi --query-gpu=memory.used --format=csv,noheader
kill -TERM -- -$SP; sleep 5; kill -KILL -- -$SP 2>/dev/null
