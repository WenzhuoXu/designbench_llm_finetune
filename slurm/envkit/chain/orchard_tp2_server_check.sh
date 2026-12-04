#!/bin/bash
#SBATCH -p preempt
#SBATCH --qos=preempt_qos
#SBATCH -A ccm
#SBATCH --gres=gpu:2
#SBATCH -c 16
#SBATCH --mem=200G
#SBATCH -t 01:00:00
#SBATCH --requeue
#SBATCH -J dopt_tp2_check
#SBATCH -o /home/wxu2/envkit/logs/tp2_check_%j.out
# The measurement stage's vLLM server (dopt_sft/pending/30_measure_sft.sh: Qwen3.8-27B, TP 2, max-model-len 131072,
# gpu-memory-utilization 0.90, max-num-seqs 30, prefix caching, LoRA enabled at rank 64) inside the dopt_b1 image v3,
# started through the switch-over's container re-entry, with its own empty FlashInfer / vLLM caches: at TP > 1 vLLM's
# FlashInfer all-reduce JIT-builds its comm module with ninja (B1's 15:15 crash). One chat request, then stop.
set -uo pipefail
W=/project/community/wxu2
IMG=$W/images/dopt_b1_20261203_v3.sqsh
if [ -z "${DOPT_IMAGE:-}" ]; then
  echo "$(date '+%F %T') host side: $(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-} cpus ${SLURM_CPUS_ON_NODE:-}"
  export NVIDIA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all} NVIDIA_DRIVER_CAPABILITIES=compute,utility
  # a batch script's $0 is in Slurm's spool directory, which the container does not see: the script's own path
  exec srun --ntasks=1 --cpus-per-task=${SLURM_CPUS_ON_NODE:-1} --container-image=$IMG \
       --container-mounts=$W:$W,$HOME:$HOME,/tmp:/tmp --no-container-remap-root /opt/dopt/bin/dopt-env bash $HOME/envkit/chain/orchard_tp2_server_check.sh
fi
T0=$(date +%s)
mark() { echo "$(date '+%F %T') [+$(( $(date +%s) - T0 ))s] $*"; }
mark "in image ${DOPT_IMAGE}: nproc $(nproc), ninja $(command -v ninja), nvcc $(command -v nvcc), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
VPY=/opt/dopt/bin/python
MODEL=$W/hf/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
S=/tmp/wxu2_tp2_${SLURM_JOB_ID}; rm -rf $S; mkdir -p $S
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 VLLM_NO_USAGE_STATS=1
export VLLM_CACHE_ROOT=$S/vllm XDG_CACHE_HOME=$S/xdg FLASHINFER_WORKSPACE_BASE=$S/fi TMPDIR=$S/tmp; mkdir -p $TMPDIR
P=$($VPY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
( unset PYTHONPATH LD_LIBRARY_PATH; export PATH=$(dirname $VPY):$PATH
  exec setsid $VPY -m vllm.entrypoints.openai.api_server \
    --model $MODEL --served-model-name base --host 127.0.0.1 --port $P --dtype bfloat16 --tensor-parallel-size 2 \
    --max-model-len 131072 --gpu-memory-utilization 0.90 --max-num-seqs 30 --enable-prefix-caching \
    --enable-lora --max-lora-rank 64 --max-loras 1 \
    --limit-mm-per-prompt '{"image":0,"video":0}' ) > $S/vllm.log 2>&1 &
SP=$!
ok=0
while [ $(( $(date +%s) - T0 )) -lt 2400 ]; do
  curl -sf "http://127.0.0.1:$P/v1/models" >/dev/null 2>&1 && { ok=1; break; }
  kill -0 $SP 2>/dev/null || break
  sleep 10
done
mark "server ready: $ok"
if [ $ok = 1 ]; then
  t1=$(date +%s)
  curl -sf "http://127.0.0.1:$P/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"base","messages":[{"role":"user","content":"In two sentences: why does a slender column buckle before it yields?"}],"max_tokens":384,"temperature":0}' \
    > $S/reply.json
  mark "reply rc $? in $(( $(date +%s) - t1 )) s: $($VPY -c "import json; r=json.load(open('$S/reply.json')); print(r['usage'], repr(r['choices'][0]['message'].get('content') or '')[-400:])" 2>&1)"
fi
kill -TERM -- -$SP 2>/dev/null; sleep 15; kill -KILL -- -$SP 2>/dev/null
echo "===== FlashInfer JIT builds (ninja) in this job's empty cache"
find $S/fi -name '*.so' | sed "s|$S/fi/||"; find $S/fi -name build.ninja | wc -l
grep -a -E 'flashinfer.jit: Loading JIT|Finished loading JIT|ninja|Model loading took|Available KV cache|KV cache size|Maximum concurrency|init engine|Graph capturing finished|Traceback|Error|OOM' $S/vllm.log | cut -c1-300 | head -40
cp $S/vllm.log $HOME/envkit/logs/tp2_check_${SLURM_JOB_ID}_vllm.log 2>/dev/null
rm -rf $S
mark "done"
