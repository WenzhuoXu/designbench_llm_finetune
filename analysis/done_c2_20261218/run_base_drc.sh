#!/bin/bash
# Criterion 2, item A: one base model on drc GPU 4 (RTX PRO 6000, 96 GB), all four held-out families, seeds 0-2.
# Usage: bash run_base_drc.sh 9b|27b   (run detached; the slurm MCP pins CUDA_VISIBLE_DEVICES to the free card).
# Server flags as the line's evaluation (eval_txr1.sh serve(), lab27s8o_meas_t1pub.sh): vLLM bf16, 127.0.0.1,
# --max-model-len 131072, --gpu-memory-utilization 0.90, --max-num-seqs 64, prefix caching, no enforce_eager,
# served name rl9b. Caches under /storage/wxu/done_c2/cache (none in home directories).
# A rerun resumes: the client keeps per-decision checkpoints and skips finished episodes.
set -uo pipefail
WHICH=${1:?9b or 27b}
D=/storage/wxu/done_c2; C=$D/code
PY=/storage/wenwenw/envs/vllm_drc/bin/python
case $WHICH in
  9b)  SNAP=/home/wxu/dopt_9b/hf/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
       METHOD=base_qwen35_9b; ACTOR="Qwen/Qwen3.5-9B@c2022362" ;;
  27b) SNAP=/storage/wxu/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
       METHOD=base_qwen38; ACTOR="Qwen/Qwen3.8-27B@1d4bf0f2" ;;
  *) echo "usage: $0 9b|27b"; exit 2 ;;
esac
M=$D/meas_$WHICH; mkdir -p $M/logs $D/cache
LOG=$M/RUN_LOG.txt
log() { echo "$(date '+%F %T') [done_c2 $WHICH] $*" | tee -a $LOG; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=8 TMPDIR=$M/tmp
export HF_HOME=$D/cache/hf TRITON_CACHE_DIR=$D/cache/triton TORCHINDUCTOR_CACHE_DIR=$D/cache/inductor
export VLLM_CACHE_ROOT=$D/cache/vllm CUDA_CACHE_PATH=$D/cache/nv VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
export XDG_CACHE_HOME=$D/cache/xdg FLASHINFER_WORKSPACE_BASE=$D/cache/flashinfer
mkdir -p $TMPDIR
NAME=$(nvidia-smi -i ${CUDA_VISIBLE_DEVICES:?} --query-gpu=name --format=csv,noheader)
case "$NAME" in *"RTX PRO 6000"*) ;; *) log "ABORT: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES is '$NAME', not GPU 4"; exit 2 ;; esac
for f in T1pub:0e77b22a T4:6b967bd3 T3:3616ee6f T2pub:d74694f2; do
  [ "$(md5sum < $D/data/${f%%:*}.jsonl | cut -c1-8)" = ${f##*:} ] || { log "ABORT: $D/data/${f%%:*}.jsonl is not ${f##*:}"; exit 5; }
done
[ -s $SNAP/config.json ] || { log "ABORT: $SNAP missing"; exit 4; }
exec 9>/home/wxu/dopt_9b/gpu4.lock; flock -n 9 || { log "ABORT: gpu4.lock held by another job"; exit 2; }
log "start pid $$ on GPU $CUDA_VISIBLE_DEVICES ($NAME), model $SNAP"
PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
( unset PYTHONPATH LD_LIBRARY_PATH; export PATH=$(dirname $PY):$PATH
  exec setsid $PY -m vllm.entrypoints.openai.api_server --model $SNAP \
    --served-model-name rl9b --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 131072 \
    --gpu-memory-utilization 0.90 --max-num-seqs 64 --enable-prefix-caching \
    --limit-mm-per-prompt '{"image":0,"video":0}' ) > $M/logs/vllm.log 2>&1 &
SP=$!; MP=""
stop_all() { [ -n "$MP" ] && kill -TERM -- -$MP 2>/dev/null; kill -TERM -- -$SP 2>/dev/null; sleep 15
             [ -n "$MP" ] && kill -KILL -- -$MP 2>/dev/null; kill -KILL -- -$SP 2>/dev/null; }
trap 'stop_all' EXIT
trap 'log "TERM: client and server stopped (a rerun resumes)"; exit 75' TERM INT
T0=$(date +%s)
until curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"rl9b"'; do
  kill -0 $SP 2>/dev/null || { log "ABORT: vLLM exited ($(grep -iE 'error' $M/logs/vllm.log | tail -2 | cut -c1-300))"; exit 25; }
  [ $(( $(date +%s) - T0 )) -lt 1800 ] || { log "ABORT: vLLM not ready in 30 min"; exit 25; }
  sleep 10
done
log "vLLM ready ($(( $(date +%s) - T0 )) s) on 127.0.0.1:$PORT; $(grep -hE 'GPU KV cache size|Maximum concurrency' $M/logs/vllm.log | tail -2 | cut -c1-160 | tr '\n' ' ')"
M=$M URLS=http://127.0.0.1:$PORT/v1 TOKENIZER=$SNAP ARM_METHOD=$METHOD ARM_ACTOR="$ACTOR" \
  ARM_CKPT="base model, no adapter ($SNAP)" FAMS="T1pub T4 T3 T2pub" CONC=16 \
  PF_T1pub=$D/data/T1pub.jsonl PF_T4=$D/data/T4.jsonl PF_T3=$D/data/T3.jsonl PF_T2pub=$D/data/T2pub.jsonl \
  setsid bash $C/measure_base.sh >> $M/logs/measure.log 2>&1 &
MP=$!; wait $MP; RC=$?
stop_all; trap - EXIT
log "measurement END rc=$RC ($(tail -1 $M/LOG.txt 2>/dev/null | cut -c1-200))"
exit $RC
