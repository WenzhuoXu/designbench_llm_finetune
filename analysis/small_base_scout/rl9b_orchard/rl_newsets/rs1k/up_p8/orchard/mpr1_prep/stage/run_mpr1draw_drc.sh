#!/bin/bash
# Stage 15 mpr1 re-draws, drc share (GPU 4 only; GPUs 0-3 never touched): draw27.py over the same prompt list from its other end
# (T1pub first), output /storage/wxu/mpr1_x/draw_d.jsonl. /storage/wxu/mpr1_x/STOP -> clean end. A restart resumes.
set -uo pipefail
D=/storage/wxu/mpr1_x; Q=/storage/wxu/cbd1
SNAP=/storage/wxu/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
PY=/storage/wenwenw/envs/vllm_drc/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=8 TMPDIR=$D/tmp
export HF_HOME=$Q/cache/hf TRITON_CACHE_DIR=$Q/cache/triton TORCHINDUCTOR_CACHE_DIR=$Q/cache/inductor
export VLLM_CACHE_ROOT=$Q/cache/vllm CUDA_CACHE_PATH=$Q/cache/nv VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
export XDG_CACHE_HOME=$Q/cache/xdg FLASHINFER_WORKSPACE_BASE=$Q/cache/flashinfer
mkdir -p $TMPDIR
case "$(nvidia-smi -i 4 --query-gpu=name --format=csv,noheader)" in *"RTX PRO 6000"*) ;; *) echo "ABORT: GPU 4 is not the RTX PRO 6000"; exit 2 ;; esac
exec 9>/home/wxu/dopt_9b/gpu4.lock; flock -n 9 || { echo "ABORT: gpu4.lock held"; exit 2; }
[ -e $D/STOP ] && exit 0
export PATH=$(dirname $PY):$PATH; unset PYTHONPATH LD_LIBRARY_PATH
setsid $PY $D/draw27.py $SNAP $D/prompts.jsonl $D/draw_d.jsonl 0 1 REVERSE 9>&- &
P=$!; trap 'kill -TERM -- -$P 2>/dev/null; sleep 10; kill -KILL -- -$P 2>/dev/null' EXIT
while kill -0 $P 2>/dev/null; do [ -e $D/STOP ] && { echo "STOP: $(wc -l < $D/draw_d.jsonl) states"; exit 0; }; sleep 10; done
wait $P; rc=$?; trap - EXIT; echo "END rc=$rc $(date)"; exit $rc
