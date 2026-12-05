#!/bin/bash
# Qwen4 base measurement (coordinator 12-05): CPU/network only, nothing on a GPU.
#   1. FP8 weights (60.2 GB) at revision 4d35041f into /storage/wxu/huggingface
#   2. vllm/vllm-openai:qwen4 amd64 (digest 5db74326...) into /storage/wxu/qwen4/image/rootfs
set -uo pipefail
Q=/storage/wxu/qwen4
PY=/storage/wxu/dopt/solvers/py/bin/python
export HF_HOME=/storage/wxu/huggingface HF_HUB_DISABLE_PROGRESS_BARS=1 HF_XET_HIGH_PERFORMANCE=1
log() { echo "=== $(date '+%F %T') $*"; }
log "weights start"
( $PY -I $Q/scripts/fetch_weights.py > $Q/logs/weights.log 2>&1; echo "rc=$?" >> $Q/logs/weights.log ) &
log "image start"
$PY -I $Q/scripts/pull_image.py vllm/vllm-openai sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae $Q/image > $Q/logs/image.log 2>&1
log "image rc=$?"
wait
log "weights: $(tail -1 $Q/logs/weights.log)"
du -sh /storage/wxu/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8 $Q/image/rootfs 2>/dev/null
df -h /storage | tail -1
