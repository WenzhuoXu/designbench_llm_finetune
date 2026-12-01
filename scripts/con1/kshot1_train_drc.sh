#!/bin/bash
# kshot1 stage A training on drc GPU 4 (waits for con1/arm/gpu4.lock): sft_rows with configs/rl/kshot1_drc.yaml on the
# user_spans rows (repo copy repo_kshot1), then the dev NLL by position (base vs the final adapter).
# pylib_fla on the path: flash-linear-attention 0.5.2 for the gated delta-rule layers (the env has none; run 1, without
# it, fell back to the reference PyTorch kernels and was cancelled before its first step). Copy of drc
# /storage/wxu/con1/kshot1/train_drc.sh (run 4: rows_v3, weight 1 on the first occurrence of each after-value only).
set -uo pipefail
C=/storage/wxu/con1; K=$C/kshot1; REPO=$C/repo_kshot1; A=$C/arm
RUN_DIR=${RUN_DIR:-$K/run4}; ROWS=$K/rows_v3/train.jsonl; DEV=$K/rows_v3/dev.jsonl
PY=/storage/wenwenw/envs/vllm_drc/bin/python
export PYTHONPATH=$C/pylib:$C/pylib_fla:$REPO HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-4} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
export TMPDIR=$C/tmp TRITON_CACHE_DIR=$C/cache/triton TORCHINDUCTOR_CACHE_DIR=$C/cache/inductor
mkdir -p "$RUN_DIR/logs" "$TMPDIR"
echo "=== $(date '+%F %T') rows $(sha1sum < $ROWS | cut -c1-12) ($(wc -l < $ROWS)) dev $(sha1sum < $DEV | cut -c1-12) ($(wc -l < $DEV)) repo $(cat $REPO/GIT_COMMIT) run $RUN_DIR"
$PY -c "import fla; print('fla', fla.__version__)"
exec 9>"$A/gpu4.lock"
flock 9; echo "=== $(date '+%F %T') holding $A/gpu4.lock"
read -r USED <<< "$(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=memory.used --format=csv,noheader,nounits)"
while [ "${USED:-99999}" -ge 5000 ]; do sleep 60; read -r USED <<< "$(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=memory.used --format=csv,noheader,nounits)"; done
cd $REPO
$PY -m torch.distributed.run --standalone --nproc_per_node 1 -m llm_finetune.rl_dataxp.sft_rows \
  --config configs/rl/kshot1_drc.yaml run_dir="$RUN_DIR" "sft.rows_file=$ROWS" "sft.dev_file=$DEV" 2>&1 | tee -a "$RUN_DIR/logs/trainer.log"
RC=${PIPESTATUS[0]}
echo "=== $(date '+%F %T') training rc=$RC"
FINAL=$RUN_DIR/final
if [ $RC -eq 0 ] && [ -e "$FINAL" ]; then
  $PY $REPO/scripts/con1/kshot1_devnll.py --config configs/rl/kshot1_drc.yaml --rows $DEV --adapter "kshot1=$FINAL" \
    --out $K/devnll.txt > $RUN_DIR/logs/devnll.log 2>&1
  echo "=== $(date '+%F %T') devnll rc=$?"; tail -30 $K/devnll.txt
fi
flock -u 9; echo "KSHOT1_TRAIN_DONE $(date '+%F %T')"
