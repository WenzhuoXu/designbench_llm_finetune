#!/bin/bash
# kshot1 stage A training on rows_v4 (run 5, coordinator 11-30) on drc GPU 4 (waits for con1/arm/gpu4.lock): sft_rows
# with configs/rl/kshot1_drc.yaml (same recipe as run 4) on the user_spans rows (repo copy repo_kshot1_v4 = 602e4bb+),
# then the dev NLL of weight-1 (direction) tokens by message-index bucket (0, 1-3, 4-7, 8-11) on dev and SHUF dev rows,
# base vs the final adapter. Copy of drc /storage/wxu/con1/kshot1/train_v4.sh.
set -uo pipefail
C=/storage/wxu/con1; K=$C/kshot1; REPO=$C/repo_kshot1_v4; A=$C/arm
RUN_DIR=${RUN_DIR:-$K/run5}; ROWS=$K/rows_v4/train.jsonl; DEV=$K/rows_v4/dev.jsonl; SHUF=$K/rows_v4/dev_shuf.jsonl
PY=/storage/wenwenw/envs/vllm_drc/bin/python
export PYTHONPATH=$C/pylib:$C/pylib_fla:$REPO HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-4} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
export TMPDIR=$C/tmp TRITON_CACHE_DIR=$C/cache/triton TORCHINDUCTOR_CACHE_DIR=$C/cache/inductor
mkdir -p "$RUN_DIR/logs" "$TMPDIR"
echo "=== $(date '+%F %T') rows $(sha1sum < $ROWS | cut -c1-12) ($(wc -l < $ROWS)) dev $(sha1sum < $DEV | cut -c1-12) ($(wc -l < $DEV)) shuf $(sha1sum < $SHUF | cut -c1-12) repo $(cat $REPO/GIT_COMMIT) run $RUN_DIR"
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
  $PY $REPO/scripts/con1/kshot1_devnll.py --config configs/rl/kshot1_drc.yaml --rows $DEV --shuf-rows $SHUF \
    --adapter "kshot1v4=$FINAL" --out $K/devnll_v4.txt > $RUN_DIR/logs/devnll.log 2>&1
  echo "=== $(date '+%F %T') devnll rc=$?"; grep -E "^## |BUCKETS|positions 1" $K/devnll_v4.txt
fi
flock -u 9; echo "KSHOT1_TRAIN_DONE $(date '+%F %T')"
