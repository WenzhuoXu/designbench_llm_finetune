#!/bin/bash
# kshot2 GPU stages on drc GPU 4 (coordinator's build order 12-01), under con1/arm/gpu4.lock, in order:
#   1. R thinks: the base's own think samples on the R prompts (kshot2_rthink.py: offline vLLM with phase0b's settings,
#      T 1.0, top_k 20, top_p .95, <= 2,048 think tokens, stop at '</think>', vLLM's token ids kept); engine exits
#   2. rows: train.jsonl = P rows + R rows (shuffled together by the trainer); dump_weights on one P and one R row
#   3. train: sft_rows, configs/rl/kshot2_drc.yaml (fresh LoRA r64 a128, lr 1e-4 cosine, 3% warm-up, 16 rows / step,
#      one epoch); the adapter is run1/final
#   4. eval: phase-0 SIB (the same 480 questions and siblings, queries_sib.jsonl) with the adapter served by vLLM as
#      LoRA (max_loras 1 = the one adapter served), arm D's settings as phase0b (think_client lib_v9, template default =
#      xhigh, --no-defined-terms --target dir --named-metrics, budget 8000, answer 1024, T 0)
#   5. score (CPU): phase0_score.py via phase0/score.sh with the adapter's answers as SIB and the base's phase-0 SIB
#      answers as NOSIB (so 'SIB-NOSIB' = adapter - base SIB); never-closed thinks counted from the adapter's file.
# Each stage's start and end go to $K2/LOG.txt. Copy of drc /storage/wxu/con1/kshot2/gpu.sh. FROM=N skips stages < N.
set -uo pipefail
C=/storage/wxu/con1; K2=$C/kshot2; REPO=$C/repo_kshot2; A=$C/arm; P0=$C/phase0; L9=$C/full_eval/lib_v9
PY=/storage/wenwenw/envs/vllm_drc/bin/python
MODEL=/storage/wxu/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
RUN=$K2/run1; FINAL=$RUN/final; LOG=$K2/LOG.txt; FROM=${FROM:-1}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-4} OMP_NUM_THREADS=4 TMPDIR=$C/tmp
export HF_HOME=/storage/wxu/huggingface HF_HUB_CACHE=/storage/wxu/huggingface/hub HF_HUB_DISABLE_XET=1
export VLLM_CACHE_ROOT=$C/cache/vllm CUDA_CACHE_PATH=$C/cache/nv VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
export TRITON_CACHE_DIR=$C/cache/triton TORCHINDUCTOR_CACHE_DIR=$C/cache/inductor
mkdir -p $K2/logs $RUN/logs $TMPDIR
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
gpu_free() {
  read -r USED <<< "$(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=memory.used --format=csv,noheader,nounits)"
  while [ "${USED:-99999}" -ge 5000 ]; do sleep 60; read -r USED <<< "$(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=memory.used --format=csv,noheader,nounits)"; done
}
exec 9>"$A/gpu4.lock"
flock 9; log "gpu.sh holding $A/gpu4.lock (repo $(cat $REPO/GIT_COMMIT), FROM=$FROM)"
gpu_free
if [ $FROM -le 1 ]; then
  log "stage 1 R thinks START ($(wc -l < $K2/rows/r_prompts.jsonl) prompts)"
  PYTHONPATH=$REPO $PY $REPO/scripts/con1/kshot2_rthink.py --prompts $K2/rows/r_prompts.jsonl --model $MODEL \
    --out $K2/rows/r_rows.jsonl > $K2/logs/rthink.log 2>&1
  RC=$?; log "stage 1 R thinks END rc=$RC: $(grep '^R rows' $K2/logs/rthink.log)"
  [ $RC -eq 0 ] || { log "ABORT stage 1"; exit 11; }
  sleep 20; gpu_free
fi
if [ $FROM -le 2 ]; then
  log "stage 2 rows + dump_weights START"
  cat $K2/rows/p_rows.jsonl $K2/rows/r_rows.jsonl > $K2/rows/train.jsonl
  NP=$(wc -l < $K2/rows/p_rows.jsonl)
  PYTHONPATH=$REPO $PY $REPO/scripts/con1/dump_weights.py $K2/rows/train.jsonl $MODEL --line 0 > $K2/dump_P.txt 2>&1
  PYTHONPATH=$REPO $PY $REPO/scripts/con1/dump_weights.py $K2/rows/train.jsonl $MODEL --line $NP > $K2/dump_R.txt 2>&1
  log "stage 2 rows + dump_weights END: train.jsonl $(wc -l < $K2/rows/train.jsonl) rows sha1 $(sha1sum < $K2/rows/train.jsonl | cut -c1-12) | P: $(tail -1 $K2/dump_P.txt) | R: $(tail -1 $K2/dump_R.txt)"
fi
if [ $FROM -le 3 ]; then
  log "stage 3 train START"
  cd $REPO
  PYTHONPATH=$C/pylib:$C/pylib_fla:$REPO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    $PY -m torch.distributed.run --standalone --nproc_per_node 1 -m llm_finetune.rl_dataxp.sft_rows \
    --config configs/rl/kshot2_drc.yaml run_dir="$RUN" "sft.rows_file=$K2/rows/train.jsonl" 2>&1 | tee -a "$RUN/logs/trainer.log" | grep --line-buffered -E "^step|SFT_ROWS|Error|error" >> $K2/logs/train_steps.log
  RC=${PIPESTATUS[0]}
  log "stage 3 train END rc=$RC: $(grep '^step' $RUN/logs/trainer.log | tail -1 | cut -c1-160)"
  [ $RC -eq 0 ] && [ -e $FINAL/adapter_model.safetensors ] || { log "ABORT stage 3"; exit 13; }
  log "adapter saved: $FINAL sha1 $(sha1sum < $FINAL/adapter_model.safetensors | cut -c1-12)"
  sleep 20; gpu_free
fi
if [ $FROM -le 4 ]; then
  log "stage 4 eval START (phase-0 SIB, 480 questions, adapter)"
  PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  CON1_DIR=$L9 PYTHONPATH=$C/pylib:$C/repo setsid $PY /storage/wenwenw/envs/vllm_drc/bin/vllm serve $MODEL \
    --served-model-name base --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 32768 \
    --gpu-memory-utilization 0.92 --max-num-seqs 48 --enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' \
    --enable-lora --max-lora-rank 64 --max-loras 1 --lora-modules "kshot2=$FINAL" > $K2/logs/vllm_eval.log 2>&1 &
  SP=$!
  trap 'kill -TERM -- -$SP 2>/dev/null; sleep 10; kill -KILL -- -$SP 2>/dev/null' EXIT
  T0=$(date +%s)
  until curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
    kill -0 $SP 2>/dev/null || { log "ABORT stage 4: vLLM exited"; tail -30 $K2/logs/vllm_eval.log; exit 14; }
    [ $(( $(date +%s) - T0 )) -lt 3600 ] || { log "ABORT stage 4: vLLM not ready"; exit 14; }
    sleep 10
  done
  CON1_DIR=$L9 PYTHONPATH=$C/pylib:$C/repo $PY $L9/think_client.py --queries $P0/build/queries_sib.jsonl \
    --tokenizer $MODEL --base-url "http://127.0.0.1:$PORT/v1" --model kshot2 --no-defined-terms --target dir \
    --named-metrics --budget 8000 --answer-tokens 1024 --label kshot2_sib --workers 48 \
    --out $K2/preds_sib_kshot2.jsonl > $K2/logs/client_sib.log 2>&1
  RC=$?
  kill -TERM -- -$SP 2>/dev/null; sleep 15; kill -KILL -- -$SP 2>/dev/null; trap - EXIT
  log "stage 4 eval END rc=$RC: $(tail -1 $K2/logs/client_sib.log) lines $(wc -l < $K2/preds_sib_kshot2.jsonl)"
fi
flock -u 9; log "gpu4.lock released"
log "stage 5 score START"
bash $P0/score.sh $K2/preds_sib_kshot2.jsonl $P0/preds_sib.jsonl $K2/score_report.txt > $K2/logs/score.log 2>&1
RC=$?
NC=$(/home/wxu/corpus_env/bin/python -c "
import json,collections
c=collections.Counter(json.loads(l).get('think_end') for l in open('$K2/preds_sib_kshot2.jsonl'))
b=collections.Counter(json.loads(l).get('think_end') for l in open('$P0/preds_sib.jsonl'))
print('adapter think_end %s | base SIB think_end %s' % (dict(c), dict(b)))")
log "stage 5 score END rc=$RC | $NC"
echo "KSHOT2_GPU_DONE $(date '+%F %T')"
