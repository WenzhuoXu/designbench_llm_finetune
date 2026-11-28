#!/bin/bash
# drc GPU 4 (under con1/arm/gpu4.lock): one vLLM server (base Qwen3.8-27B, runtime LoRA), then api1 eval episodes
# through harness v3ra (llm_finetune.rl_dataxp.api1 eval; resumable by key). A watchdog stops the eval the moment the
# server dies (a dead server would otherwise crash every remaining episode).
#   LABEL=base_api_s0a PROBLEMS=/storage/wxu/rl_open/exclude/problems_v3_native.jsonl BUDGET=20 RUNS=1 \
#   [ADAPTER=dir] [TEMP=0.8 TOP_P=0.95 TOP_K=20] [VARIANTS="..."] [WORKERS=24] OUT=/storage/wxu/api1/eval/x.jsonl \
#   setsid bash drc_eval.sh > log 2>&1 &
set -uo pipefail
W=/storage/wxu/api1
REPO=${REPO:-$W/repo}
H=${HARNESS:-$W/harness/dataxp_policy_eval_v3ra.py}
HS=/storage/wxu/rl_open/rl/harness
CODE=/storage/wxu/rl_fc/harness/dataxp_code_v3
VENV=/storage/wenwenw/envs/vllm_drc
SIM_PY=/home/wxu/corpus_env/bin/python
MODEL=/storage/wxu/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
A=/storage/wxu/con1/arm
LABEL=${LABEL:?label}; OUT=${OUT:?out file}; PROBLEMS=${PROBLEMS:?problems files}
mkdir -p "$(dirname "$OUT")/logs" $W/cache/{tmp,xdg,vllm,triton,inductor,nv,flashinfer}
LOGD="$(dirname "$OUT")/logs"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-4}
export HF_HOME=/storage/wxu/huggingface HF_HUB_CACHE=/storage/wxu/huggingface/hub HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_XET=1 TMPDIR=$W/cache/tmp XDG_CACHE_HOME=$W/cache/xdg VLLM_CACHE_ROOT=$W/cache/vllm
export TRITON_CACHE_DIR=$W/cache/triton TORCHINDUCTOR_CACHE_DIR=$W/cache/inductor CUDA_CACHE_PATH=$W/cache/nv
export FLASHINFER_WORKSPACE_BASE=$W/cache/flashinfer MPLBACKEND=Agg PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True DATAXP_SPELLING=multitool DX_ORIG_SCRIPTS=$HS/scripts
for f in "$VENV/bin/vllm" "$SIM_PY" "$MODEL/config.json" "$H" "$HS/configs/task_instruction_V2.txt" "$CODE/dataxp/domain.py" \
         $PROBLEMS "$REPO/llm_finetune/rl_dataxp/api1.py"; do
  [ -e "$f" ] || { echo "ABORT: missing $f"; exit 2; }
done
echo "=== $(date '+%F %T %Z') host=$(hostname) label=$LABEL out=$OUT harness $(sha1sum < $H | cut -c1-12) repo $(cat $REPO/GIT_COMMIT 2>/dev/null)"
exec 9>"$A/gpu4.lock"
flock 9; echo "=== $(date '+%F %T') holding $A/gpu4.lock"
read -r USED <<< "$(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=memory.used --format=csv,noheader,nounits)"
while [ "${USED:-99999}" -ge 5000 ]; do sleep 120; read -r USED <<< "$(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=memory.used --format=csv,noheader,nounits)"; done
GOT=$($VENV/bin/python -c "import torch;print(torch.cuda.get_device_name(0))" 2>/dev/null | tail -1)
case "$GOT" in *Blackwell*) ;; *) echo "ABORT: device 0 is '$GOT', not the Blackwell"; exit 4 ;; esac
PORT=$($SIM_PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
LORA=()
[ -n "${ADAPTER:-}" ] && LORA=(--lora-modules "$LABEL=$ADAPTER")
SLOG=$LOGD/vllm_$LABEL.log
setsid "$VENV/bin/vllm" serve "$MODEL" --served-model-name base --host 127.0.0.1 --port "$PORT" --dtype bfloat16 \
  --max-model-len "${MAX_MODEL_LEN:-65536}" --gpu-memory-utilization "${GPU_UTIL:-0.92}" --max-num-seqs "${MAX_SEQS:-32}" \
  --enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' --enable-lora --max-lora-rank 64 "${LORA[@]}" \
  > "$SLOG" 2>&1 &
SP=$!
EP=
cleanup() {
  [ -n "$EP" ] && kill -TERM -- -$EP 2>/dev/null
  kill -TERM -- -$SP 2>/dev/null; sleep 15; kill -KILL -- -$SP 2>/dev/null
  [ -n "$EP" ] && kill -KILL -- -$EP 2>/dev/null
}
trap cleanup EXIT
trap 'cleanup; exit 143' TERM
URL=http://127.0.0.1:$PORT/v1
T0=$(date +%s)
until curl -sf "$URL/models" >/dev/null 2>&1; do
  kill -0 $SP 2>/dev/null || { echo "ABORT: vLLM exited"; tail -30 "$SLOG"; exit 7; }
  [ $(( $(date +%s) - T0 )) -lt 3600 ] || { echo "ABORT: vLLM not ready"; exit 7; }
  sleep 10
done
echo "=== $(date '+%F %T') server ready after $(( $(date +%s) - T0 )) s"
MODELNAME=base; [ -n "${ADAPTER:-}" ] && MODELNAME=$LABEL
if [ -n "${BUDGETS:-}" ]; then BUD="--budgets $BUDGETS"; else BUD="--budget ${BUDGET:-20}"; fi
cd "$REPO"
setsid env PYTHONPATH="$REPO" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$SIM_PY" -m llm_finetune.rl_dataxp.api1 eval \
  --script "$H" --problems $PROBLEMS ${VARIANTS:+--variants $VARIANTS} --runs "${RUNS:-1}" --label "$LABEL" \
  --servers "$URL" --model "$MODELNAME" --temperature "${TEMP:-0.8}" --top-p "${TOP_P:-0.95}" --top-k "${TOP_K:-20}" \
  $BUD --think-cap "${THINK_CAP:-3000}" \
  ${PER_FAMILY:+--per-family $PER_FAMILY} ${SKIP_PER_FAMILY:+--skip-per-family $SKIP_PER_FAMILY} \
  --workers "${WORKERS:-24}" --out "$OUT" -- --code "$CODE" --native-prompt served \
  --instruction-file "$HS/configs/task_instruction_V2.txt" --open-rules ${EXTRA_HARNESS:-} \
  > "$LOGD/eval_$LABEL.log" 2>&1 &
EP=$!
while kill -0 $EP 2>/dev/null; do
  if ! kill -0 $SP 2>/dev/null || grep -qE "EngineDeadError|engine core exited unexpectedly" "$SLOG"; then
    echo "=== WATCHDOG $(date '+%F %T'): server died, stopping the eval"; kill -TERM -- -$EP; sleep 10; kill -KILL -- -$EP 2>/dev/null
    break
  fi
  sleep 20
done
wait $EP; RC=$?
tail -14 "$LOGD/eval_$LABEL.log"
echo "API1_DRC_EVAL_DONE rc=$RC $(date '+%F %T %Z')"
exit $RC
