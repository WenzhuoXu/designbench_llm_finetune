#!/bin/bash
# planner1 (con1stage1-planner, coordinator 12-01) on drc GPU 4: waits for con1/arm/gpu4.lock (kshot3 holds it while
# it runs on drc) and for GPU 4 to be free; serves con1's stage-1 adapter with drc_arm.sh's vLLM settings; runs
# planner1.py (simulator env) on the 60 problems; scores against pref1. kshot3 has priority: when
# /storage/wxu/con1/kshot3/NEED_GPU exists, the planner yields (finished problems kept, the rest resume on a rerun) and
# the lock is released. Stage lines in /storage/wxu/con1/planner1/LOG.txt. Copy of drc /storage/wxu/con1/planner1/run.sh.
set -uo pipefail
C=/storage/wxu/con1; P1=$C/planner1; REPO=$C/repo_planner1; A=$C/arm; SC=$REPO/scripts/con1
PY=/storage/wenwenw/envs/vllm_drc/bin/python; CPY=/home/wxu/corpus_env/bin/python
MODEL=/storage/wxu/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
AD=$A/run_c2m_stage1_final/final; LOG=$P1/LOG.txt; YIELD=$C/kshot3/NEED_GPU
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-4} TMPDIR=$C/tmp
export HF_HOME=/storage/wxu/huggingface HF_HUB_CACHE=/storage/wxu/huggingface/hub HF_HUB_DISABLE_XET=1
export VLLM_CACHE_ROOT=$C/cache/vllm CUDA_CACHE_PATH=$C/cache/nv VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
mkdir -p $P1/logs
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
log "run.sh waiting for $A/gpu4.lock (repo $(cat $REPO/GIT_COMMIT))"
exec 9>"$A/gpu4.lock"
flock 9; log "holding $A/gpu4.lock"
[ -e $YIELD ] && { log "kshot3 needs GPU 4 ($YIELD): not starting"; exit 0; }
read -r USED <<< "$(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=memory.used --format=csv,noheader,nounits)"
while [ "${USED:-99999}" -ge 5000 ]; do sleep 60; read -r USED <<< "$(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=memory.used --format=csv,noheader,nounits)"; done
PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
setsid $PY /storage/wenwenw/envs/vllm_drc/bin/vllm serve $MODEL --served-model-name base --host 127.0.0.1 --port $PORT \
  --dtype bfloat16 --max-model-len 65536 --gpu-memory-utilization 0.92 --max-num-seqs 48 --enable-prefix-caching \
  --limit-mm-per-prompt '{"image":0,"video":0}' --enable-lora --max-lora-rank 64 --max-loras 1 \
  --lora-modules "stage1=$AD" > $P1/logs/vllm.log 2>&1 &
SP=$!
trap 'kill -TERM -- -$SP 2>/dev/null; sleep 10; kill -KILL -- -$SP 2>/dev/null' EXIT
T0=$(date +%s)
until curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
  kill -0 $SP 2>/dev/null || { log "ABORT: vLLM exited"; exit 7; }
  [ $(( $(date +%s) - T0 )) -lt 3600 ] || { log "ABORT: vLLM not ready"; exit 7; }
  sleep 10
done
log "planner START (server ready after $(( $(date +%s) - T0 )) s; adapter $AD)"
OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONPATH=$C/pylib:$C/repo DATAXP_SPELLING=multitool \
  DX_ORIG_SCRIPTS=/storage/wxu/rl_open/rl/harness/scripts CUDA_VISIBLE_DEVICES= \
  $CPY $SC/planner1.py --problems $C/gen/in/bench_problems.jsonl --subset $P1/pref1_subset.tsv \
  --base-url "http://127.0.0.1:$PORT/v1" --model stage1 --samples $P1/samples.json --out $P1/episodes.jsonl \
  --yield-file $YIELD > $P1/logs/planner.log 2>&1 &
PP=$!
while kill -0 $PP 2>/dev/null; do
  if [ -e $YIELD ]; then log "kshot3 needs GPU 4: stopping the planner"; kill -TERM $PP; sleep 30; kill -KILL $PP 2>/dev/null; break; fi
  sleep 60
done
wait $PP; RC=$?
kill -TERM -- -$SP 2>/dev/null; sleep 15; kill -KILL -- -$SP 2>/dev/null; trap - EXIT
flock -u 9; log "gpu4.lock released (planner rc $RC): $(grep -c . $P1/episodes.jsonl 2>/dev/null) problems in episodes.jsonl"
if grep -q PLANNER1_DONE $P1/logs/planner.log; then
  $CPY $SC/planner1_score.py --episodes $P1/episodes.jsonl --pref1 $P1/pref1_subset.tsv > $P1/score.txt 2>&1
  log "planner END: $(grep -E '^pooled' $P1/score.txt)"
fi
echo "PLANNER1_RUN_DONE"
