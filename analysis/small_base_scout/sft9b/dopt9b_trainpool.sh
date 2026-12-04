#!/bin/bash
# 9B line decision 3 (coordinator 12-04 09:12): SFT-9B episodes on the v4 TRAIN problems (50 per family, seed 0), the
# prefix-pool source for RL (the role the base-27B train episodes had for B1 pool_v1: initial states + own-policy
# prefixes). drc GPU 4 only; starts when the stage-5 job (dopt9b_sft_v2c.sh) releases $W/gpu4.lock.
# Settings as the seed-0 heldout measurement (dopt9b_measure.sh): format v2, B 40, thinking force-closed at 8,000,
# answer cap 1,024, max-model-len 131072, sampling T 1.0 / top-p .95 / top-k 20 / presence 1.5, method cs1_qwen35_9b,
# vLLM on 127.0.0.1 serving the adapter run1e1c/final as the LoRA module "sft9b".
# One client over the four train files concatenated in the order T4, T1, T3, T2 (slowest solver families first): one
# pool of CONC episodes refilled in that order keeps the GPU at CONC sequences until the last wave. CONC 72: the
# heldout run had 2,090,983 KV tokens, ~23k per running sequence at 40 sequences (KV 40-46%), so 72 sequences take
# ~80%; per-sequence generation speed there was ~26 tok/s at 20-24 running and ~22 at 35-44.
# Per-decision checkpoints: a restarted client resumes partial episodes. Output $P/runs/sft/episodes/cs1_qwen35_9b/.
set -uo pipefail
W=/home/wxu/dopt_9b; P=$W/trainpool
H=$W/repo_meas
PY=/storage/wenwenw/envs/vllm_drc/bin/python
SOLV=/storage/wxu/dopt/solvers
V4=/storage/wxu/dopt/data/families/v4
REV=c202236235762e1c871ad0ccb60c8ee5ba337b9a
MODEL=$W/hf/hub/models--Qwen--Qwen3.5-9B/snapshots/$REV
ADAPTER=$W/run1e1c/final
CONC=${CONC:-72}
FAMS="T4 T1 T3 T2"
SAMPLING="--temperature 1.0 --top-p 0.95 --top-k 20 --presence-penalty 1.5"
export HF_HOME=$W/hf HF_HUB_CACHE=$W/hf/hub HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=8 TMPDIR=$W/tmp
export VLLM_CACHE_ROOT=$W/cache/vllm CUDA_CACHE_PATH=$W/cache/nv VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
export TRITON_CACHE_DIR=$W/cache/triton TORCHINDUCTOR_CACHE_DIR=$W/cache/inductor
mkdir -p $P/logs $P/state $P/runs/sft/episodes $W/tmp
log() { echo "$(date '+%F %T') $*" | tee -a $P/LOG.txt >> $W/LOG.txt; }
gpu_used() { nvidia-smi -i 4 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
gpu_free() { local u; u=$(gpu_used); while [ "${u:-99999}" -ge 5000 ]; do sleep 30; u=$(gpu_used); done; }
exec 9>"$W/gpu4.lock"
flock 9; sleep 10; gpu_free
log "dopt9b_trainpool.sh holding $W/gpu4.lock; GPU 4 used $(gpu_used) MiB"
[ -f $ADAPTER/adapter_config.json ] || { log "ABORT: adapter $ADAPTER missing"; exit 4; }
ASHA=$(sha1sum < $ADAPTER/adapter_model.safetensors | cut -c1-12)

# ---- problems: the four v4 train files in the order T4, T1, T3, T2; solver check per family (as the measurement)
( export DOPT_CODE=$H; source $SOLV/env.sh; export PYTHONPATH=$H
  : > $P/problems_train.jsonl
  for F in $FAMS; do
    [ -s $V4/$F/train.jsonl ] || { log "ABORT: $V4/$F/train.jsonl missing"; exit 2; }
    if [ ! -f $P/state/$F.checked ]; then
      $DOPT_PY -m dopt.solver_check $V4/$F/train.jsonl --per source --n 1 --out $P/state/$F.check.json > $P/logs/$F.check.log 2>&1 \
        || { log "ABORT: $F solver check failed ($P/logs/$F.check.log)"; exit 2; }
      touch $P/state/$F.checked
    fi
    cat $V4/$F/train.jsonl >> $P/problems_train.jsonl
    log "$F: $V4/$F/train.jsonl ($(wc -l < $V4/$F/train.jsonl) problems, sha256 $(sha256sum < $V4/$F/train.jsonl | cut -c1-16)), solver check exact"
  done ) || exit 2

# ---- vLLM
PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
( unset PYTHONPATH LD_LIBRARY_PATH; exec setsid $PY -m vllm.entrypoints.openai.api_server --model $MODEL \
    --served-model-name base --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 131072 \
    --gpu-memory-utilization 0.90 --max-num-seqs $CONC --enable-prefix-caching \
    --limit-mm-per-prompt '{"image":0,"video":0}' \
    --enable-lora --max-lora-rank 64 --max-loras 1 --lora-modules "sft9b=$ADAPTER" ) > $P/logs/vllm.log 2>&1 &
SP=$!
trap 'kill -TERM -- -$SP 2>/dev/null; sleep 10; kill -KILL -- -$SP 2>/dev/null' EXIT
T0=$(date +%s)
until curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"sft9b"'; do
  kill -0 $SP 2>/dev/null || { log "ABORT: vLLM exited ($(grep -iE 'error' $P/logs/vllm.log | tail -2))"; exit 25; }
  [ $(( $(date +%s) - T0 )) -lt 1800 ] || { log "ABORT: vLLM not ready in 30 min"; exit 25; }
  sleep 10
done
log "vLLM ready ($(( $(date +%s) - T0 )) s, port $PORT); $(grep -E 'KV cache size' $P/logs/vllm.log | tail -1 | sed 's/.*\] //')"

# ---- episodes (up to 3 client restarts; finished episodes are skipped, partial ones resume)
export DOPT_CODE=$H; source $SOLV/env.sh; export PYTHONPATH=$H
log "train-pool episodes START: $(wc -l < $P/problems_train.jsonl) problems x seed 0, CONC $CONC, adapter $ADAPTER (sha1 $ASHA)"
RC=1
for TRY in 1 2 3; do
  $DOPT_PY -m dopt.cli llm --problems $P/problems_train.jsonl --base-url http://127.0.0.1:$PORT/v1 --model sft9b \
    --tokenizer $MODEL --method cs1_qwen35_9b --actor-id "Qwen/Qwen3.5-9B@c2022362+run1e1c-adapter@$ASHA" \
    --checkpoint "$ADAPTER sha1 $ASHA r/alpha 64 32" --seeds 1 --concurrency $CONC --think-budget 8000 --answer-cap 1024 \
    --max-model-len 131072 $SAMPLING --no-token-ids --out $P/runs/sft/episodes >> $P/logs/client.log 2>&1
  RC=$?
  n=$(ls $P/runs/sft/episodes/cs1_qwen35_9b/*.jsonl 2>/dev/null | wc -l)
  log "client try $TRY exit $RC: $n finished episodes"
  [ $RC -eq 0 ] && [ $n -ge $(wc -l < $P/problems_train.jsonl) ] && break
done
kill -TERM -- -$SP 2>/dev/null; sleep 15; kill -KILL -- -$SP 2>/dev/null

$DOPT_PY -m dopt.cli verify --episodes $P/runs/sft/episodes --problems $P/problems_train.jsonl --workers 16 \
  --out $P/runs/sft/verify.json > $P/logs/verify.log 2>&1
$DOPT_PY -m dopt.cli score --episodes $P/runs/sft/episodes --out $P/runs/sft/score.json >> $P/logs/verify.log 2>&1
log "verify: $(head -c 160 $P/runs/sft/verify.json | tr -d '\n')"
~/bin/gbk.sh $P drc/home/dopt_9b/trainpool keep >> $P/logs/backup.log 2>&1 && log "backed up to gdrive:dopt_backup/drc/home/dopt_9b/trainpool"
[ $RC -eq 0 ] && touch $P/DONE
log "dopt9b_trainpool.sh done (rc $RC)"
