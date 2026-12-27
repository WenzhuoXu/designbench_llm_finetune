#!/bin/bash
# T1pub held-out added seeds (coordinator 12-27): cs3 on seeds 3..K-1, served exactly as its stored seeds 0-2 reading
# (/home/wxu/dopt_9b/t1pub/code/eval_cs3_t1pub.sh, 12-13): one vLLM on 127.0.0.1, base Qwen3.5-9B @ c2022362 as "base"
# + run3/final (sha1 072eadbc1d5d) as LoRA module "sft9b_r3", bf16, max-model-len 131072, gpu-mem .75, max-num-seqs 48,
# prefix caching; client = t1pub/code/measure_t1pub.sh unchanged (harness t1pub/repo, ngspice stack t1pub/stack).
# The stored seeds 0-2 episodes are copied into the new output tree; dopt.cli llm --seeds K skips finished episodes,
# so only seeds 3..K-1 run. Usage: K=6 bash seeds_t1pub_cs3.sh   (run detached; GPU 4 only)
set -uo pipefail
K=${K:?K}
W=/home/wxu/dopt_9b; T=$W/t1pub; D=/storage/wxu/done_c2; M=$D/seeds_t1pub/meas_cs3
PY=/storage/wenwenw/envs/vllm_drc/bin/python
MODEL=$W/hf/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
RUN=$W/run3
mkdir -p $M/logs $M/runs/sft/episodes_T1pub/cs3_qwen35_9b $D/cache
export HF_HOME=$W/hf HF_HUB_CACHE=$W/hf/hub HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=8 TMPDIR=$M/tmp
export VLLM_CACHE_ROOT=$D/cache/vllm CUDA_CACHE_PATH=$D/cache/nv VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
export TRITON_CACHE_DIR=$D/cache/triton TORCHINDUCTOR_CACHE_DIR=$D/cache/inductor XDG_CACHE_HOME=$D/cache/xdg
export DOPT_AGFEAS=$T/stack/agfeas AGF_TMP=$M/tmp/agf; mkdir -p $AGF_TMP
log() { echo "$(date '+%F %T') [seeds cs3] $*" | tee -a $M/RUN_LOG.txt; }
NAME=$(nvidia-smi -i ${CUDA_VISIBLE_DEVICES:?} --query-gpu=name --format=csv,noheader)
case "$NAME" in *"RTX PRO 6000"*) ;; *) log "ABORT: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES is '$NAME', not GPU 4"; exit 2 ;; esac
ASHA=$(sha1sum < $RUN/final/adapter_model.safetensors | cut -c1-12)
[ "$ASHA" = 072eadbc1d5d ] || { log "ABORT: run3/final sha1 $ASHA"; exit 4; }
(cd $T && md5sum -c --quiet code/MD5SUMS) || { log "ABORT: t1pub/code/MD5SUMS mismatch"; exit 4; }
SRC=$T/meas_cs3/runs/sft/episodes_T1pub/cs3_qwen35_9b
for f in $SRC/T1pub_*__s[012].jsonl; do [ -s $M/runs/sft/episodes_T1pub/cs3_qwen35_9b/$(basename $f) ] || cp -p $f $M/runs/sft/episodes_T1pub/cs3_qwen35_9b/; done
log "stored seeds 0-2: $(ls $M/runs/sft/episodes_T1pub/cs3_qwen35_9b/*__s[012].jsonl | wc -l) episodes copied from $SRC"
exec 9>$W/gpu4.lock; flock -n 9 || { log "ABORT: gpu4.lock held"; exit 2; }
PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
( unset PYTHONPATH LD_LIBRARY_PATH; exec setsid $PY -m vllm.entrypoints.openai.api_server --model $MODEL \
    --served-model-name base --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 131072 \
    --gpu-memory-utilization 0.75 --max-num-seqs 48 --enable-prefix-caching \
    --limit-mm-per-prompt '{"image":0,"video":0}' \
    --enable-lora --max-lora-rank 64 --max-loras 1 --lora-modules "sft9b_r3=$RUN/final" ) > $M/logs/vllm.log 2>&1 &
SP=$!
trap 'kill -TERM -- -$SP 2>/dev/null; sleep 10; kill -KILL -- -$SP 2>/dev/null' EXIT
T0=$(date +%s)
until curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"sft9b_r3"'; do
  kill -0 $SP 2>/dev/null || { log "ABORT: vLLM exited ($(grep -iE 'error' $M/logs/vllm.log | tail -2))"; exit 25; }
  [ $(( $(date +%s) - T0 )) -lt 1800 ] || { log "ABORT: vLLM not ready in 30 min"; exit 25; }
  sleep 10
done
log "vLLM ready ($(( $(date +%s) - T0 )) s) on 127.0.0.1:$PORT; seeds 0-$((K-1)), CONC 12"
T1=$(date +%s)
URLS=http://127.0.0.1:$PORT/v1 ADAPTER=$RUN/final CONC=12 SEED_PHASES=$K ARMS=sft NO_BACKUP=1 M=$M FAMS=T1pub \
  PF_T1pub=$T/data/heldout.jsonl bash $T/code/measure_t1pub.sh >> $M/logs/measure.log 2>&1
RC=$?
log "measurement END rc=$RC after $(( $(date +%s) - T1 )) s ($(grep -E 'verify|done' $M/LOG.txt | tail -1 | cut -c1-160))"
exit $RC
