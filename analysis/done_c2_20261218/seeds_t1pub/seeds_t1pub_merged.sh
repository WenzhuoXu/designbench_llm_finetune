#!/bin/bash
# T1pub held-out added seeds (coordinator 12-27): one merged-weight 9B line on seeds 3..K-1, served as its stored
# seeds 0-2 reading on Orchard (fcr1_prep/eval_fcr1.sh, pkb1 eval): plain vLLM on the bf16 merged checkpoint, served
# name rl9b, 127.0.0.1, bf16, max-model-len 131072, gpu-mem .90, max-num-seqs 64, prefix caching; client
# measure_seeds.sh = measure_base.sh with NS from the caller (harness 55159df = Orchard harness_rs1, T1pub stack,
# contract of rs1_prep/measure_orch_rs1.sh), problem file data/T1pub.jsonl (sha256 1c4d2be3, as the stored reading).
# The merged checkpoint is the Drive copy of Orchard dopt_b1_9b/<NAME> (fetch_merged.sh, md5-checked).
# Stored seeds 0-2 are copied in; --seeds K skips finished episodes.
# GPU handoff: the line starts once HANDOFF_FILE exists (the previous line's client has ended) and GPU 4 is empty;
# HANDOFF_KILL (optional) names the previous line's server command line, stopped here (my own process). This line
# stops its own server when its client ends ($M/state/T1pub.done) and the replay verify goes on on the CPU.
# Usage: K=6 HANDOFF_FILE=... [HANDOFF_KILL=...] bash seeds_t1pub_merged.sh NAME METHOD STORED_EPDIR "ACTOR" "CKPT"
set -uo pipefail
K=${K:?K}; NAME=$1; METHOD=$2; STORED=$3; ACTOR=$4; CKPT=$5
D=/storage/wxu/done_c2; C=$D/code; MD=$D/models/$NAME; M=$D/seeds_t1pub/meas_$METHOD
PY=/storage/wenwenw/envs/vllm_drc/bin/python
mkdir -p $M/logs $M/runs/episodes_T1pub/$METHOD $D/cache
LOG=$M/RUN_LOG.txt
log() { echo "$(date '+%F %T') [seeds $METHOD] $*" | tee -a $LOG; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=8 TMPDIR=$M/tmp
export HF_HOME=$D/cache/hf TRITON_CACHE_DIR=$D/cache/triton TORCHINDUCTOR_CACHE_DIR=$D/cache/inductor
export VLLM_CACHE_ROOT=$D/cache/vllm CUDA_CACHE_PATH=$D/cache/nv VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
export XDG_CACHE_HOME=$D/cache/xdg FLASHINFER_WORKSPACE_BASE=$D/cache/flashinfer
mkdir -p $TMPDIR
export CUDA_VISIBLE_DEVICES=4
NAMEG=$(nvidia-smi -i 4 --query-gpu=name --format=csv,noheader)
case "$NAMEG" in *"RTX PRO 6000"*) ;; *) log "ABORT: GPU 4 is '$NAMEG'"; exit 2 ;; esac
for f in $STORED/T1pub_*__s[012].jsonl; do [ -s $M/runs/episodes_T1pub/$METHOD/$(basename $f) ] || cp -p $f $M/runs/episodes_T1pub/$METHOD/; done
log "stored seeds 0-2: $(ls $M/runs/episodes_T1pub/$METHOD/*__s[012].jsonl | wc -l) episodes copied from $STORED"
until [ -f $MD/.md5ok ]; do sleep 60; done
[ -s $MD/config.json ] && [ -s $MD/MERGE.json ] || { log "ABORT: $MD incomplete"; exit 4; }
# ---- the card
until [ -f "${HANDOFF_FILE:?}" ]; do sleep 60; done
if [ -n "${HANDOFF_KILL:-}" ]; then
  pkill -u $(id -u) -TERM -f -- "$HANDOFF_KILL" && log "previous line's client ended; its server stopped"
fi
gpu_used() { nvidia-smi -i 4 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
T0=$(date +%s); until [ "$(gpu_used)" -lt 3000 ]; do sleep 20; [ $(( $(date +%s) - T0 )) -lt 900 ] || { log "ABORT: GPU 4 not free ($(gpu_used) MiB)"; exit 2; }; done
log "GPU 4 free ($(gpu_used) MiB); starting server"
PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
( unset PYTHONPATH LD_LIBRARY_PATH; export PATH=$(dirname $PY):$PATH
  exec setsid $PY -m vllm.entrypoints.openai.api_server --model $MD \
    --served-model-name rl9b --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 131072 \
    --gpu-memory-utilization 0.90 --max-num-seqs 64 --enable-prefix-caching \
    --limit-mm-per-prompt '{"image":0,"video":0}' ) > $M/logs/vllm.log 2>&1 &
SP=$!; MP=""
stop_srv() { kill -TERM -- -$SP 2>/dev/null; sleep 15; kill -KILL -- -$SP 2>/dev/null; }
stop_all() { [ -n "$MP" ] && kill -TERM -- -$MP 2>/dev/null; stop_srv; [ -n "$MP" ] && kill -KILL -- -$MP 2>/dev/null; }
trap 'stop_all' EXIT
trap 'log "TERM: stopped (a rerun resumes)"; exit 75' TERM INT
T0=$(date +%s)
until curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"rl9b"'; do
  kill -0 $SP 2>/dev/null || { log "ABORT: vLLM exited ($(grep -iE 'error' $M/logs/vllm.log | tail -2 | cut -c1-300))"; exit 25; }
  [ $(( $(date +%s) - T0 )) -lt 1800 ] || { log "ABORT: vLLM not ready in 30 min"; exit 25; }
  sleep 10
done
log "vLLM ready ($(( $(date +%s) - T0 )) s) on 127.0.0.1:$PORT; seeds 0-$((K-1)), CONC 12"
T1=$(date +%s)
M=$M URLS=http://127.0.0.1:$PORT/v1 TOKENIZER=$MD ARM_METHOD=$METHOD ARM_ACTOR="$ACTOR" ARM_CKPT="$CKPT" \
  FAMS=T1pub CONC=12 NS=$K PF_T1pub=$D/data/T1pub.jsonl setsid bash $C/measure_seeds.sh >> $M/logs/measure.log 2>&1 &
MP=$!
SRV=1
while kill -0 $MP 2>/dev/null; do
  if [ $SRV = 1 ] && [ -f $M/state/T1pub.done ]; then
    log "client ended after $(( $(date +%s) - T1 )) s; server stopped, GPU 4 released (verify continues on the CPU)"
    stop_srv; SRV=0; touch $M/GPU_RELEASED
  fi
  sleep 30
done
wait $MP; RC=$?
[ $SRV = 1 ] && stop_srv; touch $M/GPU_RELEASED
trap - EXIT
log "measurement END rc=$RC after $(( $(date +%s) - T1 )) s ($(tail -1 $M/LOG.txt 2>/dev/null | cut -c1-200))"
exit $RC
