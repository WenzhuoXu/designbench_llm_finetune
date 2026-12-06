#!/bin/bash
# 27B B1 RL policy, held-out measurement on drc GPU 4 (coordinator 12-06 00:50; owner 12-06 00:45). Scope method and data.
# Order on GPU 4: round-3 eval (j3058) -> Qwen4 (j3061) -> this. Only the checkpoint step N is missing: it is written to
# $E/N.txt when the coordinator sends it (27B paused). Then, on the CPU while Qwen4 still runs:
#   fetch gdrive:dopt_backup/orchard/project/dopt_b1/run1/ckpt_gpg/global_step_N/actor (model shards + meta),
#   convert_verl_lora.py -> PEFT adapter (fp32, r/alpha from lora_train_meta.json),
#   merge_sft_adapter.py --expect-modules 496 -> $E/merged_gN (bf16 W + 2 * B A; key map checked on step 22: 496/496).
# Then GPU 4 (after the Qwen4 job logs "Qwen4 eval END" or an ABORT, gpu4.lock, GPU empty): one vLLM server (vllm_drc env,
# as the 9B evals) on the merged dir, max-model-len 65,536 (the base 27B's), max-num-seqs 24 (KV ~30 GB ~ 20 sequences at
# ~25k), prefix caching; measure_b27.sh with CONC 5 per family (20 episodes at once), seed 0; table; Drive backup.
set -uo pipefail
W=/home/wxu/dopt_9b; E=/storage/wxu/b27eval; Q=/storage/wxu/qwen4; LOG=$W/LOG.txt
PY=/storage/wenwenw/envs/vllm_drc/bin/python
SNAP=/storage/wxu/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
export HF_HOME=/storage/wxu/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=8 TMPDIR=$W/tmp
export VLLM_CACHE_ROOT=$W/cache/vllm CUDA_CACHE_PATH=$W/cache/nv VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
export TRITON_CACHE_DIR=$W/cache/triton TORCHINDUCTOR_CACHE_DIR=$W/cache/inductor
mkdir -p $E/logs
log() { echo "$(date '+%F %T') [b27] $*" | tee -a $LOG >> $E/logs/eval_b27.log; }
gpu_used() { nvidia-smi -i 4 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
gpu_free() { local u; u=$(gpu_used); while [ "${u:-99999}" -ge 5000 ]; do sleep 30; u=$(gpu_used); done; }
[ -s $SNAP/model.safetensors.index.json ] || { log "ABORT: 27B snapshot missing"; exit 2; }
log "waiting for $E/N.txt (27B checkpoint step)"
until [ -s $E/N.txt ]; do sleep 120; done
N=$(tr -dc 0-9 < $E/N.txt)
A=$E/ckpt/global_step_$N/actor; AD=$E/adapters/step$N; MERGED=$E/merged_g$N
if [ ! -s $A/model_world_size_4_rank_3.pt ]; then
  rclone copy gdrive:dopt_backup/orchard/project/dopt_b1/run1/ckpt_gpg/global_step_$N/actor $A \
    --include 'model_world_size_4_rank_*.pt' --include 'lora_train_meta.json' --include 'fsdp_config.json' \
    --contimeout 30s --timeout 600s --retries 5 >> $E/logs/ckpt_$N.log 2>&1 || { log "ABORT: fetch of global_step_$N failed"; exit 3; }
fi
$PY -I $E/src/convert_verl_lora.py $A $AD --base $SNAP 2>&1 | grep -v DeviceMesh | tail -1 >> $E/logs/convert_$N.log \
  || { log "ABORT: conversion of step $N failed"; exit 3; }
log "step $N: $(tail -1 $E/logs/convert_$N.log | cut -c1-300)"
if [ ! -s $MERGED/MERGE.json ]; then
  FREE=$(df -BG --output=avail /storage | tail -1 | tr -dc 0-9)
  [ "$FREE" -ge 60 ] || { log "ABORT: /storage has ${FREE} GB free, the merged 27B needs 52"; exit 4; }
  $PY -I $E/src/merge_sft_adapter.py --base $SNAP --adapter $AD --out $MERGED --expect-modules 496 > $E/logs/merge_$N.log 2>&1 \
    || { log "ABORT: merge failed ($E/logs/merge_$N.log)"; exit 4; }
fi
log "merged: $(tail -1 $E/logs/merge_$N.log | cut -c1-200)"
$PY -I $E/src/make_measure_b27.py $Q/code/measure_q4.sh $E/code/measure_b27.sh > /dev/null || { log "ABORT: measure script"; exit 5; }
log "waiting for the Qwen4 job to end"
until grep -qE 'Qwen4 eval END|ABORT' $Q/logs/eval_q4.log 2>/dev/null; do sleep 120; done
exec 9>"$W/gpu4.lock"
flock 9; sleep 10; gpu_free
log "holding $W/gpu4.lock for the 27B step-$N measurement"
PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
( unset PYTHONPATH LD_LIBRARY_PATH; exec setsid $PY -m vllm.entrypoints.openai.api_server --model $MERGED \
    --served-model-name b27rl --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 65536 \
    --gpu-memory-utilization 0.92 --max-num-seqs 24 --enable-prefix-caching \
    --limit-mm-per-prompt '{"image":0,"video":0}' ) > $E/logs/vllm_b27_g$N.log 2>&1 &
SP=$!
trap 'kill -TERM -- -$SP 2>/dev/null; sleep 10; kill -KILL -- -$SP 2>/dev/null' EXIT
T0=$(date +%s)
until curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"b27rl"'; do
  kill -0 $SP 2>/dev/null || { log "ABORT: vLLM exited ($(grep -iE 'error' $E/logs/vllm_b27_g$N.log | tail -2 | cut -c1-300))"; exit 25; }
  [ $(( $(date +%s) - T0 )) -lt 2700 ] || { log "ABORT: vLLM not ready in 45 min"; exit 25; }
  sleep 15
done
log "vLLM ready ($(( $(date +%s) - T0 )) s; $(grep -E 'GPU KV cache size|Maximum concurrency' $E/logs/vllm_b27_g$N.log | tail -2 | cut -c1-160 | tr '\n' ' '))"
N=$N MODEL=$MERGED URLS=http://127.0.0.1:$PORT/v1 CONC=5 SEED_PHASES=1 NO_BACKUP=1 \
  bash $E/code/measure_b27.sh >> $E/logs/measure_b27_g$N.log 2>&1
RC=$?
kill -TERM -- -$SP 2>/dev/null; sleep 15; kill -KILL -- -$SP 2>/dev/null
[ $RC -eq 0 ] && touch $E/meas_b27_g$N/EVAL_DONE
log "27B step-$N eval END rc=$RC ($(grep -E 'TABLE|done' $E/meas_b27_g$N/LOG.txt 2>/dev/null | tail -1 | cut -c1-160))"
exec 9>&-
~/bin/gbk.sh $E/meas_b27_g$N drc/storage/b27eval/meas_b27_g$N keep >> $E/logs/backup_b27.log 2>&1 && log "meas_b27_g$N backed up"
