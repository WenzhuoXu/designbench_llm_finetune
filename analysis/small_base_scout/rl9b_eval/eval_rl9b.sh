#!/bin/bash
# 9B B1 RL policy (run2), held-out measurement on drc GPU 4 (coordinator 12-07 12:25). Scope method and data.
# N = run2's checkpoint step (env). Steps:
#   1. fetch gdrive:dopt_backup/orchard/project/dopt_b1_9b/run2/ckpt_gpg/global_step_N/actor (model shards, LoRA meta,
#      fsdp_config) and check the md5s taken from the Orchard originals ($E/expected/ckpt_gN.md5);
#   2. check drc's merged_run3 (/storage/wxu/dopt9b_tp/merged_run3, merged on trace) against the Orchard copy the RL run
#      trained from ($E/expected/merged_run3.SHA1SUMS: the 4 shards + index; equal on trace and Orchard);
#   3. convert_verl_lora.py (the 27B converter: rank blocks concatenated, '.default' dropped) -> PEFT adapter;
#   4. merge_sft_adapter.py --dry-run --expect-modules 248 on merged_run3 (key map onto the 9B modules), then the merge:
#      bf16( fp32(W_merged_run3) + (128/64) B A ) -> $E/merged_gN (the trainer's own weight sync merges the same way);
#   5. gpu4.lock, vLLM (vllm_drc env, as the cs3 eval: max-model-len 131072, max-num-seqs 48, gpu-mem .90, prefix caching)
#      on the merged dir as "rl9b"; measure_rl9b.sh (from dopt9b_measure_r3.sh) with CONC 10 per family, seed 0;
#   6. table (dopt.rescore + meas_table.py, ref cs3), Drive backup.
set -uo pipefail
W=/home/wxu/dopt_9b; E=$W/rl9beval; LOG=$W/LOG.txt
N=${N:?N unset}
PY=/storage/wenwenw/envs/vllm_drc/bin/python
R3M=/storage/wxu/dopt9b_tp/merged_run3
export HF_HOME=$W/hf HF_HUB_CACHE=$W/hf/hub HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=8 TMPDIR=$W/tmp
export VLLM_CACHE_ROOT=$W/cache/vllm CUDA_CACHE_PATH=$W/cache/nv VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
export TRITON_CACHE_DIR=$W/cache/triton TORCHINDUCTOR_CACHE_DIR=$W/cache/inductor
mkdir -p $E/logs
log() { echo "$(date '+%F %T') [rl9b] $*" | tee -a $LOG >> $E/logs/eval_rl9b.log; }
gpu_used() { nvidia-smi -i 4 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
gpu_free() { local u; u=$(gpu_used); while [ "${u:-99999}" -ge 5000 ]; do sleep 30; u=$(gpu_used); done; }
A=$E/ckpt/global_step_$N/actor; AD=$E/adapters/step$N; MERGED=$E/merged_g$N
log "start: run2 step $N"
if ! (cd $A 2>/dev/null && md5sum -c --quiet $E/expected/ckpt_g$N.md5 >/dev/null 2>&1); then
  rclone copy gdrive:dopt_backup/orchard/project/dopt_b1_9b/run2/ckpt_gpg/global_step_$N/actor $A \
    --include 'model_world_size_4_rank_*.pt' --include 'lora_train_meta.json' --include 'fsdp_config.json' \
    --contimeout 30s --timeout 600s --retries 5 >> $E/logs/ckpt_$N.log 2>&1 || { log "ABORT: fetch of global_step_$N failed"; exit 3; }
  (cd $A && md5sum -c --quiet $E/expected/ckpt_g$N.md5) >> $E/logs/ckpt_$N.log 2>&1 \
    || { log "ABORT: global_step_$N files differ from the Orchard originals ($E/logs/ckpt_$N.log)"; exit 3; }
fi
log "step $N fetched, md5 = Orchard originals"
(cd $R3M && sha1sum -c --quiet $E/expected/merged_run3.SHA1SUMS) > $E/logs/merged_run3_check.log 2>&1 \
  || { log "ABORT: $R3M differs from Orchard's merged_run3 ($E/logs/merged_run3_check.log)"; exit 4; }
log "merged_run3 on drc = Orchard's (4 shards + index sha1)"
$PY -I $E/src/convert_verl_lora.py $A $AD --base $R3M 2>&1 | grep -v DeviceMesh | tail -1 > $E/logs/convert_$N.log
[ -s $AD/adapter_model.safetensors ] || { log "ABORT: conversion of step $N failed ($E/logs/convert_$N.log)"; exit 3; }
log "step $N: $(tail -1 $E/logs/convert_$N.log | cut -c1-300)"
if [ ! -s $MERGED/MERGE.json ]; then
  $PY -I $E/src/merge_sft_adapter.py --base $R3M --adapter $AD --out $MERGED --expect-modules 248 --dry-run > $E/logs/mapcheck_$N.log 2>&1 \
    || { log "ABORT: key map of step $N onto merged_run3 failed ($E/logs/mapcheck_$N.log)"; exit 4; }
  log "key map: $(tail -1 $E/logs/mapcheck_$N.log | cut -c1-200)"
  FREE=$(df -BG --output=avail $E | tail -1 | tr -dc 0-9)
  [ "$FREE" -ge 25 ] || { log "ABORT: $E has ${FREE} GB free, the merged 9B needs 19"; exit 4; }
  $PY -I $E/src/merge_sft_adapter.py --base $R3M --adapter $AD --out $MERGED --expect-modules 248 > $E/logs/merge_$N.log 2>&1 \
    || { log "ABORT: merge failed ($E/logs/merge_$N.log)"; exit 4; }
fi
log "merged: $(tail -1 $E/logs/merge_$N.log | cut -c1-200)"
$PY -I $E/src/make_measure_rl9b.py $W/code_r3/dopt9b_measure_r3.sh $E/code/measure_rl9b.sh > /dev/null || { log "ABORT: measure script"; exit 5; }
exec 9>"$W/gpu4.lock"
flock 9; sleep 10; gpu_free
log "holding $W/gpu4.lock for the 9B RL step-$N measurement"
PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
( unset PYTHONPATH LD_LIBRARY_PATH; exec setsid $PY -m vllm.entrypoints.openai.api_server --model $MERGED \
    --served-model-name rl9b --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 131072 \
    --gpu-memory-utilization 0.90 --max-num-seqs 48 --enable-prefix-caching \
    --limit-mm-per-prompt '{"image":0,"video":0}' ) > $E/logs/vllm_rl9b_g$N.log 2>&1 &
SP=$!
trap 'kill -TERM -- -$SP 2>/dev/null; sleep 10; kill -KILL -- -$SP 2>/dev/null' EXIT
T0=$(date +%s)
until curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"rl9b"'; do
  kill -0 $SP 2>/dev/null || { log "ABORT: vLLM exited ($(grep -iE 'error' $E/logs/vllm_rl9b_g$N.log | tail -2 | cut -c1-300))"; exit 25; }
  [ $(( $(date +%s) - T0 )) -lt 1800 ] || { log "ABORT: vLLM not ready in 30 min"; exit 25; }
  sleep 10
done
log "vLLM ready ($(( $(date +%s) - T0 )) s; $(grep -E 'GPU KV cache size|Maximum concurrency' $E/logs/vllm_rl9b_g$N.log | tail -2 | cut -c1-160 | tr '\n' ' '))"
N=$N MERGED=$MERGED URLS=http://127.0.0.1:$PORT/v1 CONC=10 SEED_PHASES=1 ARMS=sft NO_BACKUP=1 \
  bash $E/code/measure_rl9b.sh >> $E/logs/measure_rl9b_g$N.log 2>&1
RC=$?
kill -TERM -- -$SP 2>/dev/null; sleep 15; kill -KILL -- -$SP 2>/dev/null
[ $RC -eq 0 ] && touch $E/meas_rl9b_g$N/EVAL_DONE
log "9B RL step-$N eval END rc=$RC ($(grep -E 'TABLE|done' $E/meas_rl9b_g$N/LOG.txt 2>/dev/null | tail -1 | cut -c1-160))"
exec 9>&-
~/bin/gbk.sh $E/meas_rl9b_g$N drc/home/dopt_9b/rl9beval/meas_rl9b_g$N keep >> $E/logs/backup_rl9b.log 2>&1 && log "meas_rl9b_g$N backed up"
