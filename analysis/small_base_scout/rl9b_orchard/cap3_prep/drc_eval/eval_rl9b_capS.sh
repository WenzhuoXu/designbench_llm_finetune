#!/bin/bash
# eval_rl9b_capS.sh (12-09): eval_rl9b_cap1.sh with the stage as STAGE (cap2 N=44, cap3 N=68; "${STAGE}" below reads as the
# stage), measure script code/measure_rl9b_${STAGE}.sh (make_measure_capS.sh), seeds 0-2 in one session (SEED_PHASES "1 3":
# seed 0 of every family first, then seeds 1-2), and after the Drive backup the three-seed tables (seed3/run_seed3_capS.sh).
# 9B B1 RL ${STAGE} (stage 1 of the capability-staged recipe, from merged_run3 + fresh LoRA), held-out measurement on drc GPU 4
# (coordinator 12-08 20:35, item 7). The step-24 pipeline (eval_rl9b.sh, md5 d6b258b0) step for step; only the checkpoint source
# and the labels differ, so no ${STAGE} output carries a run2 name:
#   source   $E/expected/ckpt_capN.src (the Drive folder of global_step_N/actor that Orchard's gcopy_${STAGE}.sh chose: ${STAGE}'s
#            backup loop copy, or its own copy if the loop lagged > 30 min), md5s of the Orchard originals ckpt_capN.md5
#   paths    $E/ckpt_${STAGE}/global_step_N, adapters/${STAGE}_stepN, merged_capN, meas_rl9b_capN, logs/*_capN
#   measure  code/measure_rl9b_${STAGE}.sh = code/measure_rl9b.sh (1cf7984a) with labels only: arm b1${STAGE}_qwen35_9b_gN,
#            "9B B1 RL ${STAGE} (step N)", ${STAGE} ckpt path, Drive folder meas_rl9b_capN (diff in ${STAGE}_prep/eval/MEASURE_CAP.diff)
# Steps as eval_rl9b.sh: fetch + md5 vs Orchard originals; merged_run3 sha1 check; convert_verl_lora; merge (248 modules,
# key map dry run first); gpu4.lock, vLLM (max-model-len 131072, max-num-seqs 48, gpu-mem .90, prefix caching) as "rl9b";
# measure (CONC 10 per family, seed 0, ARMS sft); table vs cs3; Drive backup.
set -uo pipefail
W=/home/wxu/dopt_9b; E=$W/rl9beval; LOG=$W/LOG.txt
N=${N:?N unset}; STAGE=${STAGE:?STAGE (cap2 | cap3) unset}
PY=/storage/wenwenw/envs/vllm_drc/bin/python
R3M=/storage/wxu/dopt9b_tp/merged_run3
export HF_HOME=$W/hf HF_HUB_CACHE=$W/hf/hub HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=8 TMPDIR=$W/tmp
export VLLM_CACHE_ROOT=$W/cache/vllm CUDA_CACHE_PATH=$W/cache/nv VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
export TRITON_CACHE_DIR=$W/cache/triton TORCHINDUCTOR_CACHE_DIR=$W/cache/inductor
mkdir -p $E/logs
log() { echo "$(date '+%F %T') [rl9b ${STAGE}] $*" | tee -a $LOG >> $E/logs/eval_rl9b.log; }
gpu_used() { nvidia-smi -i 4 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
gpu_free() { local u; u=$(gpu_used); while [ "${u:-99999}" -ge 5000 ]; do sleep 30; u=$(gpu_used); done; }
A=$E/ckpt_${STAGE}/global_step_$N/actor; AD=$E/adapters/${STAGE}_step$N; MERGED=$E/merged_cap$N; MS=$E/meas_rl9b_cap$N
MD5=$E/expected/ckpt_cap$N.md5; SRCF=$E/expected/ckpt_cap$N.src
MEAS=$E/code/measure_rl9b_${STAGE}.sh; MEAS_MD5=$(cat $E/code/measure_rl9b_${STAGE}.sh.md5 2>/dev/null)
log "start: ${STAGE} step $N"
[ -s $MEAS ] && [ "$(md5sum < $MEAS | cut -d' ' -f1)" = "$MEAS_MD5" ] || { log "ABORT: $MEAS missing or changed"; exit 5; }
if ! (cd $A 2>/dev/null && md5sum -c --quiet $MD5 >/dev/null 2>&1); then
  SRCD=$(head -1 $SRCF 2>/dev/null); [ -n "$SRCD" ] || { log "ABORT: no source in $SRCF"; exit 3; }
  rclone copy $SRCD $A \
    --include 'model_world_size_4_rank_*.pt' --include 'lora_train_meta.json' --include 'fsdp_config.json' \
    --contimeout 30s --timeout 600s --retries 5 >> $E/logs/ckpt_cap$N.log 2>&1 || { log "ABORT: fetch of ${STAGE} global_step_$N failed"; exit 3; }
  (cd $A && md5sum -c --quiet $MD5) >> $E/logs/ckpt_cap$N.log 2>&1 \
    || { log "ABORT: ${STAGE} global_step_$N files differ from the Orchard originals ($E/logs/ckpt_cap$N.log)"; exit 3; }
fi
log "${STAGE} step $N fetched ($(head -1 $SRCF)), md5 = Orchard originals"
(cd $R3M && sha1sum -c --quiet $E/expected/merged_run3.SHA1SUMS) > $E/logs/merged_run3_check.log 2>&1 \
  || { log "ABORT: $R3M differs from Orchard's merged_run3 ($E/logs/merged_run3_check.log)"; exit 4; }
log "merged_run3 on drc = Orchard's (4 shards + index sha1)"
$PY -I $E/src/convert_verl_lora.py $A $AD --base $R3M 2>&1 | grep -v DeviceMesh | tail -1 > $E/logs/convert_cap$N.log
[ -s $AD/adapter_model.safetensors ] || { log "ABORT: conversion of ${STAGE} step $N failed ($E/logs/convert_cap$N.log)"; exit 3; }
log "${STAGE} step $N: $(tail -1 $E/logs/convert_cap$N.log | cut -c1-300)"
if [ ! -s $MERGED/MERGE.json ]; then
  $PY -I $E/src/merge_sft_adapter.py --base $R3M --adapter $AD --out $MERGED --expect-modules 248 --dry-run > $E/logs/mapcheck_cap$N.log 2>&1 \
    || { log "ABORT: key map of ${STAGE} step $N onto merged_run3 failed ($E/logs/mapcheck_cap$N.log)"; exit 4; }
  log "key map: $(tail -1 $E/logs/mapcheck_cap$N.log | cut -c1-200)"
  FREE=$(df -BG --output=avail $E | tail -1 | tr -dc 0-9)
  [ "$FREE" -ge 25 ] || { log "ABORT: $E has ${FREE} GB free, the merged 9B needs 19"; exit 4; }
  $PY -I $E/src/merge_sft_adapter.py --base $R3M --adapter $AD --out $MERGED --expect-modules 248 > $E/logs/merge_cap$N.log 2>&1 \
    || { log "ABORT: merge failed ($E/logs/merge_cap$N.log)"; exit 4; }
fi
log "merged: $(tail -1 $E/logs/merge_cap$N.log | cut -c1-200)"
exec 9>"$W/gpu4.lock"
flock 9; sleep 10; gpu_free
log "holding $W/gpu4.lock for the 9B RL ${STAGE} step-$N measurement"
PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
( unset PYTHONPATH LD_LIBRARY_PATH; exec setsid $PY -m vllm.entrypoints.openai.api_server --model $MERGED \
    --served-model-name rl9b --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 131072 \
    --gpu-memory-utilization 0.90 --max-num-seqs 48 --enable-prefix-caching \
    --limit-mm-per-prompt '{"image":0,"video":0}' ) > $E/logs/vllm_rl9b_cap$N.log 2>&1 &
SP=$!
trap 'kill -TERM -- -$SP 2>/dev/null; sleep 10; kill -KILL -- -$SP 2>/dev/null' EXIT
T0=$(date +%s)
until curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"rl9b"'; do
  kill -0 $SP 2>/dev/null || { log "ABORT: vLLM exited ($(grep -iE 'error' $E/logs/vllm_rl9b_cap$N.log | tail -2 | cut -c1-300))"; exit 25; }
  [ $(( $(date +%s) - T0 )) -lt 1800 ] || { log "ABORT: vLLM not ready in 30 min"; exit 25; }
  sleep 10
done
log "vLLM ready ($(( $(date +%s) - T0 )) s; $(grep -E 'GPU KV cache size|Maximum concurrency' $E/logs/vllm_rl9b_cap$N.log | tail -2 | cut -c1-160 | tr '\n' ' '))"
N=$N M=$MS MERGED=$MERGED URLS=http://127.0.0.1:$PORT/v1 CONC=10 SEED_PHASES="1 3" ARMS=sft NO_BACKUP=1 \
  bash $MEAS >> $E/logs/measure_rl9b_cap$N.log 2>&1
RC=$?
kill -TERM -- -$SP 2>/dev/null; sleep 15; kill -KILL -- -$SP 2>/dev/null
[ $RC -eq 0 ] && touch $MS/EVAL_DONE
log "9B RL ${STAGE} step-$N eval END rc=$RC ($(grep -E 'TABLE|done' $MS/LOG.txt 2>/dev/null | tail -1 | cut -c1-160))"
exec 9>&-
~/bin/gbk.sh $MS drc/home/dopt_9b/rl9beval/meas_rl9b_cap$N keep >> $E/logs/backup_rl9b.log 2>&1 && log "meas_rl9b_cap$N backed up"
[ $RC -eq 0 ] || exit $RC
STAGE=$STAGE bash $E/seed3/run_seed3_capS.sh >> $E/logs/seed3_$STAGE.log 2>&1
log "three-seed tables: rc=$? ($MS/seed3_*.md)"
~/bin/gbk.sh $MS drc/home/dopt_9b/rl9beval/meas_rl9b_cap$N keep >> $E/logs/backup_rl9b.log 2>&1
