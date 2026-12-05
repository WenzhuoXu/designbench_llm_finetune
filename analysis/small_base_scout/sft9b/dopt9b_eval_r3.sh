#!/bin/bash
# Round-3 seed-0 heldout evaluation on drc GPU 4 (coordinator 12-05 09:33): waits for the round-3 job (j2968) to
# release $W/gpu4.lock with run3/DONE; first copies run3/final to Drive (gbk.sh, md5-checked) and writes the marker
# gdrive:dopt_backup/drc/home/dopt_9b/run3/READY (adapter sha1) for the Orchard merge job (merge_run3_orchard.sh), in
# the background on the CPU; then one vLLM server (127.0.0.1) serving the base as "base" and run3/final as the LoRA
# module "sft9b_r3", dopt9b_measure_r3.sh with the SFT arm only (CONC 10 per family, as rounds 1-2); base, r1, r2 reused.
set -uo pipefail
W=/home/wxu/dopt_9b
PY=/storage/wenwenw/envs/vllm_drc/bin/python
REV=c202236235762e1c871ad0ccb60c8ee5ba337b9a
MODEL=$W/hf/hub/models--Qwen--Qwen3.5-9B/snapshots/$REV
RUN=$W/run3; LOG=$W/LOG.txt
export HF_HOME=$W/hf HF_HUB_CACHE=$W/hf/hub HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=8 TMPDIR=$W/tmp
export VLLM_CACHE_ROOT=$W/cache/vllm CUDA_CACHE_PATH=$W/cache/nv VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
export TRITON_CACHE_DIR=$W/cache/triton TORCHINDUCTOR_CACHE_DIR=$W/cache/inductor
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
gpu_used() { nvidia-smi -i 4 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
gpu_free() { local u; u=$(gpu_used); while [ "${u:-99999}" -ge 5000 ]; do sleep 30; u=$(gpu_used); done; }
until [ -e $RUN/DONE ] && [ -e $RUN/final/adapter_model.safetensors ]; do sleep 60; done
ASHA=$(sha1sum < $RUN/final/adapter_model.safetensors | cut -d' ' -f1)
( ~/bin/gbk.sh $RUN/final drc/home/dopt_9b/run3/final keep >> $W/logs/backup_run3.log 2>&1     && echo $ASHA | rclone rcat gdrive:dopt_backup/drc/home/dopt_9b/run3/READY --contimeout 20s --timeout 120s     && log "run3/final backed up (gdrive:dopt_backup/drc/home/dopt_9b/run3/final, READY sha1 ${ASHA:0:12})"     || log "run3/final Drive backup FAILED (logs/backup_run3.log)" ) &
exec 9>"$W/gpu4.lock"
flock 9; sleep 10; gpu_free
log "dopt9b_eval_r3.sh holding $W/gpu4.lock; round-3 adapter $RUN/final sha1 ${ASHA:0:12}"
PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
( unset PYTHONPATH LD_LIBRARY_PATH; exec setsid $PY -m vllm.entrypoints.openai.api_server --model $MODEL \
    --served-model-name base --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 131072 \
    --gpu-memory-utilization 0.90 --max-num-seqs 48 --enable-prefix-caching \
    --limit-mm-per-prompt '{"image":0,"video":0}' \
    --enable-lora --max-lora-rank 64 --max-loras 1 --lora-modules "sft9b_r3=$RUN/final" ) > $W/logs/vllm_eval_r3.log 2>&1 &
SP=$!
trap 'kill -TERM -- -$SP 2>/dev/null; sleep 10; kill -KILL -- -$SP 2>/dev/null' EXIT
T0=$(date +%s)
until curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"sft9b_r3"'; do
  kill -0 $SP 2>/dev/null || { log "ABORT eval r3: vLLM exited ($(grep -iE 'error' $W/logs/vllm_eval_r3.log | tail -2))"; exit 25; }
  [ $(( $(date +%s) - T0 )) -lt 1800 ] || { log "ABORT eval r3: vLLM not ready in 30 min"; exit 25; }
  sleep 10
done
log "eval r3 vLLM ready ($(( $(date +%s) - T0 )) s)"
URLS=http://127.0.0.1:$PORT/v1 ADAPTER=$RUN/final CONC=10 SEED_PHASES=1 ARMS=sft NO_BACKUP=1 \
  bash $W/code_r3/dopt9b_measure_r3.sh >> $W/logs/measure_r3.log 2>&1
RC=$?
kill -TERM -- -$SP 2>/dev/null; sleep 15; kill -KILL -- -$SP 2>/dev/null
[ $RC -eq 0 ] && touch $W/meas_r3/EVAL_DONE
log "eval r3 END rc=$RC ($(grep -E 'TABLE|done' $W/meas_r3/LOG.txt | tail -1 | cut -c1-160))"
exec 9>&-                                       # GPU 4 free for the next job; the backups run on the CPU
~/bin/gbk.sh $W/meas_r3 drc/home/dopt_9b/meas_r3 keep >> $W/logs/backup_meas_r3.log 2>&1 && log "meas_r3 backed up"
wait
