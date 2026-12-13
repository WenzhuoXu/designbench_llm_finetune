#!/bin/bash
# cs3 (run3/final, sha1 072eadbc1d5d) on the new T1pub held-out circuits (coordinator 12-13 03:08): 4 circuits x seeds 0-2,
# B 40, drc GPU 4. Setup = eval_cs3_s12.sh / meas_r3: one vLLM server on 127.0.0.1 serving base Qwen3.5-9B @ c2022362 as
# "base" and run3/final as the LoRA module "sft9b_r3" (bf16, max-model-len 131072, max-num-seqs 48, prefix caching);
# measurement = code_r3/dopt9b_measure_r3.sh copied as t1pub/code/measure_t1pub.sh (harness t1pub/repo = t2pub/repo +
# dopt/families/t1pub_analog of family-builder commit a4b05c7 + registry T1pub_analog / alias T1pub; table step off):
# format v2, think force-closed at 8,000, answer cap 1,024, k_recent 3, model-card sampling, solver check, verify.
# GPU 4 also holds a ~10 GB training process of this account (not ours to touch): gpu-memory-utilization .75 in place of
# .90, and the start waits until GPU 4 has at most 20 GB in use. CONC 12 = all 12 episodes at once. Solver = trace's
# ngspice 44.2 stack copied to t1pub/stack (DOPT_AGFEAS), bitwise on the 4 design0 readings (logs/check/T1pub_all4).
set -uo pipefail
W=/home/wxu/dopt_9b; T=$W/t1pub; M=$T/meas_cs3
PY=/storage/wenwenw/envs/vllm_drc/bin/python
REV=c202236235762e1c871ad0ccb60c8ee5ba337b9a
MODEL=$W/hf/hub/models--Qwen--Qwen3.5-9B/snapshots/$REV
RUN=$W/run3; LOG=$W/LOG.txt
export HF_HOME=$W/hf HF_HUB_CACHE=$W/hf/hub HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=8 TMPDIR=$W/tmp
export VLLM_CACHE_ROOT=$W/cache/vllm CUDA_CACHE_PATH=$W/cache/nv VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
export TRITON_CACHE_DIR=$W/cache/triton TORCHINDUCTOR_CACHE_DIR=$W/cache/inductor
export DOPT_AGFEAS=$T/stack/agfeas AGF_TMP=$T/tmp/agf; mkdir -p $AGF_TMP
mkdir -p $T/logs
log() { echo "$(date '+%F %T') [cs3 t1pub] $*" | tee -a $LOG >> $T/logs/eval_cs3_t1pub.log; }
gpu_used() { nvidia-smi -i 4 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
gpu_room() { local u; u=$(gpu_used); while [ "${u:-99999}" -ge 20000 ]; do sleep 30; u=$(gpu_used); done; }
ASHA=$(sha1sum < $RUN/final/adapter_model.safetensors | cut -c1-12)
[ "$ASHA" = 072eadbc1d5d ] || { log "ABORT: run3/final sha1 $ASHA, not 072eadbc1d5d"; exit 4; }
(cd $T && md5sum -c --quiet code/MD5SUMS) || { log "ABORT: t1pub/code/MD5SUMS mismatch"; exit 4; }
exec 9>"$W/gpu4.lock"
flock 9; sleep 10; gpu_room
log "holding $W/gpu4.lock; cs3 adapter sha1 $ASHA; GPU 4 in use before start: $(gpu_used) MiB"
PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
( unset PYTHONPATH LD_LIBRARY_PATH; exec setsid $PY -m vllm.entrypoints.openai.api_server --model $MODEL \
    --served-model-name base --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 131072 \
    --gpu-memory-utilization 0.75 --max-num-seqs 48 --enable-prefix-caching \
    --limit-mm-per-prompt '{"image":0,"video":0}' \
    --enable-lora --max-lora-rank 64 --max-loras 1 --lora-modules "sft9b_r3=$RUN/final" ) > $T/logs/vllm_cs3_t1pub.log 2>&1 &
SP=$!
trap 'kill -TERM -- -$SP 2>/dev/null; sleep 10; kill -KILL -- -$SP 2>/dev/null' EXIT
T0=$(date +%s)
until curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"sft9b_r3"'; do
  kill -0 $SP 2>/dev/null || { log "ABORT: vLLM exited ($(grep -iE 'error' $T/logs/vllm_cs3_t1pub.log | tail -2))"; exit 25; }
  [ $(( $(date +%s) - T0 )) -lt 1800 ] || { log "ABORT: vLLM not ready in 30 min"; exit 25; }
  sleep 10
done
log "vLLM ready ($(( $(date +%s) - T0 )) s) on 127.0.0.1:$PORT; GPU 4 in use: $(gpu_used) MiB"
URLS=http://127.0.0.1:$PORT/v1 ADAPTER=$RUN/final CONC=12 SEED_PHASES=3 ARMS=sft NO_BACKUP=1 M=$M FAMS=T1pub \
  PF_T1pub=$T/data/heldout.jsonl bash $T/code/measure_t1pub.sh >> $T/logs/measure_cs3_t1pub.log 2>&1
RC=$?
kill -TERM -- -$SP 2>/dev/null; sleep 15; kill -KILL -- -$SP 2>/dev/null
[ $RC -eq 0 ] && touch $M/EVAL_DONE
log "END rc=$RC ($(grep -E 'verify|done' $M/LOG.txt | tail -1 | cut -c1-160))"
exec 9>&-                                       # GPU 4 lock released; the backup runs on the CPU
~/bin/gbk.sh $T drc/home/dopt_9b/t1pub keep >> $T/logs/backup_t1pub.log 2>&1 \
  && log "t1pub backed up (gdrive:dopt_backup/drc/home/dopt_9b/t1pub)"
