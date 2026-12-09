#!/bin/bash
# cs3 (round-3 SFT adapter run3/final, sha1 072eadbc1d5d) held-out measurement at seeds 1 and 2 on drc GPU 4 (coordinator
# 12-08 22:15; owner's word that evening: the idle GPU runs them). Setup = the stored seed-0 reference (meas_r3, made by
# code_r3/dopt9b_eval_r3.sh on 12-06):
#   - one vLLM server on 127.0.0.1 serving base Qwen3.5-9B @ c2022362 as "base" and run3/final as the LoRA module "sft9b_r3";
#     bf16, max-model-len 131072, gpu-mem .90, max-num-seqs 48, prefix caching;
#   - code_r3/dopt9b_measure_r3.sh unchanged: same 40 problems (v4.1 T1/T3, v4.1 T4 heldout rev 2, v4 T2), B 40, think
#     force-closed at 8,000, answer cap 1,024, model-card sampling, CONC 10 per family, harness repo_meas.
# Only the output directory and the seeds differ:
#   - M = $E/meas_cs3_s12 starts with copies of meas_r3's 40 seed-0 episode files (md5-checked);
#   - SEED_PHASES=3: each family's client runs seeds 0-2 and skips the finished seed-0 episodes, so seeds 1 and 2 run together
#     on the one server. meas_r3 is only read.
# gpu4.lock is held from vLLM start to vLLM stop. cap1's eval_rl9b_cap1.sh does its fetch, convert and merge on the CPU,
# then blocks on the same lock (flock), so it starts the moment this run releases the GPU.
set -uo pipefail
W=/home/wxu/dopt_9b; E=$W/rl9beval; M=$E/meas_cs3_s12; R3=$W/meas_r3
PY=/storage/wenwenw/envs/vllm_drc/bin/python
REV=c202236235762e1c871ad0ccb60c8ee5ba337b9a
MODEL=$W/hf/hub/models--Qwen--Qwen3.5-9B/snapshots/$REV
RUN=$W/run3; LOG=$W/LOG.txt
export HF_HOME=$W/hf HF_HUB_CACHE=$W/hf/hub HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=8 TMPDIR=$W/tmp
export VLLM_CACHE_ROOT=$W/cache/vllm CUDA_CACHE_PATH=$W/cache/nv VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
export TRITON_CACHE_DIR=$W/cache/triton TORCHINDUCTOR_CACHE_DIR=$W/cache/inductor
mkdir -p $E/logs
log() { echo "$(date '+%F %T') [cs3 s12] $*" | tee -a $LOG >> $E/logs/eval_cs3_s12.log; }
gpu_used() { nvidia-smi -i 4 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
gpu_free() { local u; u=$(gpu_used); while [ "${u:-99999}" -ge 5000 ]; do sleep 30; u=$(gpu_used); done; }
ASHA=$(sha1sum < $RUN/final/adapter_model.safetensors | cut -c1-12)
[ "$ASHA" = 072eadbc1d5d ] || { log "ABORT: run3/final sha1 $ASHA, not 072eadbc1d5d"; exit 4; }
if [ ! -f $M/.seeded ]; then
  [ -e $M ] && { log "ABORT: $M exists without .seeded"; exit 4; }
  rm -rf $M.tmp; mkdir -p $M.tmp/runs/sft
  for F in T1 T2 T3 T4; do
    S=$R3/runs/sft/episodes_$F/cs3_qwen35_9b; D=$M.tmp/runs/sft/episodes_$F/cs3_qwen35_9b
    n=$(ls $S/*__s0.jsonl 2>/dev/null | wc -l); [ "$n" -eq 10 ] || { log "ABORT: meas_r3 $F has $n seed-0 episodes"; exit 4; }
    mkdir -p $D && cp -p $S/*__s0.jsonl $D/ || { log "ABORT: copy of meas_r3 $F failed"; exit 4; }
  done
  (cd $R3/runs/sft && md5sum episodes_*/cs3_qwen35_9b/*__s0.jsonl) > $M.tmp/SEED0.md5
  (cd $M.tmp/runs/sft && md5sum -c --quiet ../../SEED0.md5) || { log "ABORT: seed-0 copies differ from meas_r3"; exit 4; }
  touch $M.tmp/.seeded && mv $M.tmp $M
fi
log "seed-0 episodes in $M: $(wc -l < $M/SEED0.md5) copies, md5 = meas_r3"
exec 9>"$W/gpu4.lock"
flock 9; sleep 10; gpu_free
log "holding $W/gpu4.lock; cs3 adapter $RUN/final sha1 $ASHA, seeds 1-2"
PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
( unset PYTHONPATH LD_LIBRARY_PATH; exec setsid $PY -m vllm.entrypoints.openai.api_server --model $MODEL \
    --served-model-name base --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 131072 \
    --gpu-memory-utilization 0.90 --max-num-seqs 48 --enable-prefix-caching \
    --limit-mm-per-prompt '{"image":0,"video":0}' \
    --enable-lora --max-lora-rank 64 --max-loras 1 --lora-modules "sft9b_r3=$RUN/final" ) > $E/logs/vllm_cs3_s12.log 2>&1 &
SP=$!
trap 'kill -TERM -- -$SP 2>/dev/null; sleep 10; kill -KILL -- -$SP 2>/dev/null' EXIT
T0=$(date +%s)
until curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"sft9b_r3"'; do
  kill -0 $SP 2>/dev/null || { log "ABORT: vLLM exited ($(grep -iE 'error' $E/logs/vllm_cs3_s12.log | tail -2))"; exit 25; }
  [ $(( $(date +%s) - T0 )) -lt 1800 ] || { log "ABORT: vLLM not ready in 30 min"; exit 25; }
  sleep 10
done
log "vLLM ready ($(( $(date +%s) - T0 )) s) on 127.0.0.1:$PORT"
URLS=http://127.0.0.1:$PORT/v1 ADAPTER=$RUN/final CONC=10 SEED_PHASES=3 ARMS=sft NO_BACKUP=1 M=$M \
  bash $W/code_r3/dopt9b_measure_r3.sh >> $E/logs/measure_cs3_s12.log 2>&1
RC=$?
kill -TERM -- -$SP 2>/dev/null; sleep 15; kill -KILL -- -$SP 2>/dev/null
[ $RC -eq 0 ] && touch $M/EVAL_DONE
log "END rc=$RC ($(grep -E 'TABLE|done' $M/LOG.txt | tail -1 | cut -c1-160))"
exec 9>&-                                       # GPU 4 free for cap1's measurement; the backup runs on the CPU
~/bin/gbk.sh $M drc/home/dopt_9b/rl9beval/meas_cs3_s12 keep >> $E/logs/backup_cs3_s12.log 2>&1 \
  && log "meas_cs3_s12 backed up (gdrive:dopt_backup/drc/home/dopt_9b/rl9beval/meas_cs3_s12)"
