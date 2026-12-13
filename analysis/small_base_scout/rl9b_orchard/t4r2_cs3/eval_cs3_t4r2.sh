#!/bin/bash
# cs3 (run3/final, sha1 072eadbc1d5d) on the T4 v4.2 held-out set (coordinator 12-13): 10 problems x seeds 0-2, B 40, drc GPU 4,
# on the solver of record rev2 (stdeval package t4_thermal_r2, env.py md5 7006f690). Same setup as t2pub/eval_cs3_t2pub.sh
# (= eval_cs3_s12.sh / meas_r3: one vLLM server, base Qwen3.5-9B @ c2022362 as "base", run3/final as LoRA "sft9b_r3"; the
# measurement script code_r3/dopt9b_measure_r3.sh copied with harness t4r2/repo = repo_meas + t4_thermal_r2 + registry
# T4/T4_thermal -> ThermalEnvR2 + cli._save storing an unscored log while the problem has no better witness).
# Solver gate (an old harness would solve a v4.2 record on the old solver without complaint):
#   1. before vLLM: the header the client writes, built for the first problem through the client's code path, must carry
#      the revision (header_check_t4r2.py pre);
#   2. after vLLM: one client runs the first problem's seed-0 episode alone; once its checkpoint exists, its header must
#      carry the revision (header_check_t4r2.py file); that client is then stopped and the measurement starts, resuming
#      the episode from its checkpoint (the client's own restart path). A failed check ends the run before the rest starts.
# GPU 4 also holds a ~10 GB training process of this account: gpu-memory-utilization .75; start waits for <= 20 GB in use.
set -uo pipefail
W=/home/wxu/dopt_9b; T=$W/t4r2; M=$T/meas_cs3
PY=/storage/wenwenw/envs/vllm_drc/bin/python
REV=c202236235762e1c871ad0ccb60c8ee5ba337b9a
MODEL=$W/hf/hub/models--Qwen--Qwen3.5-9B/snapshots/$REV
RUN=$W/run3; LOG=$W/LOG.txt; ADAPTER=$RUN/final; PF=$T/data/heldout_prelim.jsonl
export HF_HOME=$W/hf HF_HUB_CACHE=$W/hf/hub HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=8 TMPDIR=$W/tmp
export VLLM_CACHE_ROOT=$W/cache/vllm CUDA_CACHE_PATH=$W/cache/nv VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
export TRITON_CACHE_DIR=$W/cache/triton TORCHINDUCTOR_CACHE_DIR=$W/cache/inductor
mkdir -p $T/logs
log() { echo "$(date '+%F %T') [cs3 t4r2] $*" | tee -a $LOG >> $T/logs/eval_cs3_t4r2.log; }
gpu_used() { nvidia-smi -i 4 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
gpu_room() { local u; u=$(gpu_used); while [ "${u:-99999}" -ge 20000 ]; do sleep 30; u=$(gpu_used); done; }
hpy() { ( export DOPT_CODE=$T/repo; source /storage/wxu/dopt/solvers/env.sh; source /storage/wxu/dopt/solvers/env_pinned.sh
          export DOPT_CODE=$T/repo PYTHONPATH=$T/repo; exec $DOPT_PY "$@" ); }
ASHA=$(sha1sum < $ADAPTER/adapter_model.safetensors | cut -c1-12)
[ "$ASHA" = 072eadbc1d5d ] || { log "ABORT: run3/final sha1 $ASHA, not 072eadbc1d5d"; exit 4; }
(cd $T && md5sum -c --quiet code/MD5SUMS) || { log "ABORT: t4r2/code/MD5SUMS mismatch"; exit 4; }
G1=$(hpy $T/code/header_check_t4r2.py pre $PF 2>>$T/logs/header_check.log) || { log "ABORT: gate 1 (built header) $G1"; exit 5; }
log "gate 1 (header built by the client's code path): $G1"
exec 9>"$W/gpu4.lock"
flock 9; sleep 10; gpu_room
log "holding $W/gpu4.lock; cs3 adapter sha1 $ASHA; GPU 4 in use before start: $(gpu_used) MiB"
PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
( unset PYTHONPATH LD_LIBRARY_PATH; exec setsid $PY -m vllm.entrypoints.openai.api_server --model $MODEL \
    --served-model-name base --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 131072 \
    --gpu-memory-utilization 0.75 --max-num-seqs 48 --enable-prefix-caching \
    --limit-mm-per-prompt '{"image":0,"video":0}' \
    --enable-lora --max-lora-rank 64 --max-loras 1 --lora-modules "sft9b_r3=$ADAPTER" ) > $T/logs/vllm_cs3_t4r2.log 2>&1 &
SP=$!
trap 'kill -TERM -- -$SP 2>/dev/null; sleep 10; kill -KILL -- -$SP 2>/dev/null' EXIT
T0=$(date +%s)
until curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"sft9b_r3"'; do
  kill -0 $SP 2>/dev/null || { log "ABORT: vLLM exited ($(grep -iE 'error' $T/logs/vllm_cs3_t4r2.log | tail -2))"; exit 25; }
  [ $(( $(date +%s) - T0 )) -lt 1800 ] || { log "ABORT: vLLM not ready in 30 min"; exit 25; }
  sleep 10
done
URLS=http://127.0.0.1:$PORT/v1
log "vLLM ready ($(( $(date +%s) - T0 )) s) on 127.0.0.1:$PORT; GPU 4 in use: $(gpu_used) MiB"
# ---- gate 2: the first problem's seed-0 episode alone, same client arguments as the measurement script
P1=$(head -1 $PF | hpy -c "import json,sys; print(json.loads(sys.stdin.read())['problem_id'])")
head -1 $PF > $T/data/first_problem.jsonl
EPD=$M/runs/sft/episodes_T4; CK=$EPD/cs3_qwen35_9b/${P1}__s0.jsonl.partial
mkdir -p $M/logs
RANK=$(hpy -c "import json; c=json.load(open('$ADAPTER/adapter_config.json')); print(c.get('r'), c.get('lora_alpha'))")
if [ ! -s $EPD/cs3_qwen35_9b/${P1}__s0.jsonl ] && [ ! -s $CK ]; then
  ( export DOPT_CODE=$T/repo; source /storage/wxu/dopt/solvers/env.sh; source /storage/wxu/dopt/solvers/env_pinned.sh
    export DOPT_CODE=$T/repo PYTHONPATH=$T/repo
    exec setsid $DOPT_PY -m dopt.cli llm --problems $T/data/first_problem.jsonl --base-url $URLS --model sft9b_r3 \
      --tokenizer $MODEL --method cs3_qwen35_9b --actor-id "Qwen/Qwen3.5-9B@c2022362+run3-adapter@$ASHA" \
      --checkpoint "$ADAPTER sha1 $ASHA r/alpha $RANK" --seeds 1 --concurrency 1 --think-budget 8000 --answer-cap 1024 \
      --max-model-len 131072 --temperature 1.0 --top-p 0.95 --top-k 20 --presence-penalty 1.5 --no-token-ids \
      --out $EPD ) > $M/logs/gate2_client.log 2>&1 &
  GP=$!
  T1=$(date +%s)
  until [ -s $CK ]; do
    kill -0 $GP 2>/dev/null || { log "ABORT: gate-2 client exited before its first checkpoint ($(tail -2 $M/logs/gate2_client.log | tr '\n' ' ' | cut -c1-200))"; exit 6; }
    [ $(( $(date +%s) - T1 )) -lt 1200 ] || { kill -TERM -- -$GP 2>/dev/null; log "ABORT: no gate-2 checkpoint in 20 min"; exit 6; }
    sleep 5
  done
  sleep 3
  kill -TERM -- -$GP 2>/dev/null; sleep 5; kill -KILL -- -$GP 2>/dev/null; wait $GP 2>/dev/null
fi
SRC=$CK; [ -s $SRC ] || SRC=$EPD/cs3_qwen35_9b/${P1}__s0.jsonl
G2=$(hpy $T/code/header_check_t4r2.py file $SRC 2>>$T/logs/header_check.log) \
  || { log "ABORT: gate 2 (first episode header, $SRC): $G2; the rest is not run"; exit 7; }
log "gate 2 (first episode header, $(basename $SRC)): $G2"
URLS=$URLS ADAPTER=$ADAPTER CONC=30 SEED_PHASES=3 ARMS=sft NO_BACKUP=1 M=$M FAMS=T4 PF_T4=$PF \
  bash $T/code/measure_t4r2.sh >> $T/logs/measure_cs3_t4r2.log 2>&1
RC=$?
kill -TERM -- -$SP 2>/dev/null; sleep 15; kill -KILL -- -$SP 2>/dev/null
[ $RC -eq 0 ] && touch $M/EVAL_DONE
log "END rc=$RC ($(grep -E 'verify|done' $M/LOG.txt | tail -1 | cut -c1-160))"
exec 9>&-                                       # GPU 4 lock released; the backup runs on the CPU
~/bin/gbk.sh $T drc/home/dopt_9b/t4r2 keep >> $T/logs/backup_t4r2.log 2>&1 && log "t4r2 backed up (gdrive:dopt_backup/drc/home/dopt_9b/t4r2)"
