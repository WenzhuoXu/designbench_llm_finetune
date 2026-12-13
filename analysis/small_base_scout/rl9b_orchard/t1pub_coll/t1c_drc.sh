#!/bin/bash
# T1pub collection (coordinator 12-13 09:2x) on drc GPU 4, one role per run: lab27_drc.sh (lab27 step 1 on drc) with the
# T1pub inputs. ROLE g27 = Qwen3.8-27B base (revision 1d4bf0f2, /storage/wxu/lab27/m27), TP1, utilisation .80, 24
# sequences, one client; ROLE cs3 = the step-4 model served as j3543 served it (Qwen3.5-9B + vLLM LoRA lab27s4/final,
# sha1 28206962e467, utilisation .75, 48 sequences; the LoRA module carries the model name "base" the client requests),
# two clients. Client lab27_collect.py (md5 2ed5d7ca, round 5's: 6 counted calls / 12 decisions from the state, 2 g27
# samples, 3 cs3 samples), harness t1pub/repo, solver stack and vLLM env of j3543. GPU 4 is taken under
# $W/gpu4.lock (the owner's ~10 GB training process stays on it). GPUS=q (cs3 only, 12-13 09:5x): GPUs 0-3 (RTX 4000 Ada
# 20 GB, each holding ~5 GB of the owner's training), TP 4, utilisation .58 (~12 GB a card), under $W/gpu0123.lock.
# MAXST=N: the clients take the first N states of the order only (lab27_collect.py --max-states).
# TERM: clients stop, checkpointed units resume (rc 75).
set -uo pipefail
ROLE=${ROLE:-cs3}; GPUS=${GPUS:-4}
source /home/wxu/dopt_9b/t1pub/coll/t1c_env.sh
OUT=$C/run; mkdir -p $OUT
log() { echo "=== $(date '+%F %T') [t1c drc $ROLE gpu $GPUS] $*" | tee -a $C/LOG.txt; }
[ -e $OUT/STOP ] && { log "STOP file present"; exit 0; }
(cd $C && md5sum -c --quiet MD5SUMS_t1c) >> $C/logs/inputs.log 2>&1 || { log "ABORT: MD5SUMS_t1c"; exit 2; }
[ "$(md5sum < $C/lab27_collect_t1c.py | cut -c1-8)" = d126e8b4 ] || { log "ABORT: lab27_collect_t1c.py md5 (expected d126e8b4)"; exit 2; }   # 12-13 11:2x: lab27_collect.py + shown_view for the 27B
ASHA=$(sha1sum < $ADP/adapter_model.safetensors | cut -c1-12)
[ "$ASHA" = 28206962e467 ] || { log "ABORT: lab27s4/final sha1 $ASHA, not 28206962e467"; exit 2; }
case $ROLE in
  g27) UTIL=0.80; MAX_SEQS=24; CONC=24; NSH=1; TOKD=$M27; EXTRA="--ref-tokenizer $M9"
       ACTOR_ID="Qwen/Qwen3.8-27B@1d4bf0f2"; CKPT="base (no adapter)"
       SRV="--model $M27 --served-model-name base" ;;
  cs3) UTIL=0.75; MAX_SEQS=48; CONC=48; NSH=2; TOKD=$M9; EXTRA=""
       ACTOR_ID="Qwen/Qwen3.5-9B@c2022362+lab27s4@$ASHA(LoRA)"; CKPT="$ADP (sha1 $ASHA), vLLM LoRA on the base, as j3543"
       SRV="--model $M9 --served-model-name qwen35_9b --enable-lora --max-lora-rank 64 --max-loras 1 --lora-modules base=$ADP" ;;
  *) log "ABORT: ROLE $ROLE"; exit 2 ;;
esac
case $GPUS in
  4) DEVS=4; TP=1; LOCK=$W/gpu4.lock; ROOM=20000 ;;
  q) [ $ROLE = cs3 ] || { log "ABORT: GPUS=q serves the cs3 role only"; exit 2; }
     DEVS=0,1,2,3; TP=4; LOCK=$W/gpu0123.lock; ROOM=8000; UTIL=0.58 ;;
  *) log "ABORT: GPUS $GPUS"; exit 2 ;;
esac
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$DEVS
gpu_used() { nvidia-smi -i $DEVS --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ' | sort -n | tail -1; }
exec 9>"$LOCK"
flock 9; sleep 10
u=$(gpu_used); while [ "${u:-99999}" -ge $ROOM ]; do sleep 30; u=$(gpu_used); done
log "holding $LOCK; GPU(s) $DEVS in use before start (largest): $(gpu_used) MiB; TP $TP, utilisation $UTIL"
P=$($HPY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
VLOG=$C/logs/vllm_${ROLE}_g${GPUS}_$(date +%m%d_%H%M).log
( unset PYTHONPATH LD_LIBRARY_PATH
  export VLLM_CACHE_ROOT=$W/cache/vllm CUDA_CACHE_PATH=$W/cache/nv VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0 \
    TRITON_CACHE_DIR=$W/cache/triton TORCHINDUCTOR_CACHE_DIR=$W/cache/inductor OMP_NUM_THREADS=8 PATH=$(dirname $PYV):$PATH
  exec setsid $PYV -m vllm.entrypoints.openai.api_server $SRV --host 127.0.0.1 --port $P --dtype bfloat16 \
    --tensor-parallel-size $TP --max-model-len 131072 --gpu-memory-utilization $UTIL --max-num-seqs $MAX_SEQS \
    --enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' ) > $VLOG 2>&1 &
SP=$!
CPS=()
cleanup() {
  for c in "${CPS[@]}"; do kill -TERM -- -$c 2>/dev/null; done; sleep 3
  for c in "${CPS[@]}"; do kill -KILL -- -$c 2>/dev/null; done
  kill -TERM -- -$SP 2>/dev/null; sleep 10; kill -KILL -- -$SP 2>/dev/null
}
trap cleanup EXIT
trap 'log "TERM: stopping (checkpointed units resume on the next run)"; exit 75' TERM INT
T0=$(date +%s)
until curl -sf "http://127.0.0.1:$P/v1/models" 2>/dev/null | grep -q '"base"'; do
  kill -0 $SP 2>/dev/null || { log "ABORT: vLLM exited ($(grep -iE 'error' $VLOG | tail -2 | cut -c1-300))"; exit 7; }
  [ $(( $(date +%s) - T0 )) -lt 3600 ] || { log "ABORT: vLLM not ready in 1 h"; exit 7; }
  sleep 10
done
log "server ready ($(( $(date +%s) - T0 )) s; GPU(s) $DEVS in use (largest) $(gpu_used) MiB; $(grep -E 'GPU KV cache size|Maximum concurrency' $VLOG | tail -2 | sed 's/.*\] //' | tr '\n' ' ')"
for J in $(seq 0 $((NSH - 1))); do
  setsid $HPY $C/lab27_collect_t1c.py --states $C/states_t1pub.jsonl --pool $C/pool --out $OUT --role $ROLE \
    --base-url "http://127.0.0.1:$P/v1" --tokenizer $TOKD $EXTRA --actor-id "$ACTOR_ID" --checkpoint "$CKPT" \
    --conc $((CONC / NSH)) --solve-slots 6 ${MAXST:+--max-states $MAXST} >> $C/logs/client_${ROLE}_$(date +%m%d_%H%M)_$J.log 2>&1 &
  CPS+=($!)
done
while :; do
  n=0; for c in "${CPS[@]}"; do kill -0 $c 2>/dev/null && n=$((n + 1)); done
  [ $n -eq 0 ] && break
  sleep 30
done
log "clients ended ($(ls $OUT/C 2>/dev/null | grep -c "__${ROLE}_") $ROLE units done)"
exit 0
