#!/bin/bash
# rev16 T4 board pool: 27B episodes on drc GPU 4 (GPUs 0-3 are never touched). Server = the stored 27B contract (run_base_drc.sh: vLLM
# bf16, 127.0.0.1, max-model-len 131072, max-num-seqs 64, served name rl9b); client t4new_ep.py. SPEC=n adds the
# model's own MTP head as the draft: twice the cache per request and twice the step time at these contexts, so it is off. A decision is two
# requests (think, then answer from prompt + think): the prefix cache with one state checkpoint per RETAIN tokens (a multiple of the scheduler block, 784 without the draft) serves the second one
# only while no request waits for room, so CONC x 30,000 tokens stays near 0.8 of the cache. Resumable per decision. $D/STOP_RUN -> clean end.
set -uo pipefail
D=/storage/wxu/t4new; Q=/storage/wxu/cbd1; O=$D/run; H=/home/wxu/dopt_9b/pkb1/harness_rs1; SOLV=/storage/wxu/dopt/solvers
SNAP=/storage/wxu/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
PY=/storage/wenwenw/envs/vllm_drc/bin/python
CONC=${CONC:-16}; SPEC=${SPEC:-0}; RETAIN=${RETAIN:-784}; OPEN=${OPEN:-6}; GMU=${GMU:-0.95}
mkdir -p $O/logs $O/tmp
LOG=$O/RUN_LOG.txt
log() { echo "$(date '+%F %T') [t4new drc] $*" | tee -a $LOG; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=4 TMPDIR=$O/tmp
export HF_HOME=$Q/cache/hf TRITON_CACHE_DIR=$Q/cache/triton TORCHINDUCTOR_CACHE_DIR=$Q/cache/inductor
export VLLM_CACHE_ROOT=$Q/cache/vllm CUDA_CACHE_PATH=$Q/cache/nv VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
export XDG_CACHE_HOME=$Q/cache/xdg FLASHINFER_WORKSPACE_BASE=$Q/cache/flashinfer
case "$(nvidia-smi -i 4 --query-gpu=name --format=csv,noheader)" in *"RTX PRO 6000"*) ;; *) log "ABORT: GPU 4 is not the RTX PRO 6000"; exit 2 ;; esac
[ "$(cat $H/COMMIT)" = 55159df ] && [ -f $H/dopt/FORMAT_V2 ] || { log "ABORT: harness $H is not 55159df"; exit 3; }
[ -s $D/records.jsonl ] || { log "ABORT: no records"; exit 4; }
exec 9>/home/wxu/dopt_9b/gpu4.lock; flock -n 9 || { log "ABORT: gpu4.lock held by another job"; exit 2; }
rm -f $D/STOP_RUN $O/STOP
EX=(--prefix-cache-retention-interval $RETAIN); [ $SPEC = 0 ] || EX+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$SPEC}")
PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
VL=$O/logs/vllm_$(date +%m%d_%H%M)_spec$SPEC.log; ln -sfn $VL $O/logs/vllm_now.log
log "start pid $$, conc $CONC, spec $SPEC, retain $RETAIN, memory share $GMU"
( unset PYTHONPATH LD_LIBRARY_PATH; export PATH=$(dirname $PY):$PATH
  exec setsid $PY -m vllm.entrypoints.openai.api_server --model $SNAP \
    --served-model-name rl9b --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 131072 \
    --gpu-memory-utilization $GMU --max-num-seqs 64 --enable-prefix-caching "${EX[@]}" \
    --limit-mm-per-prompt '{"image":0,"video":0}' 9>&- ) > $VL 2>&1 &
SP=$!; MP=""
stop_all() { [ -n "${FP:-}" ] && kill $FP 2>/dev/null; [ -n "$MP" ] && kill -TERM -- -$MP 2>/dev/null; kill -TERM -- -$SP 2>/dev/null; sleep 15
             [ -n "$MP" ] && kill -KILL -- -$MP 2>/dev/null; kill -KILL -- -$SP 2>/dev/null; }
trap 'stop_all' EXIT
trap 'log "TERM: client and server stopped (a rerun resumes)"; exit 75' TERM INT
T0=$(date +%s)
until curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"rl9b"'; do
  kill -0 $SP 2>/dev/null || { log "ABORT: vLLM exited ($(grep -iE 'error' $VL | tail -2 | cut -c1-300))"; exit 25; }
  [ $(( $(date +%s) - T0 )) -lt 1800 ] || { log "ABORT: vLLM not ready in 30 min"; exit 25; }
  sleep 5
done
log "vLLM ready ($(( $(date +%s) - T0 )) s) on 127.0.0.1:$PORT; $(grep -hE 'GPU KV cache size' $VL | tail -1 | cut -c60-260)"
( export DOPT_CODE=$H; source $SOLV/env.sh; source $SOLV/env_pinned.sh; export DOPT_CODE=$H PYTHONPATH=$H OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
  exec setsid $DOPT_PY $D/t4new_ep.py $D/records.jsonl $O http://127.0.0.1:$PORT/v1 $SNAP $CONC 9>&- ) >> $O/logs/client.log 2>&1 &
MP=$!
setsid python3 $D/t4new_feed.py $D/records_all.jsonl $D/records.jsonl $O/rounds.json $OPEN >> $O/logs/feed.log 2>&1 9>&- < /dev/null &
FP=$!
while kill -0 $MP 2>/dev/null; do
  kill -0 $SP 2>/dev/null || { log "ABORT: vLLM died"; touch $O/.failed; exit 26; }
  [ -e $D/STOP_RUN ] && { log "STOP_RUN: stopping (decisions kept)"; exit 0; }
  sleep 15
done
wait $MP; RC=$?; log "client END rc=$RC"; exit $RC
