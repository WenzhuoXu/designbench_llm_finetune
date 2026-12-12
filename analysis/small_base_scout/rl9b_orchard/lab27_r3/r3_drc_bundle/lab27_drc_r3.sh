#!/bin/bash
# lab27 ROUND 3 (coordinator 12-12 04:2x): lab27_drc.sh (md5 4f5015f2) with OUT=$T/run3, states_lab27_r3.jsonl (T4 only, 370
# states), input check MD5SUMS_r3, solver check on T4 only, log tag [lab27r3 drc $ROLE], log names vllm_r3_* / client_r3_*.
# drc works front to back; Orchard stage 74 works from the end (run3/ORDER_REVERSE there). The round-1 comments below
# read run3 for run.
# lab27 step 1 on drc GPU 4 (RTX PRO 6000 Blackwell, 96 GB; the owner's vsr training and legal_helper stay on it):
# ROLE g27 = Qwen3.8-27B base (revision 1d4bf0f2, the Orchard snapshot), TP1, from the front of the state order
# (Orchard's jobs work from the end: run/ORDER_REVERSE there). Same client, harness 55159df tree (eef0d7c3), solver
# bundle and vLLM 0.29.0 env as the drc cs3 train-pool run that produced these states.
set -uo pipefail
ROLE=${ROLE:-g27}
T=/storage/wxu/lab27
OUT=$T/run3
H=/home/wxu/dopt_9b/repo_meas
SOLV=/storage/wxu/dopt/solvers
PYV=/storage/wenwenw/envs/vllm_drc/bin/python
M27=$T/m27
M9=/storage/wxu/dopt9b_tp/merged_run3
UTIL=${UTIL:-0.80}
mkdir -p $OUT/checks $T/logs
log() { echo "=== $(date '+%F %T') [lab27r3 drc $ROLE] $*" | tee -a $OUT/LOG.txt; }
[ -e $OUT/STOP ] && { log "STOP file present"; exit 0; }
TREE=$(cd $H/dopt && find . -name '*.py' -o -name 'FORMAT_V2' | LC_ALL=C sort | xargs sha1sum | sha1sum | cut -c1-8)
[ "$TREE" = eef0d7c3 ] || { log "ABORT: $H/dopt tree $TREE is not the 55159df harness (eef0d7c3)"; exit 3; }
(cd $T && md5sum -c --quiet MD5SUMS_r3) >> $T/logs/inputs_r3.log 2>&1 || { log "ABORT: MD5SUMS_r3"; exit 2; }
(cd $T/pool/episodes && sha1sum -c --quiet $T/state_logs.sha1) >> $T/logs/inputs_r3.log 2>&1 || { log "ABORT: episode sha1"; exit 2; }
case $ROLE in
  g27) MODEL=$M27; MAX_SEQS=24; CONC=24; NSH=1; ACTOR_ID="Qwen/Qwen3.8-27B@1d4bf0f2"; CKPT="base (no adapter)"
       EXTRA="--ref-tokenizer $M9" ;;
  cs3) MODEL=$M9; MAX_SEQS=48; CONC=48; NSH=2; EXTRA=""; ACTOR_ID="Qwen/Qwen3.5-9B@c2022362+run3@072eadbc1d5d(merged)"
       CKPT="$M9 (merge of run3/final sha1 072eadbc1d5d)" ;;
esac
export DOPT_CODE=$H
source $SOLV/env.sh
[ -f $SOLV/env_pinned.sh ] && source $SOLV/env_pinned.sh
export DOPT_CODE=$H PYTHONPATH=$H
HPY=$DOPT_PY
export TMPDIR=$T/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4
mkdir -p $TMPDIR
cd $H
for F in T4; do
  if [ ! -f $OUT/checks/drc.$F.ok ]; then
    $HPY -m dopt.solver_check /storage/wxu/dopt/data/families/v4/$F/train.jsonl --per source --n 1 \
      --out $OUT/checks/drc.$F.json > $OUT/checks/drc.$F.log 2>&1 || { log "ABORT: $F solver check failed"; exit 2; }
    touch $OUT/checks/drc.$F.ok
  fi
done
P=$($HPY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
VLOG=$T/logs/vllm_r3_${ROLE}_$(date +%m%d_%H%M).log
( unset PYTHONPATH LD_LIBRARY_PATH; export VLLM_CACHE_ROOT=$T/cache/vllm CUDA_CACHE_PATH=$T/cache/nv VLLM_NO_USAGE_STATS=1 \
    VLLM_USE_FLASHINFER_SAMPLER=0 PATH=$(dirname $PYV):$PATH
  exec setsid $PYV -m vllm.entrypoints.openai.api_server --model $MODEL --served-model-name base --host 127.0.0.1 \
    --port $P --dtype bfloat16 --tensor-parallel-size 1 --max-model-len 131072 --gpu-memory-utilization $UTIL \
    --max-num-seqs $MAX_SEQS --enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' ) > $VLOG 2>&1 &
SP=$!
CPS=()
cleanup() {
  for c in "${CPS[@]}"; do kill -TERM -- -$c 2>/dev/null; done; sleep 3
  for c in "${CPS[@]}"; do kill -KILL -- -$c 2>/dev/null; done
  kill -TERM -- -$SP 2>/dev/null; sleep 8; kill -KILL -- -$SP 2>/dev/null
}
trap cleanup EXIT
trap 'log "TERM: stopping (checkpointed units resume on the next run)"; exit 75' TERM INT
T0=$(date +%s)
until curl -sf "http://127.0.0.1:$P/v1/models" >/dev/null 2>&1; do
  kill -0 $SP 2>/dev/null || { log "ABORT: vLLM exited"; tail -30 $VLOG; exit 7; }
  [ $(( $(date +%s) - T0 )) -lt 3600 ] || { log "ABORT: vLLM not ready in 1 h"; exit 7; }
  sleep 10
done
log "server ready ($(( $(date +%s) - T0 )) s; $(grep -E 'GPU KV cache size|Maximum concurrency' $VLOG | tail -2 | sed 's/.*\] //' | tr '\n' ' '))"
for J in $(seq 0 $((NSH - 1))); do
  setsid $HPY $T/lab27_collect.py --states $T/states_lab27_r3.jsonl --pool $T/pool --out $OUT --role $ROLE \
    --base-url "http://127.0.0.1:$P/v1" --tokenizer $MODEL $EXTRA --actor-id "$ACTOR_ID" --checkpoint "$CKPT" \
    --conc $((CONC / NSH)) --solve-slots 6 >> $T/logs/client_r3_${ROLE}_$(date +%m%d_%H%M)_$J.log 2>&1 &
  CPS+=($!)
done
while :; do
  n=0; for c in "${CPS[@]}"; do kill -0 $c 2>/dev/null && n=$((n + 1)); done
  [ $n -eq 0 ] && break
  [ -e $OUT/STOP ] && log "STOP file: clients finish their units"
  sleep 30
done
log "clients ended ($(ls $OUT/done 2>/dev/null | grep -c "__${ROLE}_") $ROLE units done)"
exit 0
