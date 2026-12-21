#!/bin/bash
# cbd1 Stream 1 on drc GPU 4 (coordinator 12-21): base Qwen3.8-27B, W = 3 finisher-oracle beam search (beam_collect.py).
# Server as done_c2's run_base_drc.sh 27b (the line's 27B contract): vLLM bf16 on 127.0.0.1, --max-model-len 131072,
# --gpu-memory-utilization 0.90, --max-num-seqs 64, prefix caching, served name rl9b; client = dopt 55159df's LLMActor
# (think 8000, answer 1024, T 1.0, top-p .95, top-k 20, presence 1.5). GPU 4 only (RTX PRO 6000 name check, gpu4.lock).
# Oracle kits: Orchard t4d1_prep/kit + site (fin_t4d1 hw), pkb1_prep/kit_t3 (fin_t3f; fin_bundle/harness -> drc
# harness_rs1, same commit), impl_mfr1's dopt_rl (t4val, t3val, pkval, t1tree, lsearch, fin_worker), q_table_fcr1.json.
# A rerun resumes after the last completed stage of every root.
set -uo pipefail
D=/storage/wxu/cbd1; C=$D/code; K=$D/kits; I=$D/impl; O=$D/s1
SNAP=/storage/wxu/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
PY=/storage/wenwenw/envs/vllm_drc/bin/python
H=/home/wxu/dopt_9b/pkb1/harness_rs1
CONC=${CONC:-8}
mkdir -p $O/logs $O/cache/fin_t4 $O/cache/fin_t3 $O/cache/op1p $O/tmp $D/cache
LOG=$O/RUN_LOG.txt
log() { echo "$(date '+%F %T') [cbd1 s1] $*" | tee -a $LOG; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=8 TMPDIR=$O/tmp
export HF_HOME=$D/cache/hf TRITON_CACHE_DIR=$D/cache/triton TORCHINDUCTOR_CACHE_DIR=$D/cache/inductor
export VLLM_CACHE_ROOT=$D/cache/vllm CUDA_CACHE_PATH=$D/cache/nv VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
export XDG_CACHE_HOME=$D/cache/xdg FLASHINFER_WORKSPACE_BASE=$D/cache/flashinfer
NAME=$(nvidia-smi -i ${CUDA_VISIBLE_DEVICES:?} --query-gpu=name --format=csv,noheader)
case "$NAME" in *"RTX PRO 6000"*) ;; *) log "ABORT: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES is '$NAME', not GPU 4"; exit 2 ;; esac
[ "$(cat $H/COMMIT)" = 55159df ] && [ -f $H/dopt/FORMAT_V2 ] || { log "ABORT: harness $H is not 55159df"; exit 3; }
( cd $C && md5sum -c --quiet MD5SUMS_s1 ) || { log "ABORT: code md5 mismatch"; exit 4; }
exec 9>/home/wxu/dopt_9b/gpu4.lock; flock -n 9 || { log "ABORT: gpu4.lock held by another job"; exit 2; }

# client / oracle environment (bundle python, pinned numerics)
SOLV=/storage/wxu/dopt/solvers
HENV() {
  export DOPT_CODE=$H; source $SOLV/env.sh; source $SOLV/env_pinned.sh
  export DOPT_CODE=$H PYTHONPATH=$H:$I:$C
  export DOPT_AGFEAS=/home/wxu/dopt_9b/t1pub/stack/agfeas AGF_TMP=$O/tmp/agf OMP_NUM_THREADS=1
  export DOPT_T4D1_KIT=$K/t4d1_prep/kit DOPT_T4D1_FIN_SITE=$K/t4d1_prep/site DOPT_T4D1_FIN_PYTHON=$DOPT_PY
  export DOPT_T4D1_FIN_CACHE=$O/cache/fin_t4 DOPT_PKB1_T3_KIT=$K/pkb1_prep/kit_t3 DOPT_PKB1_T3_FIN_CACHE=$O/cache/fin_t3
  export DOPT_T1P_CACHE=$O/cache/op1p DOPT_T1P_QTABLE=$I/configs/q_table_fcr1.json DOPT_LS_STABLE=$I/configs/s_table_imp1.json
  mkdir -p $AGF_TMP
}
( HENV; PYTHONNOUSERSITE=1 PYTHONPATH=$K/t4d1_prep/site:$K/t4d1_prep/kit:$H:$I:$C $DOPT_PY -c \
    "import quadprog, fin_t4d1, beam_collect, dopt_rl.fin_worker, dopt_rl.t4val, dopt_rl.t3val, dopt_rl.pkval, dopt_rl.t1tree" \
  && cd $K/pkb1_prep/kit_t3 && PYTHONNOUSERSITE=1 PYTHONPATH=$K/t4d1_prep/site:$K/pkb1_prep/kit_t3 $DOPT_PY -c "import fin_t3f, dopt.families" ) \
  > $O/logs/import_check.log 2>&1 || { log "ABORT: oracle imports failed (logs/import_check.log)"; exit 5; }

log "start pid $$ on GPU $CUDA_VISIBLE_DEVICES ($NAME), model $SNAP, conc roots $CONC"
PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
( unset PYTHONPATH LD_LIBRARY_PATH; export PATH=$(dirname $PY):$PATH
  exec setsid $PY -m vllm.entrypoints.openai.api_server --model $SNAP \
    --served-model-name rl9b --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 131072 \
    --gpu-memory-utilization 0.90 --max-num-seqs 64 --enable-prefix-caching \
    --limit-mm-per-prompt '{"image":0,"video":0}' ) > $O/logs/vllm.log 2>&1 &
SP=$!; MP=""
stop_all() { [ -n "$MP" ] && kill -TERM -- -$MP 2>/dev/null; kill -TERM -- -$SP 2>/dev/null; sleep 15
             [ -n "$MP" ] && kill -KILL -- -$MP 2>/dev/null; kill -KILL -- -$SP 2>/dev/null; }
trap 'stop_all' EXIT
trap 'log "TERM: client and server stopped (a rerun resumes)"; exit 75' TERM INT
T0=$(date +%s)
until curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"rl9b"'; do
  kill -0 $SP 2>/dev/null || { log "ABORT: vLLM exited ($(grep -iE 'error' $O/logs/vllm.log | tail -2 | cut -c1-300))"; exit 25; }
  [ $(( $(date +%s) - T0 )) -lt 1800 ] || { log "ABORT: vLLM not ready in 30 min"; exit 25; }
  sleep 10
done
log "vLLM ready ($(( $(date +%s) - T0 )) s) on 127.0.0.1:$PORT; $(grep -hE 'GPU KV cache size|Maximum concurrency' $O/logs/vllm.log | tail -2 | cut -c1-160 | tr '\n' ' ')"
( HENV; cd $O && exec setsid $DOPT_PY -c "import beam_collect; beam_collect.main()" --roots $D/roots.json --starts $D/starts \
    --out $O --base-url http://127.0.0.1:$PORT/v1 --tokenizer $SNAP --conc-roots $CONC ) >> $O/logs/collect.log 2>&1 &
MP=$!; wait $MP; RC=$?
stop_all; trap - EXIT
log "collection END rc=$RC ($(ls $O/roots/*/DONE.json 2>/dev/null | wc -l) roots done)"
exit $RC
