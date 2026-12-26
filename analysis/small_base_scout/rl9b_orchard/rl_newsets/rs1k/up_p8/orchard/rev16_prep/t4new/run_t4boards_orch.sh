#!/bin/bash
# T4 board pool on the chain's four H100s (body of chain stage 98zn_t4boards_27b; coordinator 12-26, order 3): one plain-prompt 40-call
# episode of the base 27B per board of rev16_build/t4new/records_orch.jsonl (disjoint from the drc list), the stored 27B contract
# (bf16, max-model-len 131072, max-num-seqs 64, no prefix cache; client t4new_ep2.py). Two engines over two GPUs each.
# CONC = 0.9 x cache tokens / (mean late prompt + mean reply) = 0.9 x 1,395,188 / (18,700 + 7,250) = 48 an engine.
# Ends: every round done -> 0; another runnable stage in the chain, or t4new/STOP_ORCH -> 0 after the decisions in flight (kept, a later
# stage resumes); chain USR1 -> 75; an abort writes t4new/ABORTED_ORCH, a line in the chain LOG, exits 0.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; T=$R9/rev16_build/t4new; C=$R9/rev16_build/code; O=$T/run_orch; D1=$R9/cbd1_s1
SNAP=$D1/hf/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
H=$R9/harness_rs1; SOLV=$W/dopt/solvers; PY=$W/envs/verl/bin/python; CONC=${CONC:-96}
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}; ME=98zn_t4boards_27b
mkdir -p $O/logs $O/ep
log() { echo "$(date '+%F %T') [t4 boards] $*" | tee -a $O/RUN_LOG.txt; }
abort() { log "ABORT: $*"; echo "$(date '+%F %T') $*" > $T/ABORTED_ORCH
          echo "$(date '+%F %T') stage $ME ABORT: $* (exit 0; rev16_build/t4new/ABORTED_ORCH)" >> $CHAIN_DIR/LOG.txt; exit 0; }
. $CHAIN_DIR/code/usr1_boundary.sh
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START; rm -f $O/STOP
[ -s $T/records_orch.jsonl ] || abort "records_orch.jsonl missing"
[ "$(cat $H/COMMIT)" = 55159df ] && [ -f $H/dopt/FORMAT_V2 ] || abort "harness $H is not 55159df"
( [ -s $D1/logs/verify_27b.txt ] && ! grep -q '^BAD' $D1/logs/verify_27b.txt ) || abort "27B weights not verified"
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || abort "$busy GPU(s) hold >= 5 GB after 10 min"
LS=/tmp/cbd1_s1_27b                                    # node-local copy of the verified weights, once per node
if [ ! -e $LS/.copied ]; then
  log "copying the weights to $LS"
  rm -rf $LS.tmp && cp -rL $SNAP $LS.tmp || abort "weight copy to $LS failed"
  [ "$(cd $SNAP && find -L . -type f -printf '%P %s\n' | sort | md5sum)" = "$(cd $LS.tmp && find . -type f -printf '%P %s\n' | sort | md5sum)" ] \
    || abort "weight copy size mismatch"
  touch $LS.tmp/.copied && rm -rf $LS && mv $LS.tmp $LS
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
L=/tmp/cbd1_s1_cache; mkdir -p $L/tmp
export TMPDIR=$L/tmp HF_HOME=$L/hf TRITON_CACHE_DIR=$L/triton TORCHINDUCTOR_CACHE_DIR=$L/inductor VLLM_CACHE_ROOT=$L/vllm CUDA_CACHE_PATH=$L/nv
export VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0 XDG_CACHE_HOME=$L/xdg FLASHINFER_WORKSPACE_BASE=$L/flashinfer
KIDS=(); PORTS=(); VLS=(); MP=
stop_kids() { for p in $MP "${KIDS[@]}"; do ub_stop_tree $ME $p 30; done; KIDS=(); MP=; }
trap 'stop_kids' EXIT
for g in 0 1; do
  PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  VL=$O/logs/vllm_$(date +%m%d_%H%M)_e$g.log
  ( unset PYTHONPATH LD_LIBRARY_PATH ROCR_VISIBLE_DEVICES GPU_DEVICE_ORDINAL HIP_VISIBLE_DEVICES
    NV=/usr/local/cuda-13.0; [ -d $NV ] && export CUDA_HOME=$NV PATH=$NV/bin:$PATH
    export PATH=$(dirname $PY):$W/envs/kshot/bin:$PATH CUDA_VISIBLE_DEVICES=$(echo ${CUDA_VISIBLE_DEVICES:-0,1,2,3} | cut -d, -f$((2 * g + 1)),$((2 * g + 2)))
    exec setsid $PY -m vllm.entrypoints.openai.api_server --model $LS --served-model-name rl9b --host 127.0.0.1 --port $PORT \
      --dtype bfloat16 --max-model-len 131072 --tensor-parallel-size 2 --gpu-memory-utilization 0.92 --max-num-seqs 64 \
      --no-enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' ) > $VL 2>&1 &
  KIDS+=($!); PORTS+=($PORT); VLS+=($VL)
done
log "engines starting on $(hostname) (pids ${KIDS[*]}), $(wc -l < $T/records_orch.jsonl) boards listed"
usr1() { [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; }
other() {                                              # another stage that the chain could run now
  local s n
  for s in $CHAIN_DIR/stages/*.sh; do
    n=$(basename $s .sh); [ $n = $ME ] && continue
    [ -e $CHAIN_DIR/stages/$n.done ] || [ -e $CHAIN_DIR/stages/$n.failed ] || { echo $n; return 0; }
  done
  return 1
}
leave() {                                              # decisions in flight are given up to 5 min; every finished one is on disk
  touch $O/STOP; [ -n "$MP" ] && for i in $(seq 1 60); do kill -0 $MP 2>/dev/null || break; sleep 5; done
  stop_kids; trap - EXIT; rm -f $START
}
check() {
  usr1 && { log "chain USR1: stopping (resumable)"; ub_fix_marker $ME; leave; ub_fix_marker $ME; exit 75; }
  local n
  n=$(other) && { log "stage $n waits: stopping (decisions kept)"; leave; exit 0; }
  [ -e $T/STOP_ORCH ] && { log "STOP_ORCH: stopping (decisions kept)"; leave; exit 0; }
  for p in "${KIDS[@]}"; do kill -0 $p 2>/dev/null || abort "an engine ended early ($(grep -hE 'Error|error' ${VLS[*]} | tail -1 | cut -c1-300))"; done
}
T0=$(date +%s)
for g in 0 1; do
  until curl -sf "http://127.0.0.1:${PORTS[$g]}/v1/models" 2>/dev/null | grep -q '"rl9b"'; do
    check; [ $(( $(date +%s) - T0 )) -lt 1800 ] || abort "engine $g not ready in 30 min"; sleep 5
  done
done
log "engines ready ($(( $(date +%s) - T0 )) s); $(grep -hE 'GPU KV cache size' ${VLS[0]} | tail -1 | cut -c60-260)"
( export DOPT_CODE=$H; source $SOLV/env.sh; [ -f $SOLV/env_pinned.sh ] && source $SOLV/env_pinned.sh
  export DOPT_CODE=$H PYTHONPATH=$H PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
  exec setsid $SOLV/bin/python_pinned $C/t4new_ep2.py $T/records_orch.jsonl $O http://127.0.0.1:${PORTS[0]}/v1,http://127.0.0.1:${PORTS[1]}/v1 $LS $CONC \
) >> $O/logs/client.log 2>&1 &
MP=$!
while kill -0 $MP 2>/dev/null; do check; sleep 10; done
wait $MP; RC=$?; MP=
[ $RC -eq 0 ] || abort "client rc=$RC ($(tail -1 $O/logs/client.log | cut -c1-300))"
log "client done: $(tail -1 $O/logs/client.log)"
stop_kids; trap - EXIT; rm -f $START
exit 0
