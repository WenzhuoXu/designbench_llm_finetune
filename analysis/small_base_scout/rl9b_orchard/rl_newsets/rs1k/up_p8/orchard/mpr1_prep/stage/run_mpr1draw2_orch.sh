#!/bin/bash
# Stage 15 mpr1, re-draws of the base 27B (STAGE15_GEMINI_v2.md, coordinator's gate A5), body of chain stage 98zk_mpr1draw2_27b: two vLLM
# engines over two H100 each (draw27b.py), states of mpr1_build/enum/prompts.jsonl in order (T4 first, then T1pub), output mpr1_build/draws/
# draw_<g>.jsonl written every 24 states. Stops: mpr1_build/STOP_DRAW2 -> exit 0 (the pool is frozen with what is drawn); chain USR1 ->
# exit 75 (a restart skips the states already drawn). An abort writes mpr1_build/ABORTED_DRAW2, a line in the chain LOG, exits 0.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; M=$R9/mpr1_build; C=$M/code; O=$M/draws; D1=$R9/cbd1_s1
SNAP=$D1/hf/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}; ME=98zk_mpr1draw2_27b
PY=$W/envs/verl/bin/python
mkdir -p $O $M/logs
log() { echo "$(date '+%F %T') [mpr1 draw] $*" | tee -a $M/LOG.txt; }
abort() { log "ABORT: $*"; echo "$(date '+%F %T') $*" > $M/ABORTED_DRAW2
          echo "$(date '+%F %T') stage $ME ABORT: $* (exit 0; mpr1_build/ABORTED_DRAW2)" >> $CHAIN_DIR/LOG.txt; exit 0; }
. $CHAIN_DIR/code/usr1_boundary.sh
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START
[ -s $M/enum/prompts.jsonl ] || abort "mpr1_build/enum/prompts.jsonl missing"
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
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8
L=/tmp/cbd1_s1_cache; mkdir -p $L/tmp
export TMPDIR=$L/tmp HF_HOME=$L/hf TRITON_CACHE_DIR=$L/triton TORCHINDUCTOR_CACHE_DIR=$L/inductor VLLM_CACHE_ROOT=$L/vllm CUDA_CACHE_PATH=$L/nv
export VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0 XDG_CACHE_HOME=$L/xdg FLASHINFER_WORKSPACE_BASE=$L/flashinfer
KIDS=()
stop_kids() { for p in "${KIDS[@]}"; do ub_stop_tree $ME $p; done; KIDS=(); }
trap 'stop_kids' EXIT
for g in 0 1; do
  ( unset PYTHONPATH LD_LIBRARY_PATH ROCR_VISIBLE_DEVICES GPU_DEVICE_ORDINAL HIP_VISIBLE_DEVICES
    NV=/usr/local/cuda-13.0; [ -d $NV ] && export CUDA_HOME=$NV PATH=$NV/bin:$PATH
    export PATH=$(dirname $PY):$W/envs/kshot/bin:$PATH CUDA_VISIBLE_DEVICES=$(echo ${CUDA_VISIBLE_DEVICES:-0,1,2,3} | cut -d, -f$((2 * g + 1)),$((2 * g + 2)))
    exec setsid $PY $C/draw27b.py $LS $M/enum/prompts.jsonl $O/draw_t$g.jsonl $g 2 2 ) >> $M/logs/draw_t$g.log 2>&1 &
  KIDS+=($!)
done
log "started on $(hostname): $(wc -l < $M/enum/prompts.jsonl) states, 2 engines (pids ${KIDS[*]})"
while :; do
  alive=0; for p in "${KIDS[@]}"; do kill -0 $p 2>/dev/null && alive=1; done
  [ $alive -eq 0 ] && break
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping (resumable)"; ub_fix_marker $ME; stop_kids; trap - EXIT; ub_fix_marker $ME; rm -f $START; exit 75
  fi
  if [ -e $M/STOP_DRAW2 ]; then log "STOP_DRAW2: stopping, $(cat $O/draw_*.jsonl | wc -l) states drawn"; stop_kids; trap - EXIT; rm -f $START; exit 0; fi
  sleep 10
done
trap - EXIT; rm -f $START
n=$(cat $O/draw_*.jsonl 2>/dev/null | wc -l)
[ "$(grep -l 'all done' $M/logs/draw_t[01].log 2>/dev/null | wc -l)" -eq 2 ] || abort "an engine ended early, $n states drawn ($(grep -hE 'Error|error' $M/logs/draw_*.log | tail -1 | cut -c1-300))"
log "all engines done: $n states drawn"
exit 0
