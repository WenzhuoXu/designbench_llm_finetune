#!/bin/bash
# cbd1 Stream 2 on Orchard (coordinator 12-22, "Stream 2 roots queued behind Stream 1 on the same servers"), body of chain
# stage 98v3_cbd1s2_27b: base Qwen3.8-27B with 98v2's servers and flags (two vLLM servers, tensor parallel 2 on GPUs {0,1}
# and {2,3}, bf16, max-model-len 131072, gpu-memory-utilization 0.90, max-num-seqs 64, prefix caching, node-local weights
# /tmp/cbd1_s1_27b, ninja / CUDA build env), one s2_collect.py collector per server over its half of the DAgger window
# starts (cbd1_s2/roots_s2.json from s2_prep.py: one stage of W = 3 continuations of H_f calls per start, Stream 1's
# oracle, beam_collect.py imported unchanged from cbd1_s1/code). Every finished start keeps its DONE.json; a rerun skips it.
# Chain USR1 -> stop, exit 75 (resumable); cbd1_s2/STOP -> exit 0. A start failure writes cbd1_s2/ABORTED and exits 0.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; D1=$R9/cbd1_s1; D=$R9/cbd1_s2; C=$D/code; C1=$D1/code; I=$R9/impl_mfr1; O=$D/s2
SNAP=$D1/hf/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
PY=$W/envs/verl/bin/python
H=$R9/harness_rs1
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}; ME=98v3_cbd1s2_27b
CONC=${CONC:-16}
mkdir -p $O/logs $O/cache/fin_t4 $O/cache/fin_t3 $O/cache/op1p $O/tmp $D/cache
LOG=$O/RUN_LOG.txt
log() { echo "$(date '+%F %T') [cbd1 s2 orchard] $*" | tee -a $LOG; }
abort() { log "ABORT: $*"; echo "$(date '+%F %T') $*" > $D/ABORTED; exit 0; }
. $CHAIN_DIR/code/usr1_boundary.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
L=/tmp/cbd1_s1_cache; mkdir -p $L/tmp
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 TMPDIR=$L/tmp
export HF_HOME=$L/hf TRITON_CACHE_DIR=$L/triton TORCHINDUCTOR_CACHE_DIR=$L/inductor
export VLLM_CACHE_ROOT=$L/vllm CUDA_CACHE_PATH=$L/nv VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
export XDG_CACHE_HOME=$L/xdg FLASHINFER_WORKSPACE_BASE=$L/flashinfer
[ "$(cat $H/COMMIT)" = 55159df ] && [ -f $H/dopt/FORMAT_V2 ] || abort "harness $H is not 55159df"
( cd $C && md5sum -c --quiet MD5SUMS_s2 ) || abort "code md5 mismatch"
( cd $C1 && md5sum -c --quiet MD5SUMS_s1o2 ) || abort "Stream 1 code md5 mismatch"
( cd $SNAP && [ -s $D1/logs/verify_27b.txt ] && ! grep -q '^BAD' $D1/logs/verify_27b.txt ) || abort "27B weights not verified"
IFS=, read -r -a G <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
[ ${#G[@]} -ge 4 ] || abort "need 4 GPUs, have CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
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

SOLV=$W/dopt/solvers
HENV() {
  export DOPT_CODE=$H; source $SOLV/env.sh; [ -f $SOLV/env_pinned.sh ] && source $SOLV/env_pinned.sh
  export DOPT_PY=${DOPT_PY:-$SOLV/bin/python_pinned}
  export DOPT_CODE=$H PYTHONPATH=$H:$I:$C:$C1
  export DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas AGF_TMP=$O/tmp/agf OMP_NUM_THREADS=1
  export DOPT_T4D1_KIT=$R9/t4d1_prep/kit DOPT_T4D1_FIN_SITE=$R9/t4d1_prep/site DOPT_T4D1_FIN_PYTHON=$DOPT_PY
  export DOPT_T4D1_FIN_CACHE=$O/cache/fin_t4 DOPT_PKB1_T3_KIT=$R9/pkb1_prep/kit_t3 DOPT_PKB1_T3_FIN_CACHE=$O/cache/fin_t3
  export DOPT_T1P_CACHE=$O/cache/op1p DOPT_T1P_QTABLE=$I/configs/q_table_fcr1.json DOPT_LS_STABLE=$I/configs/s_table_imp1.json
  mkdir -p $AGF_TMP
}
( HENV; K=$R9; PYTHONNOUSERSITE=1 PYTHONPATH=$K/t4d1_prep/site:$K/t4d1_prep/kit:$H:$I:$C:$C1 $DOPT_PY -c \
    "import quadprog, fin_t4d1, beam_collect, s2_collect, dopt_rl.fin_worker, dopt_rl.t4val, dopt_rl.t3val, dopt_rl.pkval, dopt_rl.t1tree" \
  && cd $K/pkb1_prep/kit_t3 && PYTHONNOUSERSITE=1 PYTHONPATH=$K/t4d1_prep/site:$K/pkb1_prep/kit_t3 $DOPT_PY -c "import fin_t3f, dopt.families" ) \
  > $O/logs/import_check.log 2>&1 || abort "oracle imports failed (logs/import_check.log)"

START=/tmp/${ME}_body_${SLURM_JOB_ID:-$$}; touch $START
log "start pid $$ job ${SLURM_JOB_ID:-x} on $(hostname) GPUs ${G[*]}, model $SNAP, conc roots $CONC per server"
SP=(); CP=()
stop_all() { local p; for p in "${CP[@]}" "${SP[@]}"; do ub_stop_tree $ME $p 120; done; }
PORTS=()
for s in 0 1; do
  PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  PORTS+=($PORT)
  ( unset PYTHONPATH LD_LIBRARY_PATH ROCR_VISIBLE_DEVICES GPU_DEVICE_ORDINAL HIP_VISIBLE_DEVICES
    NV=/usr/local/cuda-13.0; [ -d $NV ] && export CUDA_HOME=$NV PATH=$NV/bin:$PATH
    export PATH=$(dirname $PY):$W/envs/kshot/bin:$PATH CUDA_VISIBLE_DEVICES=${G[$((2*s))]},${G[$((2*s+1))]}
    exec setsid $PY -m vllm.entrypoints.openai.api_server --model $LS \
      --served-model-name rl9b --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 131072 \
      --tensor-parallel-size 2 --gpu-memory-utilization 0.90 --max-num-seqs 64 --enable-prefix-caching \
      --limit-mm-per-prompt '{"image":0,"video":0}' ) > $O/logs/vllm_$s.${SLURM_JOB_ID:-x}.log 2>&1 &
  SP+=($!)
done
trap 'stop_all' EXIT
T0=$(date +%s)
for s in 0 1; do
  until curl -sf "http://127.0.0.1:${PORTS[$s]}/v1/models" 2>/dev/null | grep -q '"rl9b"'; do
    kill -0 ${SP[$s]} 2>/dev/null || { stop_all; trap - EXIT; abort "vLLM $s exited ($(grep -iE 'error' $O/logs/vllm_$s.${SLURM_JOB_ID:-x}.log | tail -2 | cut -c1-300))"; }
    [ $(( $(date +%s) - T0 )) -lt 3600 ] || { stop_all; trap - EXIT; abort "vLLM $s not ready in 60 min"; }
    if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
      log "chain USR1 during vLLM start: stopped (resumable)"; stop_all; trap - EXIT; ub_fix_marker $ME; rm -f $START; exit 75
    fi
    sleep 10
  done
  log "vLLM $s ready ($(( $(date +%s) - T0 )) s) on 127.0.0.1:${PORTS[$s]}; $(grep -hE 'GPU KV cache size|Maximum concurrency' $O/logs/vllm_$s.${SLURM_JOB_ID:-x}.log | tail -2 | cut -c1-160 | tr '\n' ' ')"
done
for s in 0 1; do
  half=$D/roots_s2_$([ $s -eq 0 ] && echo a || echo b).txt
  ( HENV; cd $O && exec setsid $DOPT_PY -c "import s2_collect; s2_collect.main()" --roots $D/roots_s2.json \
      --starts $D/starts --out $O --base-url http://127.0.0.1:${PORTS[$s]}/v1 --tokenizer $SNAP --conc-roots $CONC \
      --s1-roots $D1/s1/roots --only "$(paste -sd, $half)" ) >> $O/logs/collect_$s.log 2>&1 &
  CP+=($!)
done
while kill -0 ${CP[0]} 2>/dev/null || kill -0 ${CP[1]} 2>/dev/null; do
  if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
    log "chain USR1: stopping collectors and servers (a rerun resumes after each root's last stage)"
    ub_fix_marker $ME; stop_all; trap - EXIT; ub_fix_marker $ME; rm -f $START; exit 75
  fi
  if [ -e $D/STOP ]; then
    log "cbd1_s2/STOP: stopping (completed starts kept)"; stop_all; trap - EXIT; rm -f $START; exit 0
  fi
  sleep 30
done
stop_all; trap - EXIT; rm -f $START
n=$(cat $D/roots_s2_a.txt $D/roots_s2_b.txt | while read -r r; do [ -s $O/roots/$r/DONE.json ] && echo $r; done | wc -l)
t=$(cat $D/roots_s2_a.txt $D/roots_s2_b.txt | wc -l)
log "collection END: $n of $t Stream 2 starts done"
[ "$n" -eq "$t" ] || { echo "$(date '+%F %T') $((t - n)) starts without DONE.json (collect_*.log)" > $D/INCOMPLETE; }
exit 0
