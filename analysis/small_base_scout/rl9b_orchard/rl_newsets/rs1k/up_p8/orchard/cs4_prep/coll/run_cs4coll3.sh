#!/bin/bash
# cs4's fresh 9B collection on the chain's four H100s (body of chain stage 98zr_cs4coll3_9b; STAGE16_CS4_RESOLUTION.md, "Cold-start corpus").
# merged_imp1g17 (T1pub, T1s) on GIMP and merged_fcr1g17 (T4, T3, T2pub) on GFCR (one engine a GPU, the readings' .90 memory share); client
# cs4_coll3.py on cs4/plan.jsonl. Every finished session and its value are on disk; a rerun resumes.
# Ends: budget used -> 0 (cs4/coll/DONE); cs4/STOP_COLL3 -> 0; chain USR1 -> 75; an abort writes cs4/ABORTED_COLL3, a chain LOG line, exits 0.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; CS=$R9/cs4; C=$CS/code; O=${CS4_OUT:-$CS/coll}; PLAN=${CS4_PLAN:-$CS/plan.jsonl}
PY=$W/envs/verl/bin/python; CIMP=${CIMP:-110}; CFCR=${CFCR:-200}; GIMP=${GIMP:-0}; GFCR=${GFCR:-1 2 3}; NVAL=${NVAL:-24}
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}; ME=98zr_cs4coll3_9b
mkdir -p $O/logs
log() { echo "$(date '+%F %T') [cs4 coll] $*" | tee -a $O/RUN_LOG.txt; }
abort() { log "ABORT: $*"; echo "$(date '+%F %T') $*" > $CS/ABORTED_COLL3
          echo "$(date '+%F %T') stage $ME ABORT: $* (exit 0; cs4/ABORTED_COLL3)" >> $CHAIN_DIR/LOG.txt; exit 0; }
. $CHAIN_DIR/code/usr1_boundary.sh
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START; rm -f $O/STOP
[ -s $PLAN ] || abort "$PLAN missing"
(cd $C && md5sum -c --quiet MD5SUMS) || abort "$C fails MD5SUMS"
(cd $R9/harness_rs1 && md5sum -c --quiet $R9/rs1_prep/HARNESS_RS1.md5) || abort "harness_rs1 fails HARNESS_RS1.md5"
(cd $R9/impl_rev16 && md5sum -c --quiet MD5SUMS) || abort "impl_rev16 fails MD5SUMS"
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || abort "$busy GPU(s) hold >= 5 GB after 10 min"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
L=/tmp/cs4_cache; mkdir -p $L/tmp
export TMPDIR=$L/tmp HF_HOME=$L/hf TRITON_CACHE_DIR=$L/triton TORCHINDUCTOR_CACHE_DIR=$L/inductor VLLM_CACHE_ROOT=$L/vllm CUDA_CACHE_PATH=$L/nv
export VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0 XDG_CACHE_HOME=$L/xdg FLASHINFER_WORKSPACE_BASE=$L/flashinfer
KIDS=(); VLS=(); MP=; declare -A URL PORTS
stop_kids() { for p in $MP "${KIDS[@]}"; do ub_stop_tree $ME $p 30; done; KIDS=(); MP=; }
trap 'stop_kids' EXIT
usr1() { [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; }
leave() {                                              # sessions in flight are given up to 5 min; every finished one is on disk
  touch $O/STOP; [ -n "$MP" ] && for i in $(seq 1 60); do kill -0 $MP 2>/dev/null || break; sleep 5; done
  stop_kids; trap - EXIT; rm -f $START
}
check() {
  usr1 && { log "chain USR1: stopping (resumable)"; ub_fix_marker $ME; leave; ub_fix_marker $ME; exit 75; }
  [ -e $CS/STOP_COLL3 ] && { log "STOP_COLL3: stopping (sessions kept)"; leave; exit 0; }
  for p in "${KIDS[@]}"; do kill -0 $p 2>/dev/null || abort "an engine ended early ($(grep -hE 'Error|error' ${VLS[*]} | tail -1 | cut -c1-300))"; done
}
for M in imp1g17 fcr1g17; do
  P=(); [ $M = imp1g17 ] && GS=$GIMP || GS=$GFCR
  for g in $GS; do
    PORT=$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
    VL=$O/logs/vllm_$(date +%m%d_%H%M)_${M}_g$g.log
    ( unset PYTHONPATH LD_LIBRARY_PATH ROCR_VISIBLE_DEVICES GPU_DEVICE_ORDINAL HIP_VISIBLE_DEVICES
      NV=/usr/local/cuda-13.0; [ -d $NV ] && export CUDA_HOME=$NV PATH=$NV/bin:$PATH
      export PATH=$(dirname $PY):$W/envs/kshot/bin:$PATH CUDA_VISIBLE_DEVICES=$(echo ${CUDA_VISIBLE_DEVICES:-0,1,2,3} | cut -d, -f$((g + 1)))
      exec setsid $PY -m vllm.entrypoints.openai.api_server --model $R9/merged_$M --served-model-name $M --host 127.0.0.1 --port $PORT \
        --dtype bfloat16 --max-model-len 131072 --gpu-memory-utilization 0.90 --max-num-seqs 128 --enable-prefix-caching \
        --limit-mm-per-prompt '{"image":0,"video":0}' ) > $VL 2>&1 &
    KIDS+=($!); VLS+=($VL); P+=($PORT); URL[$M]="${URL[$M]:+${URL[$M]},}http://127.0.0.1:$PORT/v1"
  done
  PORTS[$M]="${P[*]}"
done
T0=$(date +%s)
for M in imp1g17 fcr1g17; do
  for PORT in ${PORTS[$M]}; do
    until curl -sf "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q "\"$M\""; do
      check; [ $(( $(date +%s) - T0 )) -lt 1800 ] || abort "$M engines not ready in 30 min"; sleep 5
    done
  done
  log "$M: engines ready ($(( $(date +%s) - T0 )) s); $(grep -hE 'GPU KV cache size' ${VLS[-1]} | tail -1 | cut -c60-260)"
done
setsid bash $C/cs4_env.sh $C/cs4_coll3.py $PLAN $O ${URL[imp1g17]} ${URL[fcr1g17]} $R9/merged_fcr1g17 $CIMP $CFCR $NVAL >> $O/logs/client.log 2>&1 &
MP=$!
while kill -0 $MP 2>/dev/null; do check; sleep 10; done
wait $MP; RC=$?; MP=
[ $RC -eq 0 ] || abort "client rc=$RC ($(tail -1 $O/logs/client.log | cut -c1-300))"
log "client done: $(tail -1 $O/logs/client.log | cut -c1-600)"
grep -q '^END' <(tail -1 $O/logs/client.log) && touch $O/DONE
stop_kids; trap - EXIT; rm -f $START
exit 0
