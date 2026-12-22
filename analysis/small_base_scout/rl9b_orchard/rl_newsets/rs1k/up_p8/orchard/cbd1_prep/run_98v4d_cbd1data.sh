#!/bin/bash
# run_98v4d_cbd1data.sh: body of chain stage 98v4d_cbd1data (coordinator 12-22, SFT_GEMINI.md amendments 11-12: y+ and y-
# thoughts by condensation with the base 27B; replaces Gate 4's rationalisation). Reads stage 98v4's turns
# (cbd1_s4/turns.jsonl), stage 98v4b's units (cbd1_s4b/gen/turns: x_t, y-, Gate 5; cbd1_s4b/gen/paired: Gate 2) and
# Stream 3's pairs (cbd1_s4/s3/pairs_s3.jsonl); writes only in cbd1_s4d and cbd1_s5d/data (read by stage 98v5d).
#   1. condense   base Qwen3.8-27B, two TP2 servers on the four GPUs (the digest step's flags, node-local weights),
#                 non-thinking; client concurrency 128 (64 a server); cbd1_s4d/code/cbd_cond.py cond (y+ from z_27B, y- from
#                 M_RL's own reply, checks and masks of amendments 11-12; L_cap and W_q50 from cbd1_s4d/lcapw.json)
#   2. assemble   pairs of Streams 1-2 + Stream 3 (forecast mask), counts.json
#   3. plan       cbd_plan.py plan and anchors as in 98v4; DATA.md5; DATA_DONE in cbd1_s4d and cbd1_s5d/data
# Chain USR1 -> servers stopped, exit 75 (resumable). cbd1_s4d/STOP -> exit 0. A failure writes cbd1_s4d/ABORTED and
# exits 0 (no .failed marker); stage 98v5d then finds no DATA_DONE and ends the same way.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; D4=$R9/cbd1_s4; D4B=$R9/cbd1_s4b; D4D=$R9/cbd1_s4d; D5=$R9/cbd1_s5d; CB=$D4D/code
D1=$R9/cbd1_s1; D2=$R9/cbd1_s2; C1=$D1/code; I=$R9/impl_mfr1; H=$R9/harness_rs1
SNAP=$D1/hf/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
MRL=$R9/merged_fcr1g17
PY=$W/envs/verl/bin/python; KPY=$W/envs/kshot/bin/python
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}; ME=98v4d_cbd1data
G=$D4D/gen; mkdir -p $D4D/logs $G $D5/data
LOG=$D4D/RUN_LOG.txt
log() { echo "$(date '+%F %T') [cbd1 data] $*" | tee -a $LOG; }
abort() { log "ABORT: $*"; echo "$(date '+%F %T') $*" > $D4D/ABORTED; exit 0; }
. $CHAIN_DIR/code/usr1_boundary.sh
[ -e $D4D/DATA_DONE ] && { log "DATA_DONE present: nothing to do"; exit 0; }
[ -e $D4D/STOP ] && { log "cbd1_s4d/STOP present: nothing to do"; exit 0; }
( cd $CB && md5sum -c --quiet MD5SUMS_s4d ) || abort "code md5 mismatch (MD5SUMS_s4d)"
( cd $C1 && md5sum -c --quiet MD5SUMS_s1o2 ) || abort "beam_collect md5 mismatch"
[ -s $MRL/MERGE.json ] || abort "$MRL/MERGE.json missing"
( [ -s $D1/logs/verify_27b.txt ] && ! grep -q '^BAD' $D1/logs/verify_27b.txt ) || abort "27B weights not verified"
START=/tmp/${ME}_body_${SLURM_JOB_ID:-$$}; touch $START
usr1() { [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; }
L=/tmp/cbd1_s4d_cache; mkdir -p $L/tmp
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$L/tmp HF_HOME=$L/hf TRITON_CACHE_DIR=$L/triton TORCHINDUCTOR_CACHE_DIR=$L/inductor
export VLLM_CACHE_ROOT=$L/vllm CUDA_CACHE_PATH=$L/nv VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
export XDG_CACHE_HOME=$L/xdg FLASHINFER_WORKSPACE_BASE=$L/flashinfer
export CBD_STOP_FILE=$D4D/STOP
SOLV=$W/dopt/solvers; O=$D4/cpu
export W R9 D4 D4B D4D CB C1 I H SOLV O     # read by HENV inside the steps' own bash
HENV() {   # the oracle environment of stage 98v2 (run_cpu_orch.sh), caches of this stage
  mkdir -p $O/cache/fin_t4 $O/cache/fin_t3 $O/cache/op1p $O/tmp/agf
  export DOPT_CODE=$H; source $SOLV/env.sh; [ -f $SOLV/env_pinned.sh ] && source $SOLV/env_pinned.sh
  export DOPT_PY=${DOPT_PY:-$SOLV/bin/python_pinned} DOPT_CODE=$H OMP_NUM_THREADS=1
  export DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas AGF_TMP=$O/tmp/agf
  export DOPT_T4D1_KIT=$R9/t4d1_prep/kit DOPT_T4D1_FIN_SITE=$R9/t4d1_prep/site DOPT_T4D1_FIN_PYTHON=$DOPT_PY
  export DOPT_T4D1_FIN_CACHE=$O/cache/fin_t4 DOPT_PKB1_T3_KIT=$R9/pkb1_prep/kit_t3 DOPT_PKB1_T3_FIN_CACHE=$O/cache/fin_t3
  export DOPT_T1P_CACHE=$O/cache/op1p DOPT_T1P_QTABLE=$I/configs/q_table_fcr1.json DOPT_LS_STABLE=$I/configs/s_table_imp1.json
  export PYTHONNOUSERSITE=1 PYTHONPATH=$R9/t4d1_prep/site:$R9/t4d1_prep/kit:$H:$I:$CB:$C1
}
CP=""
bg() {   # LOGFILE CMD...: one step in a session of its own; USR1 -> 75, STOP -> 0
  local lf=$1; shift
  setsid "$@" >> $lf 2>&1 &
  CP=$!
  while kill -0 $CP 2>/dev/null; do
    if usr1; then log "chain USR1: stopping (resumable)"; ub_fix_marker $ME; stop_all; ub_fix_marker $ME; rm -f $START; exit 75; fi
    if [ -e $D4D/STOP ]; then log "cbd1_s4d/STOP: stopping (written outputs kept)"; stop_all; rm -f $START; exit 0; fi
    sleep 20
  done
  wait $CP; local rc=$?; CP=""; return $rc
}
SP=(); URLS=""
stop_all() { local p; [ -n "$CP" ] && ub_stop_tree $ME $CP 60; for p in "${SP[@]}"; do ub_stop_tree $ME $p 120; done; SP=(); CP=""; }
trap 'stop_all' EXIT
gpus_free() {
  local i busy
  for i in $(seq 1 20); do
    busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
    [ "$busy" -eq 0 ] && return 0; sleep 30
  done
  return 1
}
IFS=, read -r -a GP <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
[ ${#GP[@]} -ge 4 ] || abort "need 4 GPUs, have CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
wait_ready() {   # TAG: every URL of URLS serves rl9b (60 min)
  local U T0=$(date +%s) p
  for U in ${URLS//,/ }; do
    until curl -sf "$U/models" 2>/dev/null | grep -q '"rl9b"'; do
      for p in "${SP[@]}"; do kill -0 $p 2>/dev/null || { stop_all; abort "a vLLM server ($1) exited ($(grep -ihE 'error' $D4D/logs/vllm_$1_*.log | tail -2 | cut -c1-300))"; }; done
      [ $(( $(date +%s) - T0 )) -lt 3600 ] || { stop_all; abort "vLLM ($1) not ready in 60 min"; }
      if usr1; then log "chain USR1 during vLLM start (resumable)"; ub_fix_marker $ME; stop_all; ub_fix_marker $ME; rm -f $START; exit 75; fi
      sleep 10
    done
  done
  log "vLLM $1 ready ($(( $(date +%s) - T0 )) s): $URLS"
}
port() { $PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }

# ---- inputs of stage 98v4 (read only)
[ -e $D4B/MRL_DONE ] || abort "stage 98v4b has no MRL_DONE (its units are the inputs)"
[ -s $D4/turns.jsonl ] && [ -s $D4D/lcapw.json ] || abort "98v4 turns / cbd1_s4d/lcapw.json missing"
DRC=""
for tag in a b; do [ -s $D4/drc_$tag/COUNT.txt ] && { DRC=$D4/drc_$tag/roots; break; }; done
log "inputs: $(wc -l < $D4/turns.jsonl) turns; 98v4b units: paired $(ls $D4B/gen/paired | wc -l), turns $(ls $D4B/gen/turns | wc -l); drc ${DRC:-none}"
export CBD_PATH_MAP="/storage/wxu/cbd1/s1/roots=${DRC:-/nonexistent};/storage/wxu/cbd1/starts=$D1/starts"
gpus_free || abort "GPUs hold >= 5 GB after 10 min"

# ---- 1. condense: base 27B, two TP2 servers (all four GPUs)
if [ ! -e $D4D/COND_DONE ]; then
  LS=/tmp/cbd1_s1_27b
  if [ ! -e $LS/.copied ]; then
    log "copying the 27B weights to $LS"
    rm -rf $LS.tmp && cp -rL $SNAP $LS.tmp || abort "weight copy to $LS failed"
    [ "$(cd $SNAP && find -L . -type f -printf '%P %s\n' | sort | md5sum)" = "$(cd $LS.tmp && find . -type f -printf '%P %s\n' | sort | md5sum)" ] \
      || abort "weight copy size mismatch"
    touch $LS.tmp/.copied && rm -rf $LS && mv $LS.tmp $LS
  fi
  SP=(); URLS=""
  for s in 0 1; do
    PORT=$(port)
    ( unset PYTHONPATH LD_LIBRARY_PATH ROCR_VISIBLE_DEVICES GPU_DEVICE_ORDINAL HIP_VISIBLE_DEVICES
      NV=/usr/local/cuda-13.0; [ -d $NV ] && export CUDA_HOME=$NV PATH=$NV/bin:$PATH
      export PATH=$(dirname $PY):$W/envs/kshot/bin:$PATH CUDA_VISIBLE_DEVICES=${GP[$((2*s))]},${GP[$((2*s+1))]}
      exec setsid $PY -m vllm.entrypoints.openai.api_server --model $LS \
        --served-model-name rl9b --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 131072 \
        --tensor-parallel-size 2 --gpu-memory-utilization 0.90 --max-num-seqs 64 --enable-prefix-caching \
        --limit-mm-per-prompt '{"image":0,"video":0}' ) > $D4D/logs/vllm_27b_$s.${SLURM_JOB_ID:-x}.log 2>&1 &
    SP+=($!); URLS="${URLS:+$URLS,}http://127.0.0.1:$PORT/v1"
  done
  wait_ready 27b
  bg $D4D/logs/cond.log bash -c "$(declare -f HENV); HENV; cd $D4D && exec \$DOPT_PY $CB/cbd_cond.py cond --turns $D4/turns.jsonl --units $D4B/gen/turns --paired $D4B/gen/paired --out $G --base-url $URLS --tok9 $MRL --lcapw $D4D/lcapw.json --conc 128" \
    || { stop_all; abort "condense failed ($(tail -2 $D4D/logs/cond.log | tr '\n' ' ' | cut -c1-300))"; }
  stop_all
  date > $D4D/COND_DONE
  log "condensed: $(ls $G/cond | wc -l) turn files; $(tail -1 $D4D/logs/cond.log | cut -c1-200)"
fi

# ---- 2. assemble, 3. plan + anchors
bg $D4D/logs/assemble.log bash -c "$(declare -f HENV); HENV; cd $D4D && exec \$DOPT_PY $CB/cbd_cond.py assemble --turns $D4/turns.jsonl --units $D4B/gen/turns --paired $D4B/gen/paired --out $G --tok9 $MRL --s3 $D4/s3/pairs_s3.jsonl" \
  || abort "assemble failed ($(tail -2 $D4D/logs/assemble.log | tr '\n' ' ' | cut -c1-300))"
[ -s $G/pairs.jsonl ] || abort "assemble wrote no pair"
cp $G/pairs.jsonl $D5/data/pairs.jsonl.tmp && mv $D5/data/pairs.jsonl.tmp $D5/data/pairs.jsonl && cp $G/counts.json $D5/data/counts.json
python3 $CB/cbd_plan.py plan $D5/data/pairs.jsonl $D5/data --per-batch 64 > $D4D/logs/plan.log 2>&1 || abort "plan failed ($(tail -2 $D4D/logs/plan.log))"
python3 $CB/cbd_plan.py anchors $R9/mfr1_prep/anchor_t2pub/pool.jsonl $R9/pool_pkb1/pool.jsonl $D5/data --per-family 16 \
  > $D4D/logs/anchors.log 2>&1 || abort "anchor pool failed ($(tail -2 $D4D/logs/anchors.log))"
( cd $D5/data && md5sum pairs.jsonl plan.json anchor_pool.jsonl QUOTAS.json > DATA.md5 )
log "data: $(cat $D4D/logs/plan.log | tr '\n' ' ' | cut -c1-600); $(cat $D4D/logs/anchors.log | cut -c1-300)"
log "counts per family and gate: $(python3 -c "import json; print(json.dumps(json.load(open('$D5/data/counts.json'))))" | cut -c1-8000)"
~/bin/gbk.sh $D5/data orchard/project/dopt_b1_9b/cbd1_s5d_data keep >> $D4D/logs/backup.log 2>&1 && log "data backed up (orchard/project/dopt_b1_9b/cbd1_s5d_data)"
date > $D4D/DATA_DONE; cp $D4D/DATA_DONE $D5/data/DATA_DONE
trap - EXIT; rm -f $START
exit 0
