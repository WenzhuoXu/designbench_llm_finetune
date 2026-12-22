#!/bin/bash
# run_98v4b_cbd1data.sh: body of chain stage 98v4b_cbd1data (coordinator 12-22, SFT_GEMINI.md amendment 10: Gate 4 repair).
# Runs after stage 98v4_cbd1data, which is ended by cbd1_s4/STOP once this stage is installed. Reads stage 98v4's outputs
# (cbd1_s4: turns.jsonl, roots.jsonl, lcap.json, gen/digest, gen/paired, gen/turns, s3/pairs_s3.jsonl) and writes only in
# cbd1_s4b and $D5/data (the data stage 98v5 reads, as 98v4 would have):
#   4. M_RL units   merged_fcr1g17 on four TP1 servers (98u's flags), client concurrency 256 (64 a server): paired
#                   rollouts of stage 98v4 copied, the missing ones run; every turn unit of 98v4 keeps its x, y- and Gate 5
#                   drop and redoes Gate 4 under amendment 10 (cbd1_s4b/code/cbd_gen.py mrl --reuse); turns without a
#                   98v4 unit run Gates 5 and 4; Stream 1 turns whose root already fails Gate 2 get no unit
#   5. assemble     Gate 2, forecast sentences masked (mask 0) on y+ and y- of every pair, Stream 3 included
#   6. plan         cbd_plan.py plan and anchors as in 98v4; DATA.md5; DATA_DONE in cbd1_s4b and $D5/data
# Chain USR1 -> servers stopped, exit 75 (resumable). cbd1_s4b/STOP -> exit 0. A failure writes cbd1_s4b/ABORTED and
# exits 0 (no .failed marker); stage 98v5 then finds no DATA_DONE and ends the same way.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; D4=$R9/cbd1_s4; D4B=$R9/cbd1_s4b; D5=$R9/cbd1_s5; CB=$D4B/code
D1=$R9/cbd1_s1; D2=$R9/cbd1_s2; C1=$D1/code; I=$R9/impl_mfr1; H=$R9/harness_rs1
SNAP=$D1/hf/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
MRL=$R9/merged_fcr1g17
PY=$W/envs/verl/bin/python; KPY=$W/envs/kshot/bin/python
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}; ME=98v4b_cbd1data
G=$D4B/gen; mkdir -p $D4B/logs $G $D5/data
LOG=$D4B/RUN_LOG.txt
log() { echo "$(date '+%F %T') [cbd1 data] $*" | tee -a $LOG; }
abort() { log "ABORT: $*"; echo "$(date '+%F %T') $*" > $D4B/ABORTED; exit 0; }
. $CHAIN_DIR/code/usr1_boundary.sh
[ -e $D4B/DATA_DONE ] && { log "DATA_DONE present: nothing to do"; exit 0; }
[ -e $D4B/STOP ] && { log "cbd1_s4b/STOP present: nothing to do"; exit 0; }
( cd $CB && md5sum -c --quiet MD5SUMS_s4b ) || abort "code md5 mismatch (MD5SUMS_s4b)"
( cd $C1 && md5sum -c --quiet MD5SUMS_s1o2 ) || abort "beam_collect md5 mismatch"
[ -s $MRL/MERGE.json ] || abort "$MRL/MERGE.json missing"
( [ -s $D1/logs/verify_27b.txt ] && ! grep -q '^BAD' $D1/logs/verify_27b.txt ) || abort "27B weights not verified"
START=/tmp/${ME}_body_${SLURM_JOB_ID:-$$}; touch $START
usr1() { [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; }
L=/tmp/cbd1_s4b_cache; mkdir -p $L/tmp
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$L/tmp HF_HOME=$L/hf TRITON_CACHE_DIR=$L/triton TORCHINDUCTOR_CACHE_DIR=$L/inductor
export VLLM_CACHE_ROOT=$L/vllm CUDA_CACHE_PATH=$L/nv VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
export XDG_CACHE_HOME=$L/xdg FLASHINFER_WORKSPACE_BASE=$L/flashinfer
export CBD_STOP_FILE=$D4B/STOP
SOLV=$W/dopt/solvers; O=$D4/cpu
export W R9 D4 D4B CB C1 I H SOLV O     # read by HENV inside the steps' own bash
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
    if [ -e $D4B/STOP ]; then log "cbd1_s4b/STOP: stopping (written outputs kept)"; stop_all; rm -f $START; exit 0; fi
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
      for p in "${SP[@]}"; do kill -0 $p 2>/dev/null || { stop_all; abort "a vLLM server ($1) exited ($(grep -ihE 'error' $D4B/logs/vllm_$1_*.log | tail -2 | cut -c1-300))"; }; done
      [ $(( $(date +%s) - T0 )) -lt 3600 ] || { stop_all; abort "vLLM ($1) not ready in 60 min"; }
      if usr1; then log "chain USR1 during vLLM start (resumable)"; ub_fix_marker $ME; stop_all; ub_fix_marker $ME; rm -f $START; exit 75; fi
      sleep 10
    done
  done
  log "vLLM $1 ready ($(( $(date +%s) - T0 )) s): $URLS"
}
port() { $PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }

# ---- inputs of stage 98v4 (read only)
[ -e $D4/GATES_DONE ] && [ -e $D4/DIGEST_DONE ] || abort "stage 98v4 has no GATES_DONE / DIGEST_DONE"
[ -s $D4/turns.jsonl ] && [ -s $D4/roots.jsonl ] && [ -s $D4/lcap.json ] || abort "98v4 turns / roots / lcap missing"
DRC=""
for tag in a b; do [ -s $D4/drc_$tag/COUNT.txt ] && { DRC=$D4/drc_$tag/roots; break; }; done
log "inputs: $(wc -l < $D4/turns.jsonl) turns, $(wc -l < $D4/roots.jsonl) roots; 98v4 units: paired $(ls $D4/gen/paired | wc -l), turns $(ls $D4/gen/turns | wc -l); drc ${DRC:-none}"
export CBD_PATH_MAP="/storage/wxu/cbd1/s1/roots=${DRC:-/nonexistent};/storage/wxu/cbd1/starts=$D1/starts"
gpus_free || abort "GPUs hold >= 5 GB after 10 min"

# ---- 4. M_RL units: merged_fcr1g17, four TP1 servers
CHE=$W/cache/home_r3b
PYHOME="HOME=$CHE TRITON_HOME=$CHE TRITON_CACHE_DIR=$CHE/.triton/cache CUDA_CACHE_PATH=$CHE/.nv/ComputeCache \
FLASHINFER_WORKSPACE_BASE=$CHE TORCH_HOME=$CHE/.cache/torch MPLCONFIGDIR=$CHE/.config/matplotlib \
NUMBA_CACHE_DIR=$CHE/.cache/numba VLLM_CONFIG_ROOT=$CHE/.config/vllm"
if [ ! -e $D4B/MRL_DONE ]; then
  [ -e $CHE/.seeded ] || abort "$CHE not seeded"
  SP=(); URLS=""
  for g in 0 1 2 3; do
    PORT=$(port)
    ( unset PYTHONPATH LD_LIBRARY_PATH ROCR_VISIBLE_DEVICES GPU_DEVICE_ORDINAL HIP_VISIBLE_DEVICES
      export CUDA_VISIBLE_DEVICES=${GP[$g]}
      exec setsid env $PYHOME $KPY -m vllm.entrypoints.openai.api_server --model $MRL \
        --served-model-name rl9b --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 131072 \
        --gpu-memory-utilization 0.90 --max-num-seqs 64 --enable-prefix-caching \
        --limit-mm-per-prompt '{"image":0,"video":0}' ) > $D4B/logs/vllm_mrl_g$g.${SLURM_JOB_ID:-x}.log 2>&1 &
    SP+=($!); URLS="${URLS:+$URLS,}http://127.0.0.1:$PORT/v1"
  done
  wait_ready mrl
  bg $D4B/logs/mrl.log bash -c "$(declare -f HENV); HENV; cd $D4B && exec \$DOPT_PY $CB/cbd_gen.py mrl --turns $D4/turns.jsonl --roots $D4/roots.jsonl --out $G --reuse $D4/gen --base-url $URLS --tokenizer $MRL --lcap $D4/lcap.json --conc 256" \
    || { stop_all; abort "M_RL units failed ($(tail -2 $D4B/logs/mrl.log | tr '\n' ' ' | cut -c1-300))"; }
  stop_all
  date > $D4B/MRL_DONE
  log "M_RL units: paired $(ls $G/paired | wc -l), turns $(ls $G/turns | wc -l); $(tail -1 $D4B/logs/mrl.log | cut -c1-200)"
fi

# ---- 5. assemble, 6. plan + anchors
bg $D4B/logs/assemble.log bash -c "$(declare -f HENV); HENV; cd $D4B && exec \$DOPT_PY $CB/cbd_gen.py assemble --turns $D4/turns.jsonl --roots $D4/roots.jsonl --out $G --tokenizer $MRL --lcap $D4/lcap.json --s3 $D4/s3/pairs_s3.jsonl" \
  || abort "assemble failed ($(tail -2 $D4B/logs/assemble.log | tr '\n' ' ' | cut -c1-300))"
[ -s $G/pairs.jsonl ] || abort "assemble wrote no pair"
cp $G/pairs.jsonl $D5/data/pairs.jsonl.tmp && mv $D5/data/pairs.jsonl.tmp $D5/data/pairs.jsonl && cp $G/counts.json $D5/data/counts.json
python3 $CB/cbd_plan.py plan $D5/data/pairs.jsonl $D5/data --per-batch 64 > $D4B/logs/plan.log 2>&1 || abort "plan failed ($(tail -2 $D4B/logs/plan.log))"
python3 $CB/cbd_plan.py anchors $R9/mfr1_prep/anchor_t2pub/pool.jsonl $R9/pool_pkb1/pool.jsonl $D5/data --per-family 16 \
  > $D4B/logs/anchors.log 2>&1 || abort "anchor pool failed ($(tail -2 $D4B/logs/anchors.log))"
( cd $D5/data && md5sum pairs.jsonl plan.json anchor_pool.jsonl QUOTAS.json > DATA.md5 )
log "data: $(cat $D4B/logs/plan.log | tr '\n' ' ' | cut -c1-600); $(cat $D4B/logs/anchors.log | cut -c1-300)"
log "counts per family and gate: $(python3 -c "import json; print(json.dumps(json.load(open('$D5/data/counts.json'))))" | cut -c1-8000)"
~/bin/gbk.sh $D5/data orchard/project/dopt_b1_9b/cbd1_s5_data keep >> $D4B/logs/backup.log 2>&1 && log "data backed up (orchard/project/dopt_b1_9b/cbd1_s5_data)"
date > $D4B/DATA_DONE; cp $D4B/DATA_DONE $D5/data/DATA_DONE
trap - EXIT; rm -f $START
exit 0
