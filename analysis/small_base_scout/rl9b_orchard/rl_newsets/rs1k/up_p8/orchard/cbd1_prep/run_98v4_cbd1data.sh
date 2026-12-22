#!/bin/bash
# run_98v4_cbd1data.sh: body of chain stage 98v4_cbd1data (cbd1 build, coordinator 12-22; SFT_GEMINI.md 3.2-3.3 with the
# coordinator gate, amendments 1-8). Builds the CBD pair file, its batch plan and the four-family anchor pool for stage
# 98v5_cbd1_9b, from the finished Stream 1 roots (Orchard + the drc roots on Drive), the Stream 2 roots and Stream 3's
# harvest. Every step resumes: a rerun skips the roots, digests and units already written.
#   1. drc roots    gdrive:dopt_backup/drc/cbd1/s1_drc_b (drc's collector ended) else s1_drc_a (pushed 12-22 01:58);
#                   paths in them map to Orchard by CBD_PATH_MAP. Without either, Stream 1 is Orchard's roots alone.
#   2. Gates 1-3    cbd_gates.py --stream s1 (Orchard + drc roots) and --stream s2 (deterministic, CPU)
#   3. digests      base 27B on two TP2 servers (stage 98v2's flags and node-local weights), non-thinking, per turn
#   4. M_RL units   merged_fcr1g17 on four TP1 servers (98u's flags): Gate 2 paired continuations of the Stream 1 roots,
#                   Gate 5 y- and Gate 4 y+ candidates of every turn (cbd_gen.py mrl)
#   5. assemble     Gate 2 on the Stream 1 turns, Stream 3's pairs appended: $D5/data/pairs.jsonl + counts.json
#   6. plan         cbd_plan.py plan (64 pairs a batch, families in proportion, one epoch, no repeats) and anchors
#                   (T2pub of mfr1's anchor pool + T4 / T3 / T1pub of pool_pkb1; 16 each an update); DATA.md5
# Chain USR1 -> servers stopped, exit 75 (resumable). cbd1_s4/STOP -> exit 0. A failure writes cbd1_s4/ABORTED and
# exits 0 (no .failed marker); stage 98v5 then finds no DATA_DONE and ends the same way.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; D4=$R9/cbd1_s4; D5=$R9/cbd1_s5; CB=$D4/code
D1=$R9/cbd1_s1; D2=$R9/cbd1_s2; C1=$D1/code; I=$R9/impl_mfr1; H=$R9/harness_rs1
SNAP=$D1/hf/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
MRL=$R9/merged_fcr1g17
PY=$W/envs/verl/bin/python; KPY=$W/envs/kshot/bin/python
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}; ME=98v4_cbd1data
G=$D4/gen; mkdir -p $D4/logs $G $D5/data
LOG=$D4/RUN_LOG.txt
log() { echo "$(date '+%F %T') [cbd1 data] $*" | tee -a $LOG; }
abort() { log "ABORT: $*"; echo "$(date '+%F %T') $*" > $D4/ABORTED; exit 0; }
. $CHAIN_DIR/code/usr1_boundary.sh
[ -e $D4/DATA_DONE ] && { log "DATA_DONE present: nothing to do"; exit 0; }
[ -e $D4/STOP ] && { log "cbd1_s4/STOP present: nothing to do"; exit 0; }
( cd $CB && md5sum -c --quiet MD5SUMS_s4 ) || abort "code md5 mismatch (MD5SUMS_s4)"
( cd $C1 && md5sum -c --quiet MD5SUMS_s1o2 ) || abort "beam_collect md5 mismatch"
[ -s $MRL/MERGE.json ] || abort "$MRL/MERGE.json missing"
( [ -s $D1/logs/verify_27b.txt ] && ! grep -q '^BAD' $D1/logs/verify_27b.txt ) || abort "27B weights not verified"
START=/tmp/${ME}_body_${SLURM_JOB_ID:-$$}; touch $START
usr1() { [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; }
L=/tmp/cbd1_s4_cache; mkdir -p $L/tmp
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$L/tmp HF_HOME=$L/hf TRITON_CACHE_DIR=$L/triton TORCHINDUCTOR_CACHE_DIR=$L/inductor
export VLLM_CACHE_ROOT=$L/vllm CUDA_CACHE_PATH=$L/nv VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
export XDG_CACHE_HOME=$L/xdg FLASHINFER_WORKSPACE_BASE=$L/flashinfer
export CBD_STOP_FILE=$D4/STOP
SOLV=$W/dopt/solvers; O=$D4/cpu
export W R9 D4 CB C1 I H SOLV O     # read by HENV inside the steps' own bash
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
    if [ -e $D4/STOP ]; then log "cbd1_s4/STOP: stopping (written outputs kept)"; stop_all; rm -f $START; exit 0; fi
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
      for p in "${SP[@]}"; do kill -0 $p 2>/dev/null || { stop_all; abort "a vLLM server ($1) exited ($(grep -ihE 'error' $D4/logs/vllm_$1_*.log | tail -2 | cut -c1-300))"; }; done
      [ $(( $(date +%s) - T0 )) -lt 3600 ] || { stop_all; abort "vLLM ($1) not ready in 60 min"; }
      if usr1; then log "chain USR1 during vLLM start (resumable)"; ub_fix_marker $ME; stop_all; ub_fix_marker $ME; rm -f $START; exit 75; fi
      sleep 10
    done
  done
  log "vLLM $1 ready ($(( $(date +%s) - T0 )) s): $URLS"
}
port() { $PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }

# ---- 1. drc roots from Drive
DRC=""
for tag in b a; do
  if rclone lsf gdrive:dopt_backup/drc/cbd1/s1_drc_$tag/COUNT.txt --contimeout 30s --timeout 120s >/dev/null 2>&1; then
    if [ ! -s $D4/drc_$tag/COUNT.txt ]; then
      rm -rf $D4/drc_$tag.tmp && rclone copy gdrive:dopt_backup/drc/cbd1/s1_drc_$tag $D4/drc_$tag.tmp -l --contimeout 30s --timeout 600s \
        >> $D4/logs/drc_fetch.log 2>&1 && [ -s $D4/drc_$tag.tmp/COUNT.txt ] && mv $D4/drc_$tag.tmp $D4/drc_$tag \
        || { log "drc roots $tag: fetch failed (logs/drc_fetch.log)"; continue; }
    fi
    DRC=$D4/drc_$tag/roots; log "drc roots: $(cat $D4/drc_$tag/COUNT.txt) ($tag)"; break
  fi
done
[ -n "$DRC" ] || log "drc roots: none on Drive; Stream 1 = Orchard's roots"
export CBD_PATH_MAP="/storage/wxu/cbd1/s1/roots=${DRC:-/nonexistent};/storage/wxu/cbd1/starts=$D1/starts"

# ---- 2. Gates 1-3 (CPU)
if [ ! -e $D4/GATES_DONE ]; then
  log "gates: Stream 1 ($D1/s1/roots${DRC:+ + $DRC}), Stream 2 ($D2/s2/roots)"
  bg $D4/logs/gates_s1.log bash -c "$(declare -f HENV); HENV; cd $D4 && exec \$DOPT_PY $CB/cbd_gates.py --stream s1 --roots-dir $D1/s1/roots ${DRC} --out $D4/g_s1" \
    || abort "Stream 1 gates failed ($(tail -2 $D4/logs/gates_s1.log | tr '\n' ' ' | cut -c1-300))"
  if [ -d $D2/s2/roots ]; then
    bg $D4/logs/gates_s2.log bash -c "$(declare -f HENV); HENV; cd $D4 && exec \$DOPT_PY $CB/cbd_gates.py --stream s2 --roots-dir $D2/s2/roots --out $D4/g_s2" \
      || abort "Stream 2 gates failed ($(tail -2 $D4/logs/gates_s2.log | tr '\n' ' ' | cut -c1-300))"
  else log "Stream 2: no roots dir ($D2/s2/roots)"; fi
  cat $D4/g_s1/turns.jsonl $D4/g_s2/turns.jsonl 2>/dev/null > $D4/turns.jsonl.tmp && mv $D4/turns.jsonl.tmp $D4/turns.jsonl
  cat $D4/g_s1/roots.jsonl $D4/g_s2/roots.jsonl 2>/dev/null > $D4/roots.jsonl.tmp && mv $D4/roots.jsonl.tmp $D4/roots.jsonl
  date > $D4/GATES_DONE
  log "gates: $(wc -l < $D4/turns.jsonl) turns, $(wc -l < $D4/roots.jsonl) roots"
fi
[ -s $D4/turns.jsonl ] || abort "no gated turn"
gpus_free || abort "GPUs hold >= 5 GB after 10 min"

# ---- 3. digests: base 27B, two TP2 servers
if [ ! -e $D4/DIGEST_DONE ]; then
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
        --limit-mm-per-prompt '{"image":0,"video":0}' ) > $D4/logs/vllm_27b_$s.${SLURM_JOB_ID:-x}.log 2>&1 &
    SP+=($!); URLS="${URLS:+$URLS,}http://127.0.0.1:$PORT/v1"
  done
  wait_ready 27b
  bg $D4/logs/digest.log bash -c "$(declare -f HENV); HENV; cd $D4 && exec \$DOPT_PY $CB/cbd_gen.py digest --turns $D4/turns.jsonl --out $G --base-url $URLS --tokenizer $SNAP --conc 96" \
    || { stop_all; abort "digest failed ($(tail -2 $D4/logs/digest.log | tr '\n' ' ' | cut -c1-300))"; }
  stop_all
  date > $D4/DIGEST_DONE
  log "digests: $(ls $G/digest | wc -l) files; $(tail -1 $D4/logs/digest.log | cut -c1-200)"
  gpus_free || abort "GPUs hold >= 5 GB after the 27B servers stopped"
fi

# ---- 4. M_RL units: merged_fcr1g17, four TP1 servers
CHE=$W/cache/home_r3b
PYHOME="HOME=$CHE TRITON_HOME=$CHE TRITON_CACHE_DIR=$CHE/.triton/cache CUDA_CACHE_PATH=$CHE/.nv/ComputeCache \
FLASHINFER_WORKSPACE_BASE=$CHE TORCH_HOME=$CHE/.cache/torch MPLCONFIGDIR=$CHE/.config/matplotlib \
NUMBA_CACHE_DIR=$CHE/.cache/numba VLLM_CONFIG_ROOT=$CHE/.config/vllm"
if [ ! -e $D4/MRL_DONE ]; then
  [ -e $CHE/.seeded ] || abort "$CHE not seeded"
  SP=(); URLS=""
  for g in 0 1 2 3; do
    PORT=$(port)
    ( unset PYTHONPATH LD_LIBRARY_PATH ROCR_VISIBLE_DEVICES GPU_DEVICE_ORDINAL HIP_VISIBLE_DEVICES
      export CUDA_VISIBLE_DEVICES=${GP[$g]}
      exec setsid env $PYHOME $KPY -m vllm.entrypoints.openai.api_server --model $MRL \
        --served-model-name rl9b --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 131072 \
        --gpu-memory-utilization 0.90 --max-num-seqs 64 --enable-prefix-caching \
        --limit-mm-per-prompt '{"image":0,"video":0}' ) > $D4/logs/vllm_mrl_g$g.${SLURM_JOB_ID:-x}.log 2>&1 &
    SP+=($!); URLS="${URLS:+$URLS,}http://127.0.0.1:$PORT/v1"
  done
  wait_ready mrl
  bg $D4/logs/mrl.log bash -c "$(declare -f HENV); HENV; cd $D4 && exec \$DOPT_PY $CB/cbd_gen.py mrl --turns $D4/turns.jsonl --roots $D4/roots.jsonl --out $G --base-url $URLS --tokenizer $MRL --lcap $D4/lcap.json --conc 48" \
    || { stop_all; abort "M_RL units failed ($(tail -2 $D4/logs/mrl.log | tr '\n' ' ' | cut -c1-300))"; }
  stop_all
  date > $D4/MRL_DONE
  log "M_RL units: paired $(ls $G/paired | wc -l), turns $(ls $G/turns | wc -l); $(tail -1 $D4/logs/mrl.log | cut -c1-200)"
fi

# ---- 5. assemble, 6. plan + anchors
bg $D4/logs/assemble.log bash -c "$(declare -f HENV); HENV; cd $D4 && exec \$DOPT_PY $CB/cbd_gen.py assemble --turns $D4/turns.jsonl --roots $D4/roots.jsonl --out $G --tokenizer $MRL --lcap $D4/lcap.json --s3 $D4/s3/pairs_s3.jsonl" \
  || abort "assemble failed ($(tail -2 $D4/logs/assemble.log | tr '\n' ' ' | cut -c1-300))"
[ -s $G/pairs.jsonl ] || abort "assemble wrote no pair"
cp $G/pairs.jsonl $D5/data/pairs.jsonl.tmp && mv $D5/data/pairs.jsonl.tmp $D5/data/pairs.jsonl && cp $G/counts.json $D5/data/counts.json
python3 $CB/cbd_plan.py plan $D5/data/pairs.jsonl $D5/data --per-batch 64 > $D4/logs/plan.log 2>&1 || abort "plan failed ($(tail -2 $D4/logs/plan.log))"
python3 $CB/cbd_plan.py anchors $R9/mfr1_prep/anchor_t2pub/pool.jsonl $R9/pool_pkb1/pool.jsonl $D5/data --per-family 16 \
  > $D4/logs/anchors.log 2>&1 || abort "anchor pool failed ($(tail -2 $D4/logs/anchors.log))"
( cd $D5/data && md5sum pairs.jsonl plan.json anchor_pool.jsonl QUOTAS.json > DATA.md5 )
log "data: $(cat $D4/logs/plan.log | tr '\n' ' ' | cut -c1-600); $(cat $D4/logs/anchors.log | cut -c1-300)"
log "counts per family and gate: $(python3 -c "import json; print(json.dumps(json.load(open('$D5/data/counts.json'))))" | cut -c1-3000)"
~/bin/gbk.sh $D5/data orchard/project/dopt_b1_9b/cbd1_s5_data keep >> $D4/logs/backup.log 2>&1 && log "data backed up (orchard/project/dopt_b1_9b/cbd1_s5_data)"
date > $D4/DATA_DONE; cp $D4/DATA_DONE $D5/data/DATA_DONE
trap - EXIT; rm -f $START
exit 0
