#!/bin/bash
# gpk1 bridge build on Orchard (coordinator 12-23, stage 14 build order item 2; STAGE14_GEMINI.md 3.2 B with gate
# amendments 4, 5, 9), body of chain stage 98z3_gpk1b_9b (rerun of 98y4b, whose phase A lost B to env.sh). Frozen merged_fcr1g17 (the run's start, amendment 9) on the
# four H100s, one vLLM engine per GPU (vLLM 0.29.0, envs/kshot, offline LLM):
#   A  render_gpk1.py   (bundle python, CPU)  harness_rs1 prompt P and guided prompt P_g of every admitted 27B turn
#   B  bridge_gen.py    (4 GPUs, shard g)     z_u (RL sampler), 4 guided z_g, measures, greedy answers, prompt log-probs
#   C  bridge_select.py (bundle python, CPU)  native / lift / greedy filters, top 2 by J, bridges.jsonl, fixed_27b.jsonl
# Inputs: gpk1_build/x1/turns.jsonl (extract_gpk1.py), gpk1_build/quartiles_fcr1g17.json (quartiles_gpk1.py). Output:
# gpk1_build/bridge/. Every phase is resumable: A is skipped when render.jsonl exists, B appends per chunk of 96 states and
# skips states already written, C reruns from the files. Drive: orchard/project/dopt_b1_9b/gpk1_build/bridge.
# Stops: gpk1_build/STOP_BRIDGE -> exit 0 (partial files kept); chain USR1 -> exit 75 (resumable).
# An abort writes gpk1_build/bridge/ABORTED, appends the reason to the chain LOG and exits 0.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; B=$R9/gpk1_build; C=$R9/gpk1_bcode2; O=$B/bridge; H=$R9/harness_rs1
I=$R9/impl_sgo1b; MODEL=$R9/merged_fcr1g17
BASE=$W/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}; ME=98z3_gpk1b_9b
PY=$W/envs/kshot/bin/python
SOLV=$W/dopt/solvers; DPY=$SOLV/bin/python_pinned
mkdir -p $O/logs
[ -e $O/ABORTED ] && mv $O/ABORTED $O/ABORTED.98y4b   # the first attempt's marker, kept under its stage name
LOG=$O/LOG.txt
log() { echo "$(date '+%F %T') [gpk1 bridge] $*" | tee -a $LOG; }
abort() { log "ABORT: $*"; echo "$(date '+%F %T') $*" > $O/ABORTED
          echo "$(date '+%F %T') stage $ME ABORT: $* (exit 0; gpk1_build/bridge/ABORTED)" >> $CHAIN_DIR/LOG.txt; exit 0; }
. $CHAIN_DIR/code/usr1_boundary.sh
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START
(cd $C && md5sum -c --quiet MD5SUMS) || abort "gpk1_bcode fails MD5SUMS"
[ -s $B/x1/turns.jsonl ] || abort "gpk1_build/x1/turns.jsonl missing"
[ -s $B/quartiles_fcr1g17.json ] || abort "gpk1_build/quartiles_fcr1g17.json missing"
[ -s $MODEL/config.json ] || abort "merged_fcr1g17 missing"
export HF_HOME=$W/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export VLLM_CACHE_ROOT=$W/cache/vllm VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0 XDG_CACHE_HOME=$W/cache/xdg
CHE=$W/cache/home_r3b
[ -e $CHE/.seeded ] || abort "$CHE not seeded"
PYHOME="HOME=$CHE TRITON_HOME=$CHE TRITON_CACHE_DIR=$CHE/.triton/cache CUDA_CACHE_PATH=$CHE/.nv/ComputeCache \
FLASHINFER_WORKSPACE_BASE=$CHE TORCH_HOME=$CHE/.cache/torch MPLCONFIGDIR=$CHE/.config/matplotlib \
NUMBA_CACHE_DIR=$CHE/.cache/numba VLLM_CONFIG_ROOT=$CHE/.config/vllm"
for i in $(seq 1 20); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 5000' | wc -l)
  [ "$busy" -eq 0 ] && break; sleep 30
done
[ "$busy" -eq 0 ] || abort "$busy GPU(s) still hold >= 5 GB after 10 min"
KIDS=()
stop_kids() { for p in "${KIDS[@]}"; do ub_stop_tree $ME $p; done; KIDS=(); }
watch() {   # wait for KIDS; USR1 -> 75, STOP_BRIDGE -> 0
  while :; do
    local alive=0; for p in "${KIDS[@]}"; do kill -0 $p 2>/dev/null && alive=1; done
    [ $alive -eq 0 ] && return 0
    if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
      log "chain USR1: stopping (resumable)"; ub_fix_marker $ME; stop_kids; ub_fix_marker $ME; rm -f $START; exit 75
    fi
    if [ -e $B/STOP_BRIDGE ]; then log "STOP_BRIDGE: stopping (partial files kept)"; stop_kids; rm -f $START; exit 0; fi
    sleep 20
  done
}
# A: render (CPU)
if [ ! -s $O/render.jsonl ]; then
  log "A: rendering prompts ($(wc -l < $B/x1/turns.jsonl) turns)"
  ( export DOPT_CODE=$H; source $SOLV/env.sh; [ -f $SOLV/env_pinned.sh ] && source $SOLV/env_pinned.sh; B=$R9/gpk1_build   # env.sh sets B to its own dir
    export PYTHONPATH=$H:$I PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
    export DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas AGF_TMP=/tmp/gpk1b_agf_$$; mkdir -p $AGF_TMP
    exec setsid $DPY $C/render_gpk1.py $MODEL $B/x1/turns.jsonl $O/render.jsonl 24 ) > $O/logs/render.log 2>&1 &
  KIDS=($!); watch
  [ -s $O/render.jsonl ] || abort "render failed ($(tail -2 $O/logs/render.log | cut -c1-300))"
  log "A: $(tail -1 $O/logs/render.log)"
fi
# B: generation and scoring, one engine per GPU
NG=4; KIDS=()
for g in $(seq 0 $((NG - 1))); do
  ( unset PYTHONPATH LD_LIBRARY_PATH; export CUDA_VISIBLE_DEVICES=$(echo ${CUDA_VISIBLE_DEVICES:-0,1,2,3} | cut -d, -f$((g + 1)))
    exec setsid env $PYHOME $PY $C/bridge_gen.py $MODEL $O/render.jsonl $B/quartiles_fcr1g17.json $O/gen $g $NG ) \
    >> $O/logs/gen_$g.log 2>&1 &
  KIDS+=($!)
done
log "B: generation on $NG GPUs (pids ${KIDS[*]})"
watch
n=$(cat $O/gen/gen_*.jsonl 2>/dev/null | wc -l)
log "B: $n states written ($(grep -h 'all done' $O/logs/gen_*.log | tail -4 | tr '\n' ' '))"
[ "$(grep -l 'all done' $O/logs/gen_*.log 2>/dev/null | wc -l)" -eq $NG ] || abort "a generation shard ended without 'all done' ($(grep -ihE 'error|Traceback' $O/logs/gen_*.log | tail -2 | cut -c1-300))"
# C: filters and pools (CPU)
( export DOPT_CODE=$H; source $SOLV/env.sh; [ -f $SOLV/env_pinned.sh ] && source $SOLV/env_pinned.sh; B=$R9/gpk1_build   # env.sh sets B to its own dir
  export PYTHONPATH=$H:$I PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
  export DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas AGF_TMP=/tmp/gpk1b_agf_$$; mkdir -p $AGF_TMP
  exec $DPY $C/bridge_select.py $B/x1/turns.jsonl $O/render.jsonl $O/gen $O ) > $O/logs/select.log 2>&1 \
  || abort "select failed ($(tail -2 $O/logs/select.log | cut -c1-300))"
log "C: $(tail -1 $O/logs/select.log | cut -c1-600)"
~/bin/gbk.sh $O orchard/project/dopt_b1_9b/gpk1_build/bridge keep >> $O/logs/backup.log 2>&1 && log "backed up (orchard/project/dopt_b1_9b/gpk1_build/bridge)" \
  || log "Drive backup failed (files kept on disk; logs/backup.log)"
echo "MODEL=$MODEL" > $O/MODEL_USED.txt
date > $O/DONE
rm -f $START
exit 0
