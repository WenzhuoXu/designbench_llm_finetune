#!/bin/bash
# gpk1 bridge build, final form, on Orchard (STAGE14_GEMINI.md "Final form of the guided replies", 12-23), body of chain stage
# 98zb_gpk1b4_9b. Frozen merged_fcr1g17 (the run's start) on the four H100s, one vLLM engine per GPU (envs/kshot):
#   A   render_gpk1f.py         (bundle python, CPU)  P and the hinted P_g (direction, factor range, material, cell) per admitted turn
#   B1  bridge_gen4.py u        (4 GPUs)              one unguided reply per state: the cells' median think length, moves / native q25
#   B2  bridge_gen4.py g        (4 GPUs)              8 guided replies per state capped at the cell median; ref log-probs on P_g;
#                                                     greedy answer and native likelihood on P
#   C   bridge_select4.py       (bundle python, CPU)  closed / parse / leak / moves / native / greedy / env / gate; bridges.jsonl,
#                                                     ref_lp.npy + ref_lp_index.json, fixed_27b.jsonl, bridge_report.json (release)
# Inputs: gpk1_build/x1/turns.jsonl. Output: gpk1_build/bridge4/. Every phase resumes (A skipped when render.jsonl exists, B1 / B2
# append per chunk of 96 states and skip states already written, C reruns from the files). Drive: orchard/project/dopt_b1_9b/gpk1_build/bridge4.
# Stops: gpk1_build/STOP_BRIDGE4 -> exit 0 (partial files kept); chain USR1 -> exit 75 (resumable).
# An abort writes gpk1_build/bridge4/ABORTED, appends the reason to the chain LOG and exits 0.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; B=$R9/gpk1_build; C=$R9/gpk1_bcode4; O=$B/bridge4; H=$R9/harness_rs1
I=$R9/impl_sgo1b; MODEL=$R9/merged_fcr1g17
BASE=$W/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}; ME=98zb_gpk1b4_9b
PY=$W/envs/kshot/bin/python
SOLV=$W/dopt/solvers; DPY=$SOLV/bin/python_pinned
mkdir -p $O/logs
LOG=$O/LOG.txt
log() { echo "$(date '+%F %T') [gpk1 bridge] $*" | tee -a $LOG; }
abort() { log "ABORT: $*"; echo "$(date '+%F %T') $*" > $O/ABORTED
          echo "$(date '+%F %T') stage $ME ABORT: $* (exit 0; gpk1_build/bridge4/ABORTED)" >> $CHAIN_DIR/LOG.txt; exit 0; }
. $CHAIN_DIR/code/usr1_boundary.sh
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START
(cd $C && md5sum -c --quiet MD5SUMS) || abort "gpk1_bcode4 fails MD5SUMS"
[ -s $B/x1/turns.jsonl ] || abort "gpk1_build/x1/turns.jsonl missing"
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
    if [ -e $B/STOP_BRIDGE4 ]; then log "STOP_BRIDGE: stopping (partial files kept)"; stop_kids; rm -f $START; exit 0; fi
    sleep 20
  done
}
# A: render (CPU)
if [ ! -s $O/render.jsonl ]; then
  log "A: rendering prompts ($(wc -l < $B/x1/turns.jsonl) turns)"
  ( export DOPT_CODE=$H; source $SOLV/env.sh; [ -f $SOLV/env_pinned.sh ] && source $SOLV/env_pinned.sh; B=$R9/gpk1_build   # env.sh sets B to its own dir
    export PYTHONPATH=$H:$I PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
    export DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas AGF_TMP=/tmp/gpk1b4_agf_$$; mkdir -p $AGF_TMP
    exec setsid $DPY $C/render_gpk1f.py $MODEL $B/x1/turns.jsonl $O/render.jsonl 24 ) > $O/logs/render.log 2>&1 &
  KIDS=($!); watch
  [ -s $O/render.jsonl ] || abort "render failed ($(tail -2 $O/logs/render.log | cut -c1-300))"
  log "A: $(tail -1 $O/logs/render.log)"
fi
# B1 / B2: one engine per GPU; B2 reads every shard's B1 output (the cells' median think length)
gpu_phase() {   # $1 = u | g
  local mode=$1 NG=4 g; KIDS=()
  for g in $(seq 0 $((NG - 1))); do
    if [ "$mode" = u ]; then args="u $MODEL $O/render.jsonl $O/u $g $NG"; else args="g $MODEL $O/render.jsonl $O/u $O/gen $g $NG"; fi
    ( unset PYTHONPATH LD_LIBRARY_PATH; export CUDA_VISIBLE_DEVICES=$(echo ${CUDA_VISIBLE_DEVICES:-0,1,2,3} | cut -d, -f$((g + 1)))
      exec setsid env $PYHOME $PY $C/bridge_gen4.py $args ) >> $O/logs/gen4${mode}_$g.log 2>&1 &
    KIDS+=($!)
  done
  log "B ($mode): generation on $NG GPUs (pids ${KIDS[*]})"
  watch
  log "B ($mode): $(cat $O/$([ $mode = u ] && echo u/u_ || echo gen/gen_)*.jsonl 2>/dev/null | wc -l) states written ($(grep -h 'all done' $O/logs/gen4${mode}_*.log | tail -4 | tr '\n' ' '))"
  [ "$(grep -l 'all done' $O/logs/gen4${mode}_*.log 2>/dev/null | wc -l)" -eq $NG ] \
    || abort "a $mode shard ended without 'all done' ($(grep -ihE 'error|Traceback' $O/logs/gen4${mode}_*.log | tail -2 | cut -c1-300))"
  return 0
}
mkdir -p $O/u $O/gen
gpu_phase u
gpu_phase g
# C: filters, environment check and pools (CPU)
( export DOPT_CODE=$H; source $SOLV/env.sh; [ -f $SOLV/env_pinned.sh ] && source $SOLV/env_pinned.sh; B=$R9/gpk1_build   # env.sh sets B to its own dir
  export PYTHONPATH=$H:$I PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
  export DOPT_AGFEAS=$R9/lab27/t1c/stack/agfeas AGF_TMP=/tmp/gpk1b4_agf_$$; mkdir -p $AGF_TMP
  exec $DPY $C/bridge_select4.py $B/x1/turns.jsonl $O/render.jsonl $O/u $O/gen $O 24 ) > $O/logs/select.log 2>&1 \
  || abort "select failed ($(tail -2 $O/logs/select.log | cut -c1-300))"
log "C: $(tail -1 $O/logs/select.log | cut -c1-600)"
~/bin/gbk.sh $O orchard/project/dopt_b1_9b/gpk1_build/bridge4 keep >> $O/logs/backup.log 2>&1 && log "backed up (orchard/project/dopt_b1_9b/gpk1_build/bridge4)" \
  || log "Drive backup failed (files kept on disk; logs/backup.log)"
echo "MODEL=$MODEL" > $O/MODEL_USED.txt
date > $O/DONE
rm -f $START
exit 0
