#!/bin/bash
# T4|improve chain build (coordinator 12-23, STAGE14_T4I_GEMINI.md with its gate), body of chain stage 98zg2_t4ichain_9b. Frozen
# merged_fcr1g17 on the four H100s, one vLLM engine per GPU (envs/kshot), each with its own chain_env.py pool (bundle python):
#   A   chain_gen.py   (4 GPUs)   9B-written chains along the 27B's winning paths, step by step; states/ and chain_<g>.json
#   B   chain_pool.py  (CPU)      trajectories, later starts, the new pool $R9/pool_gpk1i and its report
# Inputs: gpk1_build/chain1/x/chains.jsonl (extract_chains.py), gpk1_build/bridge4/bridge_report.json (cap and q25 values),
# pool_gpk1c. Output gpk1_build/chain1/gen, pool_gpk1i. A restart continues after the last finished round of each shard.
# Before the build the run's stop files of the stop at the update boundary are moved aside, so that the training entry behind
# this one resumes gpk1g. Stops: gpk1_build/STOP_T4ICHAIN -> exit 0; chain USR1 -> exit 75 (resumable).
# An abort writes gpk1_build/chain1/ABORTED, appends the reason to the chain LOG and exits 0.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; B=$R9/gpk1_build; C=$R9/gpk1_bcode5; O=$B/chain1; RUN=$R9/gpk1g
MODEL=$R9/merged_fcr1g17
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}; ME=98zg2_t4ichain_9b
PY=$W/envs/kshot/bin/python
mkdir -p $O/logs $O/gen $O/cache/fin_t4
LOG=$O/LOG.txt
log() { echo "$(date '+%F %T') [t4i chain] $*" | tee -a $LOG; }
free_run() {   # the stop at the update boundary belongs to this build: the next training entry resumes gpk1g
  if [ -f $RUN/STOP_REQUEST ] && grep -q "^t4i build" $RUN/STOP_REQUEST; then
    [ -f $RUN/DONE ] && mv $RUN/DONE $RUN/DONE_t4i_build
    mv $RUN/STOP_REQUEST $RUN/STOP_REQUEST_t4i_build; log "gpk1g stop files moved aside (*_t4i_build)"
  fi
}
abort() { log "ABORT: $*"; echo "$(date '+%F %T') $*" > $O/ABORTED
          echo "$(date '+%F %T') stage $ME ABORT: $* (exit 0; gpk1_build/chain1/ABORTED)" >> $CHAIN_DIR/LOG.txt; exit 0; }
. $CHAIN_DIR/code/usr1_boundary.sh
START=/tmp/${ME}_start_${SLURM_JOB_ID:-$$}; touch $START
free_run
(cd $C && md5sum -c --quiet MD5SUMS) || abort "gpk1_bcode5 fails MD5SUMS"
[ -s $O/x/chains.jsonl ] || abort "gpk1_build/chain1/x/chains.jsonl missing"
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
watch() {
  while :; do
    local alive=0; for p in "${KIDS[@]}"; do kill -0 $p 2>/dev/null && alive=1; done
    [ $alive -eq 0 ] && return 0
    if [ -e $CHAIN_DIR/USR1 ] && [ $CHAIN_DIR/USR1 -nt $START ]; then
      log "chain USR1: stopping (resumable)"; ub_fix_marker $ME; stop_kids; ub_fix_marker $ME; rm -f $START; exit 75
    fi
    if [ -e $B/STOP_T4ICHAIN ]; then log "STOP_T4ICHAIN: stopping (partial files kept)"; stop_kids; rm -f $START; exit 0; fi
    sleep 10
  done
}
export CHAIN_HELPER=$C/chain_helper.sh CHAIN_WORKERS=13
NG=4
for g in $(seq 0 $((NG - 1))); do
  ( unset PYTHONPATH LD_LIBRARY_PATH; export CUDA_VISIBLE_DEVICES=$(echo ${CUDA_VISIBLE_DEVICES:-0,1,2,3} | cut -d, -f$((g + 1)))
    exec setsid env $PYHOME $PY $C/chain_gen.py $MODEL $O/x/chains.jsonl $B/bridge4/bridge_report.json $O/gen $g $NG ) >> $O/logs/gen_$g.log 2>&1 &
  KIDS+=($!)
done
log "A: $(wc -l < $O/x/chains.jsonl) chains on $NG GPUs (pids ${KIDS[*]})"
watch
[ "$(ls $O/gen/chain_[0-3].json 2>/dev/null | wc -l)" -eq $NG ] \
  || abort "a shard ended without its chain file ($(grep -ihE 'error|Traceback' $O/logs/gen_*.log | tail -2 | cut -c1-300))"
log "A: done ($(grep -h 'all done' $O/logs/gen_*.log | tail -4 | tr '\n' ' '))"
if [ ! -d $R9/pool_gpk1i ]; then
  CHAIN_PROG=chain_pool.py CHAIN_ARGS="" bash $C/chain_helper.sh $MODEL $O/x/chains.jsonl $B/x1/turns.jsonl $O/gen $R9/pool_gpk1c $R9/pool_gpk1i 48 \
    > $O/logs/pool.log 2>&1 || abort "chain_pool failed ($(tail -2 $O/logs/pool.log | cut -c1-300))"
fi
log "B: $(tail -1 $O/logs/pool.log | cut -c1-3000)"
echo "MODEL=$MODEL" > $O/MODEL_USED.txt
date > $O/DONE
rm -f $START
( for d in $O/x $O/gen; do ~/bin/gbk.sh $d orchard/project/dopt_b1_9b/gpk1_build/chain1/$(basename $d) keep; done
  ~/bin/gbk.sh $R9/pool_gpk1i orchard/project/dopt_b1_9b/pool_gpk1i keep ) >> $O/logs/backup.log 2>&1 \
  && log "backed up (orchard/project/dopt_b1_9b/gpk1_build/chain1, pool_gpk1i)" || log "Drive backup failed (files kept on disk; logs/backup.log)"
exit 0
