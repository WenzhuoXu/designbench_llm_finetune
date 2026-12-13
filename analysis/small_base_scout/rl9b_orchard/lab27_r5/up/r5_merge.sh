#!/bin/bash
# lab27 round 5: r4_merge.sh with the step-4 adapter (lab27/step4/work/run/final, written by stage 79) merged on base
# Qwen3.5-9B into the node's local /tmp/lab27r5_merged_lab27s4, unless a merge of that adapter is already there. The
# adapter's sha1 is read here once step 4's run/DONE exists (it did not exist when this was written); it goes into
# MERGE.json, the log line, and the actor / checkpoint strings of every episode and unit. Called by r5_gen.sh and
# lab27_chain_r5.sh; a new node merges again (~5 min). merge_sft_adapter.py of rl9beval, key-map dry run first. TERM: rc 75.
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; L=$R9/lab27
MERGED=${MERGED:-/tmp/lab27r5_merged_lab27s4}; RUN=$L/step4/work/run; ADP=$RUN/final
BASE=$WO/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a; EV=$R9/rl9beval_orch/drc/rl9beval
PY=$WO/envs/kshot/bin/python; CHE=$WO/cache/home_r3b; LOGD=${MERGE_LOGD:-$L/r5work/logs}; mkdir -p $LOGD
PYHOME="HOME=$CHE TRITON_HOME=$CHE TRITON_CACHE_DIR=$CHE/.triton/cache CUDA_CACHE_PATH=$CHE/.nv/ComputeCache \
FLASHINFER_WORKSPACE_BASE=$CHE TORCH_HOME=$CHE/.cache/torch MPLCONFIGDIR=$CHE/.config/matplotlib \
NUMBA_CACHE_DIR=$CHE/.cache/numba VLLM_CONFIG_ROOT=$CHE/.config/vllm"
[ -e $RUN/DONE ] && [ -s $ADP/adapter_model.safetensors ] || { echo "ABORT: step-4 training not finished ($RUN/DONE or $ADP missing)"; exit 3; }
ADP_SHA1=$(sha1sum < $ADP/adapter_model.safetensors | cut -d' ' -f1)
[ -s $MERGED/MERGE.json ] && grep -q "${ADP_SHA1:0:12}" $MERGED/MERGE.json && { echo "merged dir present: $MERGED (adapter sha1 ${ADP_SHA1:0:12})"; exit 0; }
rm -rf $MERGED.tmp
TERMD=0; trap 'TERMD=1' TERM
MC="env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $PYHOME $PY -I $EV/src/merge_sft_adapter.py --base $BASE --adapter $ADP --out $MERGED.tmp --expect-modules 248"
setsid bash -c "$MC --dry-run && exec $MC" > $LOGD/merge_$(hostname -s)_${SLURM_JOB_ID:-$$}.log 2>&1 &
GP=$!
while kill -0 $GP 2>/dev/null; do
  [ $TERMD -eq 0 ] || { kill -TERM -- -$GP 2>/dev/null; sleep 3; rm -rf $MERGED.tmp; echo "TERM during the merge"; exit 75; }
  sleep 5
done
wait $GP || { echo "ABORT: merge failed ($(tail -2 $LOGD/merge_$(hostname -s)_${SLURM_JOB_ID:-$$}.log | tr '\n' ' ' | cut -c1-300))"; exit 4; }
[ -s $MERGED.tmp/MERGE.json ] && grep -q "${ADP_SHA1:0:12}" $MERGED.tmp/MERGE.json || { echo "ABORT: MERGE.json missing or not naming $ADP_SHA1"; exit 4; }
rm -rf $MERGED && mv $MERGED.tmp $MERGED
echo "merged into $MERGED (adapter sha1 ${ADP_SHA1:0:12})"
