#!/bin/bash
# lab27 round 4: base Qwen3.5-9B + the step-3 adapter (lab27/step3/work/run/final, sha1 3e5fd10398f7) merged into the
# node's local /tmp/lab27r4_merged_lab27s3 (/project/community has ~80 GB free for everyone), unless a merge of that
# adapter is already there. Called by r4_gen.sh and lab27_chain_r4.sh; a new node merges again (~5 min).
# merge_sft_adapter.py of rl9beval (the step-3 held-out stage's merge), key-map dry run first. TERM: rc 75.
set -uo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b; L=$R9/lab27
MERGED=${MERGED:-/tmp/lab27r4_merged_lab27s3}; ADP=$L/step3/work/run/final; ADP_SHA1=3e5fd10398f7f6fb17bc6a95fa3012c9ace8654d
BASE=$WO/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a; EV=$R9/rl9beval_orch/drc/rl9beval
PY=$WO/envs/kshot/bin/python; CHE=$WO/cache/home_r3b; LOGD=${MERGE_LOGD:-$L/r4work/logs}; mkdir -p $LOGD
PYHOME="HOME=$CHE TRITON_HOME=$CHE TRITON_CACHE_DIR=$CHE/.triton/cache CUDA_CACHE_PATH=$CHE/.nv/ComputeCache \
FLASHINFER_WORKSPACE_BASE=$CHE TORCH_HOME=$CHE/.cache/torch MPLCONFIGDIR=$CHE/.config/matplotlib \
NUMBA_CACHE_DIR=$CHE/.cache/numba VLLM_CONFIG_ROOT=$CHE/.config/vllm"
[ "$(sha1sum < $ADP/adapter_model.safetensors | cut -d' ' -f1)" = $ADP_SHA1 ] || { echo "ABORT: $ADP is not the step-3 adapter $ADP_SHA1"; exit 3; }
[ -s $MERGED/MERGE.json ] && grep -q "${ADP_SHA1:0:12}" $MERGED/MERGE.json && { echo "merged dir present: $MERGED"; exit 0; }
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
