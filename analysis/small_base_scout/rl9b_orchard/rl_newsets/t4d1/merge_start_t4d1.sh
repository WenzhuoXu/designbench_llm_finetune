#!/bin/bash
# t4d1: the start weights on this node. Sourced-variable contract: START_MODEL, and for a start that is an adapter on a
# stored merged model START_ADAPTER, START_ADAPTER_SHA1, START_PARENT (t4d1_prep/START.env). A stored start (cs3) needs
# nothing; an adapter start is merged into the node-local START_MODEL when no merge of that adapter is there (about 5 min
# per new node; merge_sft_adapter.py, 248 modules, as stage 87 / eval_rs1.sh do; the bf16 merge is deterministic).
#   merge_start_t4d1.sh START_ENV LOG_FILE      exit 0 = START_MODEL/MERGE.json is there
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b
unset START_MODEL START_ADAPTER START_ADAPTER_SHA1 START_PARENT
source $1; LOGF=$2
: "${START_MODEL:?START.env: START_MODEL unset}"
if [ -n "${START_ADAPTER:-}" ]; then
  ASHA=$(sha1sum < $START_ADAPTER/adapter_model.safetensors 2>/dev/null | cut -d' ' -f1)
  [ -n "$ASHA" ] && [ "$ASHA" = "${START_ADAPTER_SHA1:-}" ] || { echo "ABORT: $START_ADAPTER sha1 '$ASHA' is not START_ADAPTER_SHA1"; exit 4; }
  [ -s "${START_PARENT:-}/MERGE.json" ] || { echo "ABORT: START_PARENT '${START_PARENT:-}' has no MERGE.json"; exit 4; }
  if ! { [ -s $START_MODEL/MERGE.json ] && grep -q "${ASHA:0:12}" $START_MODEL/MERGE.json; }; then
    MS=$R9/rl9beval_orch/drc/rl9beval/src/merge_sft_adapter.py; CHE=$W/cache/home_r3b
    PYHOME="HOME=$CHE TRITON_HOME=$CHE TRITON_CACHE_DIR=$CHE/.triton/cache CUDA_CACHE_PATH=$CHE/.nv/ComputeCache FLASHINFER_WORKSPACE_BASE=$CHE TORCH_HOME=$CHE/.cache/torch MPLCONFIGDIR=$CHE/.config/matplotlib NUMBA_CACHE_DIR=$CHE/.cache/numba VLLM_CONFIG_ROOT=$CHE/.config/vllm"
    MC="env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $PYHOME $W/envs/kshot/bin/python -I $MS --base $START_PARENT --adapter $START_ADAPTER --out $START_MODEL.tmp --expect-modules 248"
    rm -rf $START_MODEL.tmp
    bash -c "$MC --dry-run && exec $MC" > $LOGF 2>&1 \
      && [ -s $START_MODEL.tmp/MERGE.json ] && grep -q "${ASHA:0:12}" $START_MODEL.tmp/MERGE.json \
      && rm -rf $START_MODEL && mv $START_MODEL.tmp $START_MODEL \
      || { echo "ABORT: merge failed ($(tail -2 $LOGF | tr '\n' ' ' | cut -c1-300))"; exit 5; }
  fi
fi
[ -s $START_MODEL/MERGE.json ] || { echo "ABORT: start weights $START_MODEL/MERGE.json missing"; exit 5; }
echo "start weights $START_MODEL"
