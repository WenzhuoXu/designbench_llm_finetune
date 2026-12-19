#!/bin/bash
# exr1: stage 8's start candidate = txr1 step 19 (stage 98m's converted adapter) merged on txr1's start merged_pkb1g18, as
# txr1_prep/merge_pkb1g18.sh merged pkb1 step 18. Writes $R9/merged_txr1g19 (MERGE.json) and merged_txr1g19.SHA1SUMS.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; N=19
EV=$R9/rl9beval_orch/drc/rl9beval; PY=$W/envs/kshot/bin/python; CHE=$W/cache/home_r3b
PYHOME="HOME=$CHE TRITON_HOME=$CHE TRITON_CACHE_DIR=$CHE/.triton/cache CUDA_CACHE_PATH=$CHE/.nv/ComputeCache \
FLASHINFER_WORKSPACE_BASE=$CHE TORCH_HOME=$CHE/.cache/torch MPLCONFIGDIR=$CHE/.config/matplotlib \
NUMBA_CACHE_DIR=$CHE/.cache/numba VLLM_CONFIG_ROOT=$CHE/.config/vllm"
TST=$R9/merged_pkb1g18; AD=$R9/txr1_eval/adapter_step$N; MERGED=$R9/merged_txr1g$N; L=$R9/exr1_prep/logs; mkdir -p $L
log() { echo "$(date '+%F %T') [exr1 merge] $*"; }
. $R9/txr1/START_USED.env; [ "$START_NAME" = pkb1g18 ] && [ "$(readlink -f $START_MODEL)" = "$(readlink -f $TST)" ] \
  || { log "ABORT: txr1/START_USED.env names $START_NAME $START_MODEL, not pkb1g18 $TST"; exit 4; }
[ -s $TST/MERGE.json ] || { log "ABORT: $TST/MERGE.json missing"; exit 4; }
if [ ! -s $AD/adapter_model.safetensors ]; then
  AD=$R9/exr1_prep/start_adapter_txr1g$N; AC=$R9/txr1/ckpt_gpg/global_step_$N/actor
  [ -s $AD/adapter_model.safetensors ] || env $PYHOME $PY -I $EV/src/convert_verl_lora.py $AC $AD --base $TST > $L/convert.log 2>&1
  [ -s $AD/adapter_model.safetensors ] || { log "ABORT: conversion of $AC failed"; exit 5; }
fi
ASHA=$(sha1sum < $AD/adapter_model.safetensors | cut -d' ' -f1)
if ! { [ -s $MERGED/MERGE.json ] && grep -q "${ASHA:0:12}" $MERGED/MERGE.json; }; then
  [ ! -e $MERGED ] || { log "ABORT: $MERGED exists without a MERGE.json of adapter ${ASHA:0:12}"; exit 5; }
  rm -rf $MERGED.tmp
  MC="env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 $PYHOME $PY -I $EV/src/merge_sft_adapter.py --base $TST --adapter $AD --out $MERGED.tmp --expect-modules 248"
  log "merging txr1 step $N ($AD, sha1 ${ASHA:0:12}) on $TST into $MERGED"
  bash -c "$MC --dry-run && exec $MC" > $L/merge.log 2>&1 \
    && [ -s $MERGED.tmp/MERGE.json ] && grep -q "${ASHA:0:12}" $MERGED.tmp/MERGE.json && mv $MERGED.tmp $MERGED \
    || { log "ABORT: merge failed ($(tail -n 2 $L/merge.log | tr '\n' ' ' | cut -c1-300))"; exit 5; }
fi
if [ ! -s $MERGED.SHA1SUMS ]; then
  python3 -c '
import hashlib, json, os, sys
m, out = sys.argv[1], sys.argv[2]
sh = json.load(open(os.path.join(m, "MERGE.json")))["shards"]
def sha1(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()
names = sorted(os.listdir(m))
assert len(sh) == 4 and all(n in names for n in sh), sh
open(out, "w").write("".join("%s  ./%s\n" % (sh[n] if n in sh else sha1(os.path.join(m, n)), n) for n in names))' \
    $MERGED $MERGED.SHA1SUMS.tmp && [ "$(wc -l < $MERGED.SHA1SUMS.tmp)" -eq 17 ] && mv $MERGED.SHA1SUMS.tmp $MERGED.SHA1SUMS \
    || { log "ABORT: $MERGED.SHA1SUMS not written"; exit 5; }
fi
echo "txr1 step $N ($AD, sha1 $ASHA) merged on $TST, 248 modules" > $MERGED.NOTE
log "OK $MERGED"
touch $R9/exr1_prep/merge_txr1g19.ok
