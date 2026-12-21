#!/bin/bash
# cbr1 (path stage 10, coordinator 12-21): the start weights merged_fcr1g17 = fcr1 step 17's converted adapter
# (fcr1_eval/adapter_step17, sha1 67fe0ef47b02...) merged on merged_pkb1g18, the same merge stage 98q ran into the node's
# /tmp, written persistently (temp name + mv), with MERGE.json, a NOTE and SHA1SUMS as merged_pkb1g18.
set -euo pipefail
WO=/project/community/wxu2; R9=$WO/dopt_b1_9b
EV=$R9/rl9beval_orch/drc/rl9beval; PY=$WO/envs/kshot/bin/python
BASE=$R9/merged_pkb1g18; AD=$R9/fcr1_eval/adapter_step17; OUT=$R9/merged_fcr1g17
ASHA_WANT=67fe0ef47b02c36917626324fe46b9b75331197a
CHE=$WO/cache/home_r3b
export HF_HOME=$WO/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16
export HOME=$CHE TRITON_HOME=$CHE TORCH_HOME=$CHE/.cache/torch XDG_CACHE_HOME=$WO/cache/xdg
[ ! -e $OUT ] || { echo "$OUT exists"; exit 2; }
ASHA=$(sha1sum < $AD/adapter_model.safetensors | cut -d' ' -f1)
[ "$ASHA" = "$ASHA_WANT" ] || { echo "adapter sha1 $ASHA is not $ASHA_WANT"; exit 3; }
(cd $BASE && sha1sum -c --quiet $BASE.SHA1SUMS) || { echo "$BASE fails its SHA1SUMS"; exit 3; }
rm -rf $OUT.tmp
MC="$PY -I $EV/src/merge_sft_adapter.py --base $BASE --adapter $AD --out $OUT.tmp --expect-modules 248"
$MC --dry-run && $MC
[ -s $OUT.tmp/MERGE.json ] || { echo "merge wrote no MERGE.json"; exit 4; }
grep -q "${ASHA:0:12}" $OUT.tmp/MERGE.json || { echo "MERGE.json does not name the adapter"; exit 4; }
(cd $OUT.tmp && find . -type f | sort | xargs sha1sum) > $OUT.SHA1SUMS.tmp
mv $OUT.tmp $OUT && mv $OUT.SHA1SUMS.tmp $OUT.SHA1SUMS
echo "fcr1 step 17 ($AD, sha1 $ASHA) merged on $BASE, 248 modules" > $OUT.NOTE
(cd $OUT && sha1sum -c --quiet $OUT.SHA1SUMS) && echo "MERGED_OK $OUT"
