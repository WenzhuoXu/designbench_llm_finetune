#!/bin/bash
# Login node: Qwen/Qwen3.5-9B (Qwen3_5ForConditionalGeneration, the class of Qwen3.8-27B) into the shared HF cache.
set -euo pipefail
W=/project/community/wxu2
CH=$W/envkit_chain
REV=${REV:-c202236235762e1c871ad0ccb60c8ee5ba337b9a}
export HF_HUB_CACHE=$W/hf HF_XET_HIGH_PERFORMANCE=1
t0=$(date +%s)
$CH/dlvenv/bin/hf download Qwen/Qwen3.5-9B --revision $REV --cache-dir $W/hf > $CH/logs/download_9b.out 2>&1
SNAP=$W/hf/models--Qwen--Qwen3.5-9B/snapshots/$REV
echo "$SNAP" > $CH/MODEL_PATH
$CH/dlvenv/bin/python -c "import json;c=json.load(open('$SNAP/config.json'));print(c['architectures'],c.get('model_type'))" >> $CH/logs/download_9b.out
echo "download done in $(( $(date +%s) - t0 )) s: $SNAP ($(du -sh -L $SNAP | cut -f1))" >> $CH/logs/download_9b.out
