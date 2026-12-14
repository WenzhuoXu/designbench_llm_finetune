#!/bin/bash
# wave 2 (12-14 15:35): Qwen3.5-9B base back into the hub cache layout the stages read
# (/project/community/wxu2/hf/models--Qwen--Qwen3.5-9B/snapshots/<rev>), from the HF hub.
# Runs on the compute node (srun --overlap); the client lives in a throwaway venv in node /tmp, no shared env is changed.
set -uo pipefail
W=/project/community/wxu2; REV=c202236235762e1c871ad0ccb60c8ee5ba337b9a
V=/tmp/wxu2_hfdl_venv; SNAP=$W/hf/models--Qwen--Qwen3.5-9B/snapshots/$REV
log(){ echo "$(date '+%F %T') $*"; }
PYB=${PYB:-python3}
if [ ! -x $V/bin/hf ]; then
  $PYB -m venv $V && $V/bin/pip -q install huggingface_hub || { log "ABORT: venv / pip failed"; exit 3; }
fi
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
export HF_HOME=/tmp/wxu2_hfdl_home
mkdir -p $W/hf $W/hf_home
log "start: $($V/bin/hf version 2>&1 | head -1)"
$V/bin/hf download Qwen/Qwen3.5-9B --revision $REV --cache-dir $W/hf > /tmp/wxu2_hfdl.log 2>&1; rc=$?
log "hf download rc=$rc: $(tail -1 /tmp/wxu2_hfdl.log | cut -c1-200)"
[ $rc -eq 0 ] || exit 4
ls -l $SNAP | awk '{print $5, $9, $10, $11}'
log "size $(du -shL $SNAP | cut -f1); files $(ls $SNAP | wc -l)"
# blobs of LFS files are named by their sha256: check every 64-hex blob
bad=0
for b in $W/hf/models--Qwen--Qwen3.5-9B/blobs/*; do
  n=$(basename $b); [ ${#n} -eq 64 ] || continue
  [ "$(sha256sum < $b | cut -d' ' -f1)" = "$n" ] || { log "sha256 MISMATCH $n"; bad=1; }
done
log "sha256 of LFS blobs: $([ $bad -eq 0 ] && echo ok || echo FAILED)"
[ $bad -eq 0 ] && touch $W/hf/.qwen35_9b_ok
log done
