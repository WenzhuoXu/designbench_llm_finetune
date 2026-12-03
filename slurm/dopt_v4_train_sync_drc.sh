#!/bin/bash
# drc side of the base-on-train relay to trace (coordinator 12-03 10:10): every SYNC_MIN minutes (default 15),
# finished episodes (*.jsonl, never .partial) to gdrive:dopt_backup/drc/storage/dopt/runs/v4_train_base/
# episodes/base_qwen38; trace pulls them every 30 min (dopt_v4_train_sync_trace.sh) for the B1 pool build.
# Ends after HOURS (default 24).
set -uo pipefail
SRC=/storage/wxu/dopt/runs/v4_train_base/episodes/base_qwen38
REL=drc/storage/dopt/runs/v4_train_base/episodes/base_qwen38
RC=${RCLONE:-rclone}
log() { echo "$(date '+%F %T') $*"; }
END=$(( $(date +%s) + ${HOURS:-24} * 3600 ))
while [ $(date +%s) -lt $END ]; do
  if $RC copy $SRC gdrive:dopt_backup/$REL --include '*.jsonl' -l --contimeout 20s --timeout 300s > /dev/null 2>&1; then
    log "pushed: $(ls $SRC/*.jsonl 2>/dev/null | wc -l) finished episodes"
  else
    log "push failed (retry next cycle)"
  fi
  sleep $(( ${SYNC_MIN:-15} * 60 ))
done
