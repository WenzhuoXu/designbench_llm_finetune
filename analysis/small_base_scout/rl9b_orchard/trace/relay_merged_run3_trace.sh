#!/bin/bash
# After the trace merge (merge_run3_trace.sh): copy $S/b1/merged_run3 + merged_run3.SHA1SUMS to
# gdrive:dopt_backup/trace/scratch/dopt/b1/, so Orchard can take the very weights that generate the train pool as the
# 9B RL start (Orchard's own merge 182240 is queued in preempt with an estimated start of 12-07 22:01).
# rclone checks the md5 of every uploaded file against Drive; Orchard checks the sha1s against SHA1SUMS after the fetch.
set -uo pipefail
S=/trace/scratch/biosimmlab/wxu2/dopt
RC=${RCLONE:-$HOME/bin/rclone}
D=gdrive:dopt_backup/trace/scratch/dopt/b1
log() { echo "=== $(date '+%F %T') $*"; }
[ -s $S/b1/merged_run3/MERGE.json ] && [ -s $S/b1/merged_run3.SHA1SUMS ] || { log "ABORT: trace merge missing"; exit 2; }
$RC copy $S/b1/merged_run3 $D/merged_run3 --transfers 8 --contimeout 30s --timeout 600s --retries 5 --stats 60s --stats-one-line \
  || { log "ABORT: upload of merged_run3 failed"; exit 3; }
$RC copyto $S/b1/merged_run3.SHA1SUMS $D/merged_run3.SHA1SUMS --contimeout 30s --timeout 120s --retries 5 || exit 3
log "relayed: $D/merged_run3 ($($RC size $D/merged_run3 --json 2>/dev/null)) + merged_run3.SHA1SUMS (sha1 $(sha1sum < $S/b1/merged_run3.SHA1SUMS | cut -c1-12))"
