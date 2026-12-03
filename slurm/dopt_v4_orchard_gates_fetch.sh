#!/bin/bash
# Orchard login helper: copy the trace gate scores on the v4 heldout (score_gates_<FAM>.json, written by
# the trace runner and backed up to Drive with its run directory) into
# /project/community/wxu2/dopt/runs/v4_heldout_gates/, for the cs1 measurement's comparison table.
set -uo pipefail
G=/project/community/wxu2/dopt/runs/v4_heldout_gates
REL=trace/scratch/dopt/runs/harness/v4
RC=${RCLONE:-rclone}
mkdir -p $G
END=$(( $(date +%s) + ${HOURS:-16} * 3600 ))
while [ $(date +%s) -lt $END ]; do
  left=0
  for F in T1 T2 T3 T4; do
    [ -s $G/score_gates_$F.json ] && continue
    left=1
    if [ -n "$($RC lsf gdrive:dopt_backup/$REL/score_gates_$F.json 2>/dev/null)" ]; then
      $RC copyto gdrive:dopt_backup/$REL/score_gates_$F.json $G/score_gates_$F.json && echo "$(date '+%F %T') $F gate scores copied"
    fi
  done
  [ $left -eq 0 ] && { echo "$(date '+%F %T') all gate scores present"; break; }
  sleep 300
done
