#!/bin/bash
# trace side of the base-on-train relay (coordinator 12-03 10:10): every SYNC_MIN minutes (default 30) pulls
# every finished base-on-train episode (*.jsonl only, never .partial) from Drive into
#   /trace/scratch/biosimmlab/wxu2/dopt/runs/v4_train_base/episodes/base_qwen38/
# (one flat directory; build_pool.sh reads that root as BASE_RUNS):
#   drc T2      gdrive:dopt_backup/drc/storage/dopt/runs/v4_train_base/episodes/base_qwen38   (dopt_v4_train_sync_drc.sh)
#   Orchard     gdrive:dopt_backup/orchard/project/dopt/runs/v4_train_base/episodes_<F>/base_qwen38
#               (stage 15 and its login helper dopt_v4_orchard_train_relay.sh)
# Final files only: episodes are written by rename and Drive objects appear complete. Ends after HOURS
# (default 24). Each cycle appends one line to $DST/../../SYNC_LOG.tsv (time, files per source, total).
set -uo pipefail
DST=/trace/scratch/biosimmlab/wxu2/dopt/runs/v4_train_base/episodes/base_qwen38
RC=${RCLONE:-$HOME/bin/rclone}
log() { echo "$(date '+%F %T') $*"; }
END=$(( $(date +%s) + ${HOURS:-24} * 3600 ))
mkdir -p $DST
while [ $(date +%s) -lt $END ]; do
  ok=1
  $RC copy gdrive:dopt_backup/drc/storage/dopt/runs/v4_train_base/episodes/base_qwen38 $DST --include '*.jsonl' -l \
    --contimeout 20s --timeout 300s > /dev/null 2>&1 || ok=0
  for F in T1 T2 T3 T4; do
    if [ -n "$($RC lsf gdrive:dopt_backup/orchard/project/dopt/runs/v4_train_base/episodes_$F/base_qwen38 --include '*.jsonl' 2>/dev/null | head -1)" ]; then
      $RC copy gdrive:dopt_backup/orchard/project/dopt/runs/v4_train_base/episodes_$F/base_qwen38 $DST --include '*.jsonl' -l \
        --contimeout 20s --timeout 300s > /dev/null 2>&1 || ok=0
    fi
  done
  c() { ls $DST/${1}_*__s0.jsonl 2>/dev/null | wc -l; }
  line="$(date '+%F %T')	T1 $(c T1)	T2 $(c T2)	T3 $(c T3)	T4 $(c T4)	total $(ls $DST/*.jsonl 2>/dev/null | wc -l)	$([ $ok -eq 1 ] && echo ok || echo PARTIAL)"
  echo "$line" >> $DST/../../SYNC_LOG.tsv
  log "sync: $line"
  sleep $(( ${SYNC_MIN:-30} * 60 ))
done
