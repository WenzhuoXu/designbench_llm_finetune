#!/bin/bash
# Rows handoff, Orchard login node (coordinator 12-03). Waits for ROWS_READY on Drive (written by
# dopt_v4_rows_relay.sh on trace), copies the rows, checks sha1 against trace's, installs
#   /project/community/wxu2/dopt_sft/rows_kept/{rows.jsonl, rows.jsonl.report.json, rows.sha1, rows_report.md}
# (rows.jsonl last, by rename). 12-03 09:50: the SFT stage on these Flash rows is held; the rows are kept
# for later, outside dopt_sft/rows/ (stage 10 reads that path as "SFT next"), and no stage is moved into
# stages/ (a missing pending/20_sft.sh is a no-op).
set -uo pipefail
D=/project/community/wxu2/dopt_sft
REL=trace/scratch/dopt/runs/harness/v4/rows
RC=${RCLONE:-rclone}
TMP=$D/.rows_incoming
log() { echo "$(date '+%F %T') $*"; }
END=$(( $(date +%s) + ${HOURS:-14} * 3600 ))
until [ -n "$($RC lsf gdrive:dopt_backup/$REL/ROWS_READY 2>/dev/null)" ]; do
  [ $(date +%s) -ge $END ] && { log "no ROWS_READY within the time limit"; exit 2; }
  sleep 120
done
log "ROWS_READY seen"
rm -rf $TMP; mkdir -p $TMP $D/rows_kept
$RC copy gdrive:dopt_backup/$REL $TMP -l || { log "copy failed"; exit 3; }
(cd $TMP && sha1sum -c rows.sha1) || { log "sha1 MISMATCH after the Drive copy; nothing installed"; exit 4; }
K=$D/rows_kept
mv $TMP/rows_v4.jsonl.report.json $K/rows.jsonl.report.json
cp $TMP/rows_report.md $K/rows_report.md 2>/dev/null || true
mv $TMP/rows_v4.jsonl $K/.rows.jsonl.tmp
(cd $K && sha1sum .rows.jsonl.tmp rows.jsonl.report.json | sed 's/\.rows\.jsonl\.tmp/rows.jsonl/' > rows.sha1)
mv $K/.rows.jsonl.tmp $K/rows.jsonl
log "kept $K/rows.jsonl ($(wc -l < $K/rows.jsonl) rows); $(cat $K/rows.sha1 | tr '\n' ' ')"
log "SFT held (coordinator 12-03 09:50): no stage moved into $D/stages"
rm -rf $TMP
