#!/bin/bash
# Rows handoff, Orchard login node (coordinator 12-03). Waits for ROWS_READY on Drive (written by
# dopt_v4_rows_relay.sh on trace), copies the rows, checks sha1 against trace's, installs
#   /project/community/wxu2/dopt_sft/rows/{rows.jsonl, rows.jsonl.report.json, rows.sha1, rows_report.md}
# (rows.jsonl last, by rename), then moves the coordinator's SFT stage pending/20_sft.sh into stages/
# (a rename on the same filesystem; the stage itself is not edited).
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
rm -rf $TMP; mkdir -p $TMP $D/rows
$RC copy gdrive:dopt_backup/$REL $TMP -l || { log "copy failed"; exit 3; }
(cd $TMP && sha1sum -c rows.sha1) || { log "sha1 MISMATCH after the Drive copy; nothing installed"; exit 4; }
mv $TMP/rows_v4.jsonl.report.json $D/rows/rows.jsonl.report.json
cp $TMP/rows_report.md $D/rows/rows_report.md 2>/dev/null || true
mv $TMP/rows_v4.jsonl $D/rows/.rows.jsonl.tmp
(cd $D/rows && sha1sum .rows.jsonl.tmp rows.jsonl.report.json | sed 's/\.rows\.jsonl\.tmp/rows.jsonl/' > rows.sha1)
mv $D/rows/.rows.jsonl.tmp $D/rows/rows.jsonl
log "installed $D/rows/rows.jsonl ($(wc -l < $D/rows/rows.jsonl) rows); $(cat $D/rows/rows.sha1 | tr '\n' ' ')"
if [ -f $D/pending/20_sft.sh ]; then
  mv $D/pending/20_sft.sh $D/stages/20_sft.sh && log "moved pending/20_sft.sh -> stages/20_sft.sh"
else
  log "pending/20_sft.sh not present (already moved?)"; ls -la $D/stages
fi
rm -rf $TMP
