#!/bin/bash
# Job 4 prep on drc: fetch the mpr1 step-72 adapter from Drive (rclone check), build the 24-board run file, start the
# GPU driver run_job4.sh in this job (same process tree, so the slurm-mcp job stays alive while lines run).
set -uo pipefail
D=/storage/wxu/done_c2; J=$D/rev1229/job4
cd $J; mkdir -p data logs
log() { echo "$(date '+%F %T') [job4 prep] $*" | tee -a $J/RUN_LOG.txt; }
source /storage/wxu/dopt/solvers/env.sh >/dev/null 2>&1
if [ ! -f mpr1_adapter_step72/.ok ]; then
  /usr/bin/rclone copy gdrive:dopt_backup/xfer_rev1229/mpr1_adapter_step72 mpr1_adapter_step72 || { log "ABORT rclone"; exit 4; }
  /usr/bin/rclone check gdrive:dopt_backup/xfer_rev1229/mpr1_adapter_step72 mpr1_adapter_step72 --one-way || { log "ABORT check"; exit 5; }
  touch mpr1_adapter_step72/.ok
fi
log "mpr1 adapter sha1 $(sha1sum < mpr1_adapter_step72/adapter_model.safetensors | cut -c1-12)"
[ "$(sha256sum < src/v42_train.jsonl | cut -c1-8)" = 40412460 ] || { log "ABORT v42 train sha"; exit 4; }
$DOPT_PY build_boards.py src/v42_train.jsonl src/t4train_added9_headers.jsonl data/T4train24_run.jsonl data/boards.json \
  | tee -a $J/RUN_LOG.txt || { log "ABORT build"; exit 4; }
export PF_SHA=$(sha256sum < data/T4train24_run.jsonl | cut -c1-8)
exec bash $J/run_job4.sh
