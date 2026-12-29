#!/bin/bash
# Job 4 labels, pass 1: pool_pkb1 reading episodes + design0 + ordinary of the 9 stage-6 boards (CPU, drc t4rev env).
set -uo pipefail
J=/storage/wxu/done_c2/rev1229/job4; L=$J/labels
mkdir -p $L $J/pool9
/usr/bin/rclone copy gdrive:dopt_backup/xfer_rev1229/pool9 $J/pool9 && /usr/bin/rclone check gdrive:dopt_backup/xfer_rev1229/pool9 $J/pool9 --one-way || exit 4
cd /storage/wxu/dopt/t4rev
export PYTHONPATH=/storage/wxu/dopt/t4rev:/storage/wxu/dopt/t4rev/harness:/storage/wxu/dopt/fin_t4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 WORKERS=${WORKERS:-16}
P="env/bin/python $J/job4_labels.py $J/src/t4train_added9_headers.jsonl $L"
$P collect "pool=$J/pool9/T4_board_*.jsonl" || exit 5
$P solve || exit 6
$P fin || exit 7
$P label || exit 8
echo LABELS_POOL_DONE
