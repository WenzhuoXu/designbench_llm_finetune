#!/bin/bash
# Install the dopt solver bundle from Drive at DEST and check it against trace's readings.
#   bash dopt_bundle_install.sh TAG DEST
# DEST must not exist yet (drc: /storage/wxu/dopt/solvers; Orchard: /project/community/wxu2/dopt/solvers).
set -euo pipefail
TAG=${1:?tag}; DEST=${2:?dest}
REL=trace/scratch/dopt/bundle/dopt_solvers_$TAG
RC=${RCLONE:-rclone}
[ -e "$DEST" ] && { echo "ABORT: $DEST exists"; exit 2; }
DL=$(dirname $DEST)/.dl_dopt_solvers_$TAG
mkdir -p $DL
$RC copy gdrive:dopt_backup/$REL $DL -l
(cd $DL && sha256sum -c SHA256SUMS)
mkdir -p $DEST
tar -xzf $DL/dopt_solvers_$TAG.tar.gz -C $DEST
cp $DL/check_records.jsonl $DL/check_trace.json $DEST/ 2>/dev/null || true
$DEST/setup.sh
rm -rf $DL
source $DEST/env.sh
mkdir -p $DEST/tmp
cd $DEST/tmp && TMPDIR=$DEST/tmp $DOPT_PY -m dopt.solver_check $DEST/check_records.jsonl --n 2 --out $DEST/check_$(hostname -s).json
