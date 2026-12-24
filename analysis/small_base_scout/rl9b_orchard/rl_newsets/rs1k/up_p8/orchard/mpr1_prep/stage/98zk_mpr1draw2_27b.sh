#!/bin/bash
# 98zk_mpr1draw2_27b: stage 15 mpr1 re-draws of the base 27B on the four H100s (coordinator 12-24, STAGE15_GEMINI_v2.md with its gate).
# Entry only: runs dopt_b1_9b/mpr1_build/code/run_mpr1draw2_orch.sh. Exit 0 done, stopped (mpr1_build/STOP_DRAW2) or aborted
# (mpr1_build/ABORTED_DRAW2 + chain LOG line); 75 chain USR1 (resumable).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}; ME=98zk_mpr1draw2_27b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; echo "$(date '+%F %T') stage $ME ABORT: $UB missing" >> $CHAIN_DIR/LOG.txt; exit 0; }
. $UB
ub_guard $ME
[ -e $R9/mpr1_build/STOP_DRAW2 ] && { log "mpr1_build/STOP_DRAW2 present: nothing to do"; exit 0; }
exec bash $R9/mpr1_build/code/run_mpr1draw2_orch.sh
