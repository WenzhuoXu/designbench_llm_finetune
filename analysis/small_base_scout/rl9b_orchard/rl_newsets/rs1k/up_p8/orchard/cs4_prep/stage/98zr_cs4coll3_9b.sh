#!/bin/bash
# 98zr_cs4coll3_9b: path stage 16 (cs4), the fresh 9B collection on the four H100s (coordinator 12-26). Entry only: runs
# dopt_b1_9b/cs4/code/run_cs4coll3.sh. Exit 0 done, stopped (cs4/STOP_COLL3) or aborted (cs4/ABORTED_COLL3 + chain LOG line); 75 chain USR1 (resumable).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}; ME=98zr_cs4coll3_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; echo "$(date '+%F %T') stage $ME ABORT: $UB missing" >> $CHAIN_DIR/LOG.txt; exit 0; }
. $UB
ub_guard $ME
[ -e $R9/cs4/STOP_COLL3 ] && { log "cs4/STOP_COLL3 present: nothing to do"; exit 0; }
[ -e $R9/cs4/coll/DONE ] && { log "cs4/coll/DONE present: nothing to do"; exit 0; }
exec bash $R9/cs4/code/run_cs4coll3.sh
