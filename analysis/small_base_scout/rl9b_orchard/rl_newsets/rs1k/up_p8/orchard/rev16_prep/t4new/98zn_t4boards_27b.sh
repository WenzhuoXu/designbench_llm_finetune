#!/bin/bash
# 98zn_t4boards_27b: T4 board pool episodes of the base 27B on the four H100s while no training stage waits (coordinator 12-26, order 3).
# Entry only: runs dopt_b1_9b/rev16_build/code/run_t4boards_orch.sh. Exit 0 done, stopped (another stage is runnable, or
# rev16_build/t4new/STOP_ORCH) or aborted (t4new/ABORTED_ORCH + chain LOG line); 75 chain USR1 (resumable).
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}; ME=98zn_t4boards_27b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; echo "$(date '+%F %T') stage $ME ABORT: $UB missing" >> $CHAIN_DIR/LOG.txt; exit 0; }
. $UB
ub_guard $ME
[ -e $R9/rev16_build/t4new/STOP_ORCH ] && { log "t4new/STOP_ORCH present: nothing to do"; exit 0; }
exec bash $R9/rev16_build/code/run_t4boards_orch.sh
