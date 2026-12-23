#!/bin/bash
# 98zb_gpk1b4_9b: gpk1 bridge build, final form (STAGE14_GEMINI.md "Final form of the guided replies", 12-23): frozen
# merged_fcr1g17 writes one unguided and 8 guided replies per admitted 27B state (hint with direction, factor range, material,
# cell), ref log-probs and greedy checks on the four H100s, then the filters; output gpk1_build/bridge4/. Entry only:
# runs dopt_b1_9b/gpk1_bcode4/run_gpk1b4_orch.sh (checked against gpk1_bcode4/MD5SUMS there). Installed after
# gpk1_coll3/STOP, which ends the filler 98za. Exit 0 done or stopped; 75 chain USR1 (resumable); an abort exits 0 with
# gpk1_build/bridge4/ABORTED and a chain LOG line.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}; ME=98zb_gpk1b4_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; echo "$(date '+%F %T') stage $ME ABORT: $UB missing" >> $CHAIN_DIR/LOG.txt; exit 0; }
. $UB
ub_guard $ME
[ -e $R9/gpk1_build/bridge4/DONE ] && { log "gpk1_build/bridge4/DONE present: nothing to do"; exit 0; }
[ -e $R9/gpk1_build/STOP_BRIDGE4 ] && { log "gpk1_build/STOP_BRIDGE4 present: nothing to do"; exit 0; }
log "running $R9/gpk1_bcode4/run_gpk1b4_orch.sh"
exec bash $R9/gpk1_bcode4/run_gpk1b4_orch.sh
