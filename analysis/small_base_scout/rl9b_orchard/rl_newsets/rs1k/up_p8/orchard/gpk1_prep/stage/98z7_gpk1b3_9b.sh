#!/bin/bash
# 98z7_gpk1b3_9b: gpk1 bridge build v3 (STAGE14_GEMINI.md "Coordinator's change to the guided replies", 12-23 08:10): frozen
# merged_fcr1g17 writes 8 whole guided replies per admitted 27B state, given a value-free hint, on the four H100s; then the
# closed / parse / leak filters; output gpk1_build/bridge3/ (bridges.jsonl, fixed_27b.jsonl, bridge_report.json). Entry only:
# runs dopt_b1_9b/gpk1_bcode3/run_gpk1b3_orch.sh (checked against gpk1_bcode3/MD5SUMS there). Installed after
# gpk1_coll2/STOP, which ends the filler 98z6. Exit 0 done or stopped; 75 chain USR1 (resumable); an abort exits 0 with
# gpk1_build/bridge3/ABORTED and a chain LOG line.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}; ME=98z7_gpk1b3_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; echo "$(date '+%F %T') stage $ME ABORT: $UB missing" >> $CHAIN_DIR/LOG.txt; exit 0; }
. $UB
ub_guard $ME
[ -e $R9/gpk1_build/bridge3/DONE ] && { log "gpk1_build/bridge3/DONE present: nothing to do"; exit 0; }
[ -e $R9/gpk1_build/STOP_BRIDGE3 ] && { log "gpk1_build/STOP_BRIDGE3 present: nothing to do"; exit 0; }
log "running $R9/gpk1_bcode3/run_gpk1b3_orch.sh"
exec bash $R9/gpk1_bcode3/run_gpk1b3_orch.sh
