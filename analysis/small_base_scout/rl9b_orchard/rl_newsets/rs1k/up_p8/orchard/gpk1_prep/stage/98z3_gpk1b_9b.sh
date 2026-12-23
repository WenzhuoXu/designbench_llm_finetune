#!/bin/bash
# 98z3_gpk1b_9b (rerun of 98y4b_gpk1bridge_9b with the env.sh fix): gpk1 bridge build (coordinator 12-23, stage 14 build order item 2; STAGE14_GEMINI.md 3.2 B, gate
# amendments 4, 5, 9): frozen merged_fcr1g17 writes its own thinking for the 27B's verified moves on the four H100s, then
# the amendment-4 filters; output gpk1_build/bridge/ (bridges.jsonl, fixed_27b.jsonl, bridge_report.json). Entry only:
# runs dopt_b1_9b/gpk1_bcode2/run_gpk1b2_orch.sh (checked against gpk1_bcode2/MD5SUMS there). Installed after
# gpk1_coll/STOP, which ends the filler 98y4a. Exit 0 done or stopped; 75 chain USR1 (resumable); an abort exits 0 with
# gpk1_build/bridge/ABORTED and a chain LOG line.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}; ME=98z3_gpk1b_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; echo "$(date '+%F %T') stage $ME ABORT: $UB missing" >> $CHAIN_DIR/LOG.txt; exit 0; }
. $UB
ub_guard $ME
[ -e $R9/gpk1_build/bridge/DONE ] && { log "gpk1_build/bridge/DONE present: nothing to do"; exit 0; }
[ -e $R9/gpk1_build/STOP_BRIDGE ] && { log "gpk1_build/STOP_BRIDGE present: nothing to do"; exit 0; }
log "running $R9/gpk1_bcode2/run_gpk1b2_orch.sh"
exec bash $R9/gpk1_bcode2/run_gpk1b2_orch.sh
