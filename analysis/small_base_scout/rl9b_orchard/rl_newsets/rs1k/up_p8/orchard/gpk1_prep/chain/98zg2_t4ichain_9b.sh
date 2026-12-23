#!/bin/bash
# 98zg2_t4ichain_9b: T4|improve chain build (coordinator 12-23, STAGE14_T4I_GEMINI.md with its gate): frozen merged_fcr1g17 writes
# multi-turn chains along the 27B's winning paths on the four H100s; output gpk1_build/chain1/gen and pool_gpk1i. Entry only: runs
# dopt_b1_9b/gpk1_bcode5/run_t4ichain_orch.sh (checked against gpk1_bcode5/MD5SUMS there). Exit 0 done, stopped or aborted
# (gpk1_build/chain1/ABORTED + chain LOG line); 75 chain USR1 (resumable after the last finished round). 98zg3 behind it resumes gpk1g.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b; CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}; ME=98zg2_t4ichain_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; echo "$(date '+%F %T') stage $ME ABORT: $UB missing" >> $CHAIN_DIR/LOG.txt; exit 0; }
. $UB
ub_guard $ME
[ -e $R9/gpk1_build/chain1/DONE ] && { log "gpk1_build/chain1/DONE present: nothing to do"; exit 0; }
[ -e $R9/gpk1_build/STOP_T4ICHAIN ] && { log "gpk1_build/STOP_T4ICHAIN present: nothing to do"; exit 0; }
log "running $R9/gpk1_bcode5/run_t4ichain_orch.sh"
exec bash $R9/gpk1_bcode5/run_t4ichain_orch.sh
