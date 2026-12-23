#!/bin/bash
# 98z6_gpk1coll2_27b (second run of 98y4a_gpk1coll_27b): gpk1 filler (coordinator 12-23, stage 14 build order item 2): base-27B Stream-2 windows from fcr1's
# own training states (the sgo1 collection, unchanged collector and starts) on the four H100s after 98y3_evalsgo1L_9b,
# until the gpk1 bridge stage 98y4b (sorted after this one) is installed. Entry only: checks the body
# $R9/gpk1_coll/run_gpk1c_orch.sh against MD5_stage.txt and runs it. Ends cleanly (exit 0) when gpk1_coll2/STOP appears
# or at the body's time ceiling; chain USR1 -> exit 75.
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
X=$R9/gpk1_coll2
ME=98z6_gpk1coll2_27b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; echo "$(date '+%F %T') stage $ME ABORT: $UB missing" >> $CHAIN_DIR/LOG.txt; exit 0; }
. $UB
ub_guard $ME
[ -e $X/STOP ] && { log "gpk1_coll2/STOP present: nothing to do"; exit 0; }
(cd $X && md5sum -c --quiet MD5_stage.txt) || { log "ABORT: $X fails MD5_stage.txt"; date > $X/ABORTED
  echo "$(date '+%F %T') stage $ME ABORT: gpk1_coll2 fails MD5_stage.txt" >> $CHAIN_DIR/LOG.txt; exit 0; }
log "running $X/run_gpk1c_orch.sh"
exec bash $X/run_gpk1c_orch.sh
