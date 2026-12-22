#!/bin/bash
# 98wf_sgo1coll_27b: sgo1 collection (coordinator 12-22, STAGE13_GEMINI_v2.md gate amendment 5): base-27B Stream-2 windows
# from fcr1's own training states, T4 and T1pub, training problems. Entry only: checks the body
# $R9/sgo1_coll/run_s13c_orch.sh against MD5_stage.txt and runs it. Ends cleanly (exit 0) when sgo1_coll/STOP appears, so
# the sgo1 training stage (sorted after this one) takes the GPUs without a signal to the chain; chain USR1 -> exit 75.
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
X=$R9/sgo1_coll
ME=98wf_sgo1coll_27b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; echo "$(date '+%F %T') stage $ME ABORT: $UB missing" >> $CHAIN_DIR/LOG.txt; exit 0; }
. $UB
ub_guard $ME
[ -e $X/STOP ] && { log "sgo1_coll/STOP present: nothing to do"; exit 0; }
(cd $X && md5sum -c --quiet MD5_stage.txt) || { log "ABORT: $X fails MD5_stage.txt"; date > $X/ABORTED
  echo "$(date '+%F %T') stage $ME ABORT: sgo1_coll fails MD5_stage.txt" >> $CHAIN_DIR/LOG.txt; exit 0; }
log "running $X/run_s13c_orch.sh"
exec bash $X/run_s13c_orch.sh
