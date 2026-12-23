#!/bin/bash
# 98x3_sgo1b_9b: sgo1 continued as sgo1b from its newest saved checkpoint (coordinator 12-22 20:35; T1pub operator runs in
# their own processes, one think rate over all replies). Entry only: checks that the body $R9/sgo1b_s/run_98x_sgo1b.sh matches
# its md5 ($R9/sgo1b_s/MD5_stage.txt) and runs it. The body exits 0 (done, stopped, or aborted with sgo1b/ABORTED and a line in
# the chain LOG.txt) or 75 (chain USR1, resumable).
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
X=$R9/sgo1b_s
ME=98x3_sgo1b_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; echo "$UB missing" > $X/ABORTED; echo "$(date '+%F %T') stage $ME ABORT: $UB missing (exit 0)" >> $CHAIN_DIR/LOG.txt; exit 0; }
. $UB
ub_guard $ME
(cd $X && md5sum -c --quiet MD5_stage.txt) || { log "ABORT: $X fails MD5_stage.txt"; date > $X/ABORTED; echo "$(date '+%F %T') stage $ME ABORT: $X fails MD5_stage.txt (exit 0)" >> $CHAIN_DIR/LOG.txt; exit 0; }
log "running $X/run_98x_sgo1b.sh"
exec bash $X/run_98x_sgo1b.sh
