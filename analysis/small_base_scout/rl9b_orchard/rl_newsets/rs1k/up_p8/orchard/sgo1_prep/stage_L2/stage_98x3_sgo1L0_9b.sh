#!/bin/bash
# 98x3_sgo1L0_9b: the sgo1L run resumed with impl_sgo1L2 (coordinator 12-23 00:30: teacher, old-logp and reference passes
# during the value wait); sorts before 98x3_sgo1L_9b, so it runs at the chain's next start of the stage. Entry only: checks that the body $R9/sgo1L2_s/run_98x_sgo1L2.sh matches
# its md5 ($R9/sgo1L2_s/MD5_stage.txt) and runs it. The body exits 0 (done, stopped, or aborted with sgo1L/ABORTED and a line in
# the chain LOG.txt) or 75 (chain USR1, resumable).
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
X=$R9/sgo1L2_s
ME=98x3_sgo1L0_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; echo "$UB missing" > $X/ABORTED; echo "$(date '+%F %T') stage $ME ABORT: $UB missing (exit 0)" >> $CHAIN_DIR/LOG.txt; exit 0; }
. $UB
ub_guard $ME
(cd $X && md5sum -c --quiet MD5_stage.txt) || { log "ABORT: $X fails MD5_stage.txt"; date > $X/ABORTED; echo "$(date '+%F %T') stage $ME ABORT: $X fails MD5_stage.txt (exit 0)" >> $CHAIN_DIR/LOG.txt; exit 0; }
log "running $X/run_98x_sgo1L2.sh"
exec bash $X/run_98x_sgo1L2.sh
