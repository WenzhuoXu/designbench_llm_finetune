#!/bin/bash
# 98x2_sgo1_9b: sgo1 chain stage = path stage 13 (98x_sgo1_9b aborted at its md5 check: its X read sgo1e) (coordinator 12-22, STAGE13_GEMINI_v2.md with the coordinator gate). Entry only: checks that the body
# $R9/sgo1_s2/run_98x_sgo1.sh matches its md5 ($R9/sgo1_s2/MD5_stage.txt) and runs it. The body writes no .failed-causing exit code: it
# exits 0 (done, stopped, or aborted with sgo1/ABORTED and a line in the chain LOG.txt) or 75 (chain USR1, resumable).
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
X=$R9/sgo1_s2
ME=98x2_sgo1_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; echo "$UB missing" > $X/ABORTED; echo "$(date '+%F %T') stage $ME ABORT: $UB missing (exit 0)" >> $CHAIN_DIR/LOG.txt; exit 0; }
. $UB
ub_guard $ME
(cd $X && md5sum -c --quiet MD5_stage.txt) || { log "ABORT: $X fails MD5_stage.txt"; date > $X/ABORTED; echo "$(date '+%F %T') stage $ME ABORT: $X fails MD5_stage.txt (exit 0)" >> $CHAIN_DIR/LOG.txt; exit 0; }
log "running $X/run_98x_sgo1.sh"
exec bash $X/run_98x_sgo1.sh
