#!/bin/bash
# 98v4d_cbd1data: cbd1 chain stage (coordinator 12-22, SFT_GEMINI.md amendments 11-12, condensation). Entry only: checks that the body
# $R9/cbd1_s4d/run_98v4d_cbd1data.sh matches its md5 ($R9/cbd1_s4d/MD5_stage.txt) and runs it. The body writes no .failed-causing exit code: it
# exits 0 (done, stopped, or aborted with a note in $R9/cbd1_s4d or the run dir) or 75 (chain USR1, resumable).
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
X=$R9/cbd1_s4d
ME=98v4d_cbd1data
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; echo "$UB missing" > $X/ABORTED; exit 0; }
. $UB
ub_guard $ME
(cd $X && md5sum -c --quiet MD5_stage.txt) || { log "ABORT: $X fails MD5_stage.txt"; date > $X/ABORTED; exit 0; }
log "running $X/run_98v4d_cbd1data.sh"
exec bash $X/run_98v4d_cbd1data.sh
