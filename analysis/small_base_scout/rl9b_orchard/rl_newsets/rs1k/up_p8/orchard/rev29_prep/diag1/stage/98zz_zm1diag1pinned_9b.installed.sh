#!/bin/bash
# 98zz_zm1diag1pinned_9b: training stage diag1_pinned_clean (review 12-29, Job 1; JOB1_SPEC_final.md).
# Entry only: checks $R9/diag1_s2 against its md5s and runs its body run_diag1.sh. The body exits 0 (done, stopped, or aborted with
# diag1_pinned_clean/ABORTED and a line in the chain LOG.txt) or 75 (chain USR1, resumable).
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
X=$R9/diag1_s2
ME=98zz_zm1diag1pinned_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; echo "$(date '+%F %T') stage $ME ABORT: $UB missing (exit 0)" >> $CHAIN_DIR/LOG.txt; exit 0; }
. $UB
ub_guard $ME
(cd $X && md5sum -c --quiet MD5_stage.txt) || { log "ABORT: $X fails MD5_stage.txt"; echo "$(date '+%F %T') stage $ME ABORT: $X fails MD5_stage.txt (exit 0)" >> $CHAIN_DIR/LOG.txt; exit 0; }
log "running $X/run_diag1.sh"
exec bash $X/run_diag1.sh diag1_pinned_clean $ME
