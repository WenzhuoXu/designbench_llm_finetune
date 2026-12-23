#!/bin/bash
# 98zc_gpk1c_9b: path stage 14 training, guided replies in their final form (bridge4, impl_gpk1c, run dir gpk1c; body in gpk1_s4)
# T4 + T1pub from merged_fcr1g17 with a fresh LoRA; bridge starts carry 6 unguided and 2 guided sessions (fcr1g17's own bridges
# given the 27B's verified move, gpk1_build/bridge). Starts after the bridge stage's DONE. Entry only: checks that the body
# $R9/gpk1_s4/run_98z_gpk1.sh matches its md5 ($R9/gpk1_s4/MD5_stage.txt) and runs it. The body exits 0 (done, stopped, or
# aborted with gpk1/ABORTED and a line in the chain LOG.txt) or 75 (chain USR1, resumable).
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
X=$R9/gpk1_s4
ME=98zc_gpk1c_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; echo "$UB missing" > $X/ABORTED; echo "$(date '+%F %T') stage $ME ABORT: $UB missing (exit 0)" >> $CHAIN_DIR/LOG.txt; exit 0; }
. $UB
ub_guard $ME
(cd $X && md5sum -c --quiet MD5_stage.txt) || { log "ABORT: $X fails MD5_stage.txt"; date > $X/ABORTED; echo "$(date '+%F %T') stage $ME ABORT: $X fails MD5_stage.txt (exit 0)" >> $CHAIN_DIR/LOG.txt; exit 0; }
log "running $X/run_98z_gpk1.sh"
exec bash $X/run_98z_gpk1.sh
