#!/bin/bash
# 98zx_tlc17b_9b: path stage 17 training (tlc17b; STAGE17_ORDER.md): sibling RL on live T1pub / T1s chains.
# Entry only: checks $R9/tlc17b_s against its md5s and runs its body run_98zx_tlc17b.sh. The body exits 0 (done, stopped, or aborted with
# tlc17b/ABORTED and a line in the chain LOG.txt) or 75 (chain USR1, resumable).
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
X=$R9/tlc17b_s
ME=98zx_tlc17b_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; echo "$(date '+%F %T') stage $ME ABORT: $UB missing (exit 0)" >> $CHAIN_DIR/LOG.txt; exit 0; }
. $UB
ub_guard $ME
(cd $X && md5sum -c --quiet MD5_stage.txt) || { log "ABORT: $X fails MD5_stage.txt"; echo "$(date '+%F %T') stage $ME ABORT: $X fails MD5_stage.txt (exit 0)" >> $CHAIN_DIR/LOG.txt; exit 0; }
log "running $X/run_98zx_tlc17b.sh"
exec bash $X/run_98zx_tlc17b.sh
