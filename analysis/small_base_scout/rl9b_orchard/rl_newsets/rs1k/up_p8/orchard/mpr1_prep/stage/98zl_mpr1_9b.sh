#!/bin/bash
# 98zl_mpr1_9b: path stage 15 training (mpr1; STAGE15_GEMINI_v2.md with the coordinator's gate): flat j = 0 Pass@K RL on T4 + T1pub from
# merged_fcr1g17 with a fresh LoRA; mixed starts carry 6 on-policy sessions and one stored verified chain of the base 27B or of Flash
# (pool_mpr1). Entry only: checks $R9/mpr1_s3 against its md5s and runs its body run_98zl_mpr1.sh. The body exits 0 (done, stopped, or
# aborted with mpr1/ABORTED and a line in the chain LOG.txt) or 75 (chain USR1, resumable).
set -uo pipefail
W=/project/community/wxu2
R9=$W/dopt_b1_9b
CHAIN_DIR=${CHAIN_DIR:-$W/dopt_sft}
X=$R9/mpr1_s3
ME=98zl_mpr1_9b
log() { echo "=== $(date '+%F %T') [$ME] $*"; }
UB=$CHAIN_DIR/code/usr1_boundary.sh
[ -f $UB ] || { log "ABORT: $UB missing"; echo "$(date '+%F %T') stage $ME ABORT: $UB missing (exit 0)" >> $CHAIN_DIR/LOG.txt; exit 0; }
. $UB
ub_guard $ME
(cd $X && md5sum -c --quiet MD5_stage.txt) || { log "ABORT: $X fails MD5_stage.txt"; echo "$(date '+%F %T') stage $ME ABORT: $X fails MD5_stage.txt (exit 0)" >> $CHAIN_DIR/LOG.txt; exit 0; }
log "running $X/run_98zl_mpr1.sh"
exec bash $X/run_98zl_mpr1.sh
