#!/bin/bash
# Orchard login-node helper for stage 15 (base on v4 train; compute nodes may lack a Drive route):
#  - keeps $OUT/state/drc_claims.txt in step with drc's claims on Drive (drc/storage/dopt/runs/v4_train_base/
#    state/drc_claims.txt), so stage 15 leaves those problems to drc
#  - every 10 min copies finished episodes (no .partial, no vLLM logs) to gdrive:dopt_backup/$REL, so the B1
#    pool build on trace reads them as they land
# Ends 30 min after stage 15 writes $OUT/state/ALL_DONE, or after HOURS (default 40).
set -uo pipefail
W=/project/community/wxu2
OUT=$W/dopt/runs/v4_train_base
REL=orchard/project/dopt/runs/v4_train_base
CL=drc/storage/dopt/runs/v4_train_base/state/drc_claims.txt
RC=${RCLONE:-rclone}
log() { echo "$(date '+%F %T') $*"; }
END=$(( $(date +%s) + ${HOURS:-40} * 3600 ))
mkdir -p $OUT/state
DONE_T=0
while [ $(date +%s) -lt $END ]; do
  if $RC copyto gdrive:dopt_backup/$CL $OUT/state/.drc_claims.tmp 2>/dev/null && [ -s $OUT/state/.drc_claims.tmp ]; then
    cmp -s $OUT/state/.drc_claims.tmp $OUT/state/drc_claims.txt || { mv $OUT/state/.drc_claims.tmp $OUT/state/drc_claims.txt; log "drc claims: $(wc -l < $OUT/state/drc_claims.txt) problems"; }
  fi
  if ls $OUT/episodes_*/base_qwen38/*.jsonl > /dev/null 2>&1; then
    $RC copy $OUT gdrive:dopt_backup/$REL --exclude '*.partial' --exclude 'logs/vllm_*' --exclude 'state/.drc_claims.tmp' -l \
      --contimeout 20s --timeout 300s > /dev/null 2>&1 \
      && log "relayed: $(ls $OUT/episodes_*/base_qwen38/*.jsonl 2>/dev/null | wc -l) finished episodes" \
      || log "relay failed (retry in 10 min)"
  fi
  if [ -f $OUT/state/ALL_DONE ]; then
    [ $DONE_T -eq 0 ] && DONE_T=$(date +%s)
    if [ $(( $(date +%s) - DONE_T )) -ge 1800 ]; then
      ~/bin/gbk.sh $OUT $REL keep && log "final backup done"; break
    fi
  fi
  sleep 600
done
