#!/bin/bash
#SBATCH -p general
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 10:00:00
#SBATCH -J dopt9b_merge_r3
#SBATCH -o /project/community/wxu2/dopt_b1_9b/logs/merge_r3_%j.out
# 9B line (coordinator 12-05 09:33): the merged start weights of the 9B B1 on Orchard, from the SFT round-3 adapter.
# CPU only (no GPU requested). Submit with --begin near the end of drc j2968 (round 3).
#   1. waits for gdrive:dopt_backup/drc/home/dopt_9b/run3/READY: the adapter's sha1, written by drc
#      code_r3/dopt9b_eval_r3.sh after gbk.sh has copied run3/final to Drive and md5-checked it;
#   2. fetches run3/final to $R9/adapters/run3/final (the path ends in run3/final: trainpool_9b_orchard.sh names the
#      method cs3_qwen35_9b_merged from it) and checks the sha1 against READY;
#   3. merge_sft_adapter.py -> $R9/merged_run3, the MODEL of trainpool_9b_orchard.sh and the QWEN38_27B (model.path)
#      default of b1_stage_9b.sh / b1_9b.yaml;
#   4. $R9/merged_run3.SHA1SUMS: sha1 of every file of the merged dir (kept outside it, so the dir is exactly what the
#      merge wrote).
# Exit codes: 0 done (or already merged), 2 READY missing / fetch failed, 3 sha1 mismatch, else the merge's own code.
set -uo pipefail
W=/project/community/wxu2; R9=$W/dopt_b1_9b
SRC=${SRC:-gdrive:dopt_backup/drc/home/dopt_9b/run3}
AD=$R9/adapters/run3/final
OUT=${OUT:-$R9/merged_run3}
SNAP=$W/hf/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
PY=$W/envs/kshot/bin/python
RC=${RCLONE:-rclone}
WAIT_MIN=${WAIT_MIN:-560}
log() { echo "=== $(date '+%F %T') $*"; }
[ -s $OUT/MERGE.json ] && { log "$OUT/MERGE.json exists: nothing to do"; exit 0; }
[ -f $SNAP/config.json ] || { log "ABORT: snapshot $SNAP missing"; exit 2; }
waited=0
until WANT=$($RC cat $SRC/READY --contimeout 30s --timeout 120s 2>/dev/null) && [ ${#WANT} -ge 40 ]; do
  [ $waited -ge $WAIT_MIN ] && { log "ABORT: $SRC/READY missing after $waited min"; exit 2; }
  sleep 300; waited=$((waited + 5))
done
WANT=${WANT:0:40}
log "READY on $(hostname): adapter sha1 $WANT (waited $waited min)"
rm -rf $AD; mkdir -p $AD
$RC copy $SRC/final $AD --contimeout 30s --timeout 300s --retries 5 || { log "ABORT: fetch of $SRC/final failed"; exit 2; }
GOT=$(sha1sum < $AD/adapter_model.safetensors | cut -d' ' -f1)
[ "$GOT" = "$WANT" ] || { log "ABORT: fetched adapter sha1 $GOT != READY $WANT"; exit 3; }
log "adapter $AD sha1 $GOT ($(ls $AD | tr '\n' ' '))"
$PY -I $R9/scripts/merge_sft_adapter.py --base $SNAP --adapter $AD --out $OUT
MRC=$?
[ $MRC -eq 0 ] || { log "ABORT: merge rc $MRC"; exit $MRC; }
(cd $OUT && find . -type f | sort | xargs sha1sum) > $OUT.SHA1SUMS
log "merged: $OUT ($(du -sh $OUT | cut -f1), $(wc -l < $OUT.SHA1SUMS) files; sha1 of SHA1SUMS $(sha1sum < $OUT.SHA1SUMS | cut -c1-12))"
