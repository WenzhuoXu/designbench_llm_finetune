#!/bin/bash
#SBATCH -p biosimmlab
#SBATCH --qos=normal
#SBATCH -A biosimmlab
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH -J dopt9b_merge_r3_trace
#SBATCH -o /trace/scratch/biosimmlab/wxu2/dopt/b1/logs/merge_r3_trace_%j.out
# The round-3 merged 9B on trace (coordinator 12-06 04:00: train-pool episodes on trace A40s). Same steps and script as
# Orchard's merge_run3_orchard.sh (job 182240 keeps running there for the RL): wait for
# gdrive:dopt_backup/drc/home/dopt_9b/run3/READY, fetch run3/final to $S/b1/adapters/run3/final (sha1 = READY),
# merge_sft_adapter.py onto the trace snapshot c2022362 -> $S/b1/merged_run3, SHA1SUMS beside it (same command as Orchard).
set -uo pipefail
S=/trace/scratch/biosimmlab/wxu2/dopt
C=$S/code/b1_9b
PY=$S/envs/harness/bin/python
RC=${RCLONE:-$HOME/bin/rclone}
SRC=gdrive:dopt_backup/drc/home/dopt_9b/run3
AD=$S/b1/adapters/run3/final
OUT=$S/b1/merged_run3
SNAP=$S/hf/home/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
export LD_LIBRARY_PATH=$S/envs/harness/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} OMP_NUM_THREADS=8
log() { echo "=== $(date '+%F %T') $*"; }
[ -s $OUT/MERGE.json ] && { log "$OUT/MERGE.json exists: nothing to do"; exit 0; }
waited=0
until WANT=$($RC cat $SRC/READY --contimeout 30s --timeout 120s 2>/dev/null) && [ ${#WANT} -ge 40 ]; do
  [ $waited -ge 420 ] && { log "ABORT: $SRC/READY missing after $waited min"; exit 2; }
  sleep 300; waited=$((waited + 5))
done
WANT=${WANT:0:40}
log "READY: adapter sha1 $WANT (waited $waited min)"
rm -rf $AD; mkdir -p $AD
$RC copy $SRC/final $AD --contimeout 30s --timeout 300s --retries 5 || { log "ABORT: fetch failed"; exit 2; }
GOT=$(sha1sum < $AD/adapter_model.safetensors | cut -d' ' -f1)
[ "$GOT" = "$WANT" ] || { log "ABORT: adapter sha1 $GOT != READY $WANT"; exit 3; }
$PY -I $C/scripts/merge_sft_adapter.py --base $SNAP --adapter $AD --out $OUT || { log "ABORT: merge rc $?"; exit 4; }
(cd $OUT && find . -type f | sort | xargs sha1sum) > $OUT.SHA1SUMS
log "merged: $OUT ($(du -sh $OUT | cut -f1), $(wc -l < $OUT.SHA1SUMS) files; sha1 of SHA1SUMS $(sha1sum < $OUT.SHA1SUMS | cut -c1-12))"
