#!/bin/bash
#SBATCH -p biosimmlab
#SBATCH --qos=normal
#SBATCH -A biosimmlab
#SBATCH -c 1
#SBATCH --mem=2G
#SBATCH -t 14:00:00
#SBATCH -J dopt9b_shard_arbiter
#SBATCH -o /trace/scratch/biosimmlab/wxu2/dopt/runs/v4_train_sft9b/logs/arbiter_%j.out
# Coordinator 12-06: drc takes every train-pool shard that trace has not started by the time drc is ready; no shard may
# run in two places. drc (trainpool_9b_drc.sh) writes gdrive:dopt_backup/$DRC_REL/DRC_READY once it holds GPU 4. This
# job then, for each trace array task in $TASKS still PENDING, cancels it with scancel --state=PENDING (slurmctld only
# cancels it if it has not started) and confirms with sacct that it ended CANCELLED without a start time; those shards
# go to drc. It writes the final drc shard list to gdrive:dopt_backup/$DRC_REL/SHARDS, which drc waits for.
set -uo pipefail
RC=${RCLONE:-$HOME/bin/rclone}
DRC_REL=${DRC_REL:-drc/storage/dopt9b_tp/run}
ARR=${ARR:-779700}
TASKS=${TASKS:-"1"}
BASE=${BASE:-"2 3 4 5 6 7"}
log() { echo "=== $(date '+%F %T') $*"; }
log "waiting for gdrive:dopt_backup/$DRC_REL/DRC_READY (trace tasks considered: $TASKS of array $ARR)"
until $RC lsf gdrive:dopt_backup/$DRC_REL/DRC_READY --contimeout 30s --timeout 120s >/dev/null 2>&1; do sleep 60; done
GIVE=""
for t in $TASKS; do
  st=$(squeue -h -j ${ARR}_$t -o %T 2>/dev/null | head -1)
  if [ "$st" = PENDING ]; then
    scancel --state=PENDING ${ARR}_$t
    sleep 10
    now=$(squeue -h -j ${ARR}_$t -o %T 2>/dev/null | head -1)
    rec=$(sacct -n -X -P -j ${ARR}_$t -o State,Start 2>/dev/null | head -1)   # none for a task cancelled while pending
    START=${rec##*|}
    log "task $t: was PENDING; after scancel --state=PENDING: squeue '${now:-gone}', sacct '${rec:-no record}'"
    if [ -z "$now" ] && { [ -z "$rec" ] || [ "$START" = None ] || [ "$START" = Unknown ]; }; then GIVE="$GIVE $t"; fi
  else
    log "task $t: state '${st:-ended}' -> stays on trace"
  fi
done
SH=$(echo $GIVE $BASE | tr ' ' '\n' | sort -n | tr '\n' ' ' | sed 's/ $//')
echo "$SH" | $RC rcat gdrive:dopt_backup/$DRC_REL/SHARDS --contimeout 30s --timeout 120s --retries 5 \
  && log "drc shards: $SH (given from trace: ${GIVE:-none})" || { log "ABORT: SHARDS not written"; exit 2; }
