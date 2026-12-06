#!/bin/bash
#SBATCH -p biosimmlab
#SBATCH --qos=normal
#SBATCH -A biosimmlab
#SBATCH -c 1
#SBATCH --mem=2G
#SBATCH -t 14:00:00
#SBATCH -J dopt9b_wait_drc
#SBATCH -o /trace/scratch/biosimmlab/wxu2/dopt/runs/v4_train_sft9b/logs/wait_drc_%j.out
# Ends (rc 0) once trainpool_9b_drc.sh has relayed its episodes and written gdrive:dopt_backup/$DRC_REL/DONE, so the
# final job (afterany: shard array, afterok: this) does not hold its 64 CPUs while drc GPU 4 still generates.
set -uo pipefail
RC=${RCLONE:-$HOME/bin/rclone}
DRC_REL=${DRC_REL:-drc/storage/dopt9b_tp/run}
echo "=== $(date '+%F %T') watching gdrive:dopt_backup/$DRC_REL/DONE"
until $RC lsf gdrive:dopt_backup/$DRC_REL/DONE --contimeout 30s --timeout 120s >/dev/null 2>&1; do sleep 300; done
echo "=== $(date '+%F %T') DONE: $($RC cat gdrive:dopt_backup/$DRC_REL/DONE 2>/dev/null)"
