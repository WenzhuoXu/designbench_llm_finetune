#!/bin/bash
#SBATCH -p biosimmlab
#SBATCH --qos=normal
#SBATCH -A biosimmlab
#SBATCH -c 1
#SBATCH --mem=2G
#SBATCH -t 1-00:00:00
#SBATCH -J dopt_b1_pool9b_watch
#SBATCH -o /trace/scratch/biosimmlab/wxu2/dopt/b1/logs/pool9b_watch_%j.out
# Starts the pool build the moment the 9B train-pool episodes are complete on Drive (coordinator 12-06: pool_v1_9b on
# Drive before the RL stage is installed). Polls gdrive:dopt_backup/<REL>/DONE every 5 min; DONE is relayed by
# trainpool_9b_orchard.sh after all 200 episodes are verified and scored (the single-H100 run or the chain stage 45,
# same REL). Then submits build_pool_9b_trace.sh (64 CPUs, FETCH from <REL>/episodes) and ends.
#   sbatch --qos=normal build_pool_9b_watch.sh        REL=orchard/project/dopt_b1_9b/trainpool_r2 for the r2 start
set -uo pipefail
C=/trace/scratch/biosimmlab/wxu2/dopt/code/b1_9b
RC=${RCLONE:-$HOME/bin/rclone}
REL=${REL:-orchard/project/dopt_b1_9b/trainpool}
log() { echo "=== $(date '+%F %T') $*"; }
log "watching gdrive:dopt_backup/$REL/DONE"
until $RC lsf gdrive:dopt_backup/$REL/DONE --contimeout 30s --timeout 120s >/dev/null 2>&1; do sleep 300; done
log "DONE on Drive; submitting the pool build"
SRC=gdrive:dopt_backup/$REL/episodes sbatch --qos=normal --export=ALL $C/scripts/build_pool_9b_trace.sh
log "submitted"
