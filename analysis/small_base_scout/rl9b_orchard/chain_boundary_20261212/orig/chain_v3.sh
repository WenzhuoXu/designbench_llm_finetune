#!/bin/bash
#SBATCH -p advanced
#SBATCH --qos=adv_4gpu_qos
#SBATCH -A ccm
#SBATCH --gres=gpu:4
#SBATCH -c 64
#SBATCH --mem=600G
#SBATCH -t 1-00:00:00
#SBATCH -J dopt_sft_chain
#SBATCH --signal=B:USR1@600
#SBATCH -o /project/community/wxu2/dopt_sft/logs/chain_%j.out
# Self-continuing successor of chain.sh (coordinator 12-03; owner: B1 runs while it keeps improving).
# - At start it queues its own successor (afterany: this job), so a place in line is always held while B1 runs.
#   The successor is not queued once $D/B1_DONE_FLAG says B1 finished (dopt_b1/run1/DONE).
# - rc 75 (stage stopped at the time limit, resumable) is not marked failed; old rc=75 markers are cleared.
# - USR1 trap fires during a stage (the stage runs in the background and is waited on).
set -uo pipefail
D=/project/community/wxu2/dopt_sft; LOG=$D/LOG.txt
B1RUN=/project/community/wxu2/dopt_b1/run1
mkdir -p $D/stages $D/logs
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
trap 'log "USR1: time limit near"; touch $D/USR1' USR1
rm -f $D/USR1
for f in $D/stages/*.failed; do
  [ -e "$f" ] || continue
  grep -q '^rc=75 ' "$f" && { log "clearing resumable marker $(basename $f)"; rm -f "$f"; }
done
if [ ! -e $B1RUN/DONE ]; then
  nj=$(sbatch --parsable --dependency=afterany:${SLURM_JOB_ID} $D/chain_v3.sh 2>&1) \
    && log "queued successor chain $nj (afterany:${SLURM_JOB_ID})" || log "WARN: successor sbatch failed: $nj"
fi
log "chain(v3) START job ${SLURM_JOB_ID:-x} on $(hostname) gpus $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"
idle=0
while :; do
  ran=0
  for s in $(ls $D/stages/*.sh 2>/dev/null | sort); do
    n=$(basename $s .sh)
    [ -e $D/stages/$n.done ] && continue
    [ -e $D/stages/$n.failed ] && continue
    log "stage $n START"
    bash $s >> $D/logs/$n.${SLURM_JOB_ID:-x}.log 2>&1 &
    wait $!; rc=$?
    if [ $rc -eq 0 ]; then touch $D/stages/$n.done; log "stage $n END rc=0"
    elif [ $rc -eq 75 ]; then log "stage $n stopped at the time limit (rc=75, resumable)"; ran=1; break 2
    else echo "rc=$rc $(date '+%F %T')" > $D/stages/$n.failed; log "stage $n FAILED rc=$rc (log $D/logs/$n.${SLURM_JOB_ID:-x}.log)"; fi
    ran=1; idle=0
    break
  done
  [ -e $D/STOP ] && { log "STOP file: chain END"; break; }
  if [ $ran -eq 0 ]; then
    idle=$((idle + 1))
    [ $((idle % 10)) -eq 1 ] && log "idle: no runnable stage (${idle} min)"
    [ $idle -ge 60 ] && { log "idle 60 min: chain END (owner's GPU idle limit)"; break; }
    sleep 60
  fi
done
log "chain(v3) END job ${SLURM_JOB_ID:-x}"
