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
# - 12-12 (coordinator, after the 06:41 boundary of job 184958): the trap ends `wait` with 138 while the stage still runs, so
#   the stage is waited on again until it has exited; after this job's USR1 a stage that ends with any rc is resumable (no
#   .failed marker) and no further stage starts (the chain ends). rc=138 markers (the earlier code's boundary markers) are
#   cleared at start like rc=75 markers. Stages may also source code/usr1_boundary.sh (for jobs on the earlier code).
set -uo pipefail
D=/project/community/wxu2/dopt_sft; LOG=$D/LOG.txt
B1RUN=/project/community/wxu2/dopt_b1/run1
mkdir -p $D/stages $D/logs
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
trap 'log "USR1: time limit near"; touch $D/USR1' USR1
rm -f $D/USR1
for f in $D/stages/*.failed; do
  [ -e "$f" ] || continue
  grep -qE '^rc=(75|138) ' "$f" && { log "clearing resumable marker $(basename $f) ($(cut -c1-24 "$f" | head -1))"; rm -f "$f"; }
done
if [ ! -e $B1RUN/DONE ]; then
  nj=$(sbatch --parsable --dependency=afterany:${SLURM_JOB_ID} $D/chain_v3.sh 2>&1) \
    && log "queued successor chain $nj (afterany:${SLURM_JOB_ID})" || log "WARN: successor sbatch failed: $nj"
fi
log "chain(v3) START job ${SLURM_JOB_ID:-x} on $(hostname) gpus $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"
idle=0
while :; do
  ran=0
  [ -e $D/USR1 ] && { log "USR1: no further stage in this job"; break; }
  for s in $(ls $D/stages/*.sh 2>/dev/null | sort); do
    n=$(basename $s .sh)
    [ -e $D/stages/$n.done ] && continue
    [ -e $D/stages/$n.failed ] && continue
    log "stage $n START"
    bash $s >> $D/logs/$n.${SLURM_JOB_ID:-x}.log 2>&1 &
    pid=$!
    while :; do wait $pid; rc=$?; kill -0 $pid 2>/dev/null || break; done   # USR1 interrupts wait: wait until the stage exits
    if [ $rc -eq 0 ]; then touch $D/stages/$n.done; log "stage $n END rc=0"
    elif [ $rc -eq 75 ] || [ -e $D/USR1 ]; then log "stage $n stopped at the time limit (rc=$rc, resumable)"; ran=1; break 2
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
