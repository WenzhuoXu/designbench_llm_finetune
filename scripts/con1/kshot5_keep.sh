#!/bin/bash
#SBATCH -p advanced
#SBATCH --qos=adv_4gpu_qos
#SBATCH --gres=gpu:4
#SBATCH -c 32
#SBATCH --mem=560G
#SBATCH -t 1-00:00:00
#SBATCH -J kshot5_keep
#SBATCH --signal=B:USR1@600
#SBATCH --dependency=singleton
#SBATCH --open-mode=append
# kshot5-reader on one Orchard allocation (coordinator's build order 12-02), kshot3_keep.sh's loop:
#   phase rl:      repo_kshot5/scripts/con1/kshot5_coloc_inner.sh CTL/lN lN until RUN/STOP is a real stop (pool
#                  exhausted or the time budget); skipped when it is already
#   phase measure: repo_kshot5/scripts/con1/kshot5_chain.sh (the one measurement), until it exits 0
# A launch that ends any other way: CTL/FAILED (phase, launch, reason, log tails), the node kept, CTL/RELAUNCH awaited
# up to 45 min (polled every 60 s); on RELAUNCH the phase starts again with the current repo code (rl from the first
# update without DONE, saved samples reused; the measurement from its first unfinished stage). Fixes are installed by
# temp name + mv, only while FAILED is present. No RELAUNCH in 45 min: the job ends (rc 1) and the pending same-name
# successor (--dependency=singleton) takes over. USR1 (10 min before the time limit): logged; every update is saved when
# it ends, so the successor resumes at the first update without DONE. At the end the pending successor is cancelled.
# CTL = RUN/ctl_<job>. This script is never rewritten while a job runs it.
set -uo pipefail
W=/project/community/wxu2; R=$W/kshot5
INNER=$W/repo_kshot5/scripts/con1/kshot5_coloc_inner.sh; CHAIN=$W/repo_kshot5/scripts/con1/kshot5_chain.sh
J=${SLURM_JOB_ID:-x}; CTL=$R/ctl_$J; mkdir -p $CTL $R/logs
log() { echo "$(date '+%F %T') $1" | tee -a $R/LOG.txt; }
trap 'log "keep: USR1, job $J ends in 10 min; updates are saved as they end, the successor resumes"' USR1
final_stop() { [ -e $R/STOP ] && grep -qE "^(stop rule|time:)" $R/STOP; }
run_wait() {                                       # run a command in the background, wait through trapped signals
  "$@" & local p=$! rc
  while true; do
    wait $p; rc=$?
    kill -0 $p 2>/dev/null || return $rc
  done
}
gpus_free() {
  for _ in $(seq 60); do
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 2000 {b=1} END {exit b}' && return 0
    sleep 10
  done
  log "keep: GPUs still in use after 10 min: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"
}
hold() {                                           # hold PHASE N REASON TAILFILES...
  local P=$1 N=$2 WHY=$3; shift 3
  { echo "$(date '+%F %T') job $J phase $P launch $N failed: $WHY"
    for f in "$@"; do [ -e $f ] && { echo "--- $f (error lines, then the last 8 lines)"; grep -E 'Error|error|Traceback' $f | tail -5; tail -8 $f; }; done
  } > $CTL/FAILED.tmp
  mv $CTL/FAILED.tmp $CTL/FAILED
  log "keep: $P launch $N failed ($WHY); node kept, waiting up to 45 min for $CTL/RELAUNCH"
  for _ in $(seq 45); do
    if [ -e $CTL/RELAUNCH ]; then
      mv $CTL/RELAUNCH $CTL/RELAUNCH.${P}_$N; mv $CTL/FAILED $CTL/FAILED.${P}_$N
      log "keep: RELAUNCH found: $P starts again"
      return 0
    fi
    run_wait sleep 60
  done
  log "keep: no RELAUNCH within 45 min: job $J ends"
  return 1
}
log "keep START job $J on $(hostname) (repo $(cat $W/repo_kshot5/GIT_COMMIT))"
n=0
while ! final_stop; do
  n=$((n + 1)); L=$CTL/l$n
  gpus_free
  run_wait bash $INNER $L l$n; RC=$?
  final_stop && break
  hold rl $n "rc $RC: $(head -1 $L/STOP 2>/dev/null)" $R/logs/coloc_gen_${J}_l$n.log $R/logs/coloc_train_${J}_l$n.log || exit 1
done
log "keep: RL over ($(cat $R/STOP)); the measurement follows on this node"
m=0
while true; do
  m=$((m + 1))
  gpus_free
  run_wait bash -c "bash $CHAIN > $R/logs/chain_${J}_c$m.log 2>&1"; RC=$?
  [ $RC -eq 0 ] && break
  hold measure $m "rc $RC: $(grep -E 'ABORT|not over|still in use' $R/LOG.txt | tail -1 | cut -c1-200)" \
    $R/logs/chain_${J}_c$m.log $R/eval_k5/vllm.log $R/eval_k5/client.log $R/eval_k5/score.log || exit 1
done
log "keep END job $J: kshot5 RL and its measurement done"
scancel --state=PENDING --name=kshot5_keep -u $USER 2>/dev/null && log "keep: pending kshot5_keep successors cancelled"
exit 0
