#!/bin/bash
#SBATCH -p advanced
#SBATCH --gres=gpu:4
#SBATCH -c 64
#SBATCH --mem=600G
#SBATCH -t 1-00:00:00
#SBATCH -J kshot3_keep
# kshot3, then the kshot4 chain, on one Orchard allocation that is kept when a launch fails (coordinator 12-01 17:45).
# A thin loop: each launch re-reads its inner script from the repo copy and runs it.
#   phase kshot3: repo_kshot3c/scripts/con1/kshot3_coloc_inner.sh CTL/lN lN, until RUN/STOP is a real stop (a stop
#                 rule or the time budget); skipped when it is already
#   phase chain:  repo_kshot4/scripts/con1/kshot4_chain.sh (kshot3's measurement, start adapter, kshot4 training,
#                 kshot4's measurement; finished stages are skipped), until it exits 0
# A launch that ends any other way: CTL/FAILED (the phase, the launch, the reason, the tails of its logs), the node
# kept, CTL/RELAUNCH awaited up to 45 min (polled every 60 s; a bounded hold only while a fix is being made, coordinator
# 12-01); on RELAUNCH the phase starts again with the current repo code (kshot3 from first_open, saved rollouts and
# samples reused; the chain from its first unfinished stage). Fixes are installed by temp name + mv, and only while
# FAILED is present, so nothing a running process executes is rewritten. No RELAUNCH in 45 min: the job ends (rc 1) and
# the singleton / afterany successor takes over. CTL = RUN/ctl_<job>. Env: RUN, NG, HOURS, CHECK as kshot3_coloc_inner.sh
# (with CHECK the job ends after the check, no chain). This script itself is never rewritten while a job runs it.
set -uo pipefail
W=/project/community/wxu2; R=${RUN:-$W/kshot3}; K4=$W/kshot4; CHECK=${CHECK:-}
INNER=$W/repo_kshot3c/scripts/con1/kshot3_coloc_inner.sh; CHAIN=$W/repo_kshot4/scripts/con1/kshot4_chain.sh
J=${SLURM_JOB_ID:-x}; CTL=$R/ctl_$J; mkdir -p $CTL $K4/logs
log() { echo "$(date '+%F %T') $2" | tee -a $1; }
final_stop() { [ -e $R/STOP ] && grep -qE "^(stop rule|time:)" $R/STOP; }
gpus_free() {
  for _ in $(seq 60); do
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 2000 {b=1} END {exit b}' && return 0
    sleep 10
  done
  log $1 "keep: GPUs still in use after 10 min: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"
}
hold() {                                           # hold LOGFILE PHASE N REASON TAILFILES...
  local LG=$1 P=$2 N=$3 WHY=$4; shift 4
  { echo "$(date '+%F %T') job $J phase $P launch $N failed: $WHY"
    for f in "$@"; do [ -e $f ] && { echo "--- $f (error lines, then the last 8 lines)"; grep -E 'Error|error|Traceback' $f | tail -5; tail -8 $f; }; done
  } > $CTL/FAILED.tmp
  mv $CTL/FAILED.tmp $CTL/FAILED
  log $LG "keep: $P launch $N failed ($WHY); node kept, waiting up to 45 min for $CTL/RELAUNCH"
  for _ in $(seq 45); do
    if [ -e $CTL/RELAUNCH ]; then
      mv $CTL/RELAUNCH $CTL/RELAUNCH.${P}_$N; mv $CTL/FAILED $CTL/FAILED.${P}_$N
      log $LG "keep: RELAUNCH found: $P starts again"
      return 0
    fi
    sleep 60
  done
  log $LG "keep: no RELAUNCH within 45 min: job $J ends"
  return 1
}
log $R/LOG.txt "keep START job $J on $(hostname) (kshot3 repo $(cat $W/repo_kshot3c/GIT_COMMIT), chain repo $(cat $W/repo_kshot4/GIT_COMMIT))"
n=0
while ! final_stop; do
  n=$((n + 1)); L=$CTL/l$n
  gpus_free $R/LOG.txt
  bash $INNER $L l$n; RC=$?
  final_stop && break
  if [ -n "$CHECK" ] && grep -q "^check:" $L/STOP 2>/dev/null; then log $R/LOG.txt "keep: check done ($(cat $L/STOP))"; exit 0; fi
  hold $R/LOG.txt kshot3 $n "rc $RC: $(head -1 $L/STOP 2>/dev/null)" $R/logs/coloc_gen_${J}_l$n.log \
    $R/logs/coloc_train_${J}_l$n.log || exit 1
done
log $R/LOG.txt "keep: kshot3 over ($(cat $R/STOP)); the kshot4 chain follows on this node"
[ -z "$CHECK" ] || exit 0
m=0
while true; do
  m=$((m + 1))
  gpus_free $K4/LOG.txt
  bash $CHAIN > $K4/logs/chain_${J}_c$m.log 2>&1; RC=$?
  [ $RC -eq 0 ] && break
  hold $K4/LOG.txt chain $m "rc $RC: $(grep -E 'ABORT|not over|still in use' $K4/LOG.txt | tail -1 | cut -c1-200)" \
    $K4/logs/chain_${J}_c$m.log $K4/logs/rthink_$J.log $K4/logs/train_$J.log || exit 1
done
log $K4/LOG.txt "keep END job $J: kshot3 and the kshot4 chain done"
