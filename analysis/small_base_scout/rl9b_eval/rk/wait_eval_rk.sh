#!/bin/bash
# drc waiter for run2k held-out measurements (coordinator 12-08 00:0x): for each N in $STEPS (default "32 48"), in order:
#   1. wait until the run2 step-40 measurement (eval_rl9b.sh, drc j3111) has ended;
#   2. wait for expected/ckpt_rkN.md5 on Drive (rl9beval_expected/, put there last by Orchard's gcopy_run2k.sh, after
#      ckpt_rkN.src, which names the Drive folder holding global_step_N/actor);
#   3. if $E has < 30 GB free, remove merged dirs of finished measurements (meas_*/EVAL_DONE present; each is rebuilt
#      from its kept adapter in ~1 min), oldest first, until 30 GB are free;
#   4. N=$N eval_rl9b_run2k.sh (takes gpu4.lock itself, so it never overlaps another GPU-4 measurement).
set -uo pipefail
E=/home/wxu/dopt_9b/rl9beval; D=gdrive:dopt_backup/orchard/project/dopt_b1_9b/rl9beval_expected
STEPS=${STEPS:-"32 48"}
mkdir -p $E/logs $E/expected
log() { echo "$(date '+%F %T') [wait_rk] $*" >> $E/logs/wait_rk.log; }
log "start: run2k steps $STEPS"
while pgrep -u $(id -u) -f 'rl9beval/eval_rl9b.sh' > /dev/null; do sleep 300; done
log "run2 step-40 measurement ended: $(grep -E 'step-40 eval END|ABORT' $E/logs/eval_rl9b.log | tail -1 | cut -c1-120)"
for N in $STEPS; do
  log "run2k step $N: waiting for $D/ckpt_rk$N.md5"
  until [ -s $E/expected/ckpt_rk$N.md5 ] && [ -s $E/expected/ckpt_rk$N.src ]; do
    rclone copy $D/ckpt_rk$N.src $E/expected/ --contimeout 30s --timeout 120s > /dev/null 2>&1
    rclone copy $D/ckpt_rk$N.md5 $E/expected/ --contimeout 30s --timeout 120s > /dev/null 2>&1
    [ -s $E/expected/ckpt_rk$N.md5 ] && [ -s $E/expected/ckpt_rk$N.src ] || sleep 300
  done
  log "run2k step $N: trigger on drc (source $(head -1 $E/expected/ckpt_rk$N.src))"
  for m in $(ls -dtr $E/merged_g* $E/merged_rk* 2>/dev/null); do
    FREE=$(df -BG --output=avail $E | tail -1 | tr -dc 0-9); [ "$FREE" -ge 30 ] && break
    t=${m##*/merged_}
    if [ -f $E/meas_rl9b_$t/EVAL_DONE ] && [ -s $m/MERGE.json ]; then
      rm -rf $m && log "removed $m (its measurement meas_rl9b_$t is done; rebuilt from adapters/ if needed); ${FREE} GB were free"
    fi
  done
  log "run2k step $N: $(df -BG --output=avail $E | tail -1 | tr -d ' ') free; starting eval_rl9b_run2k.sh"
  N=$N bash $E/eval_rl9b_run2k.sh
  log "run2k step $N: eval_rl9b_run2k.sh ended rc=$?"
done
log "done"
