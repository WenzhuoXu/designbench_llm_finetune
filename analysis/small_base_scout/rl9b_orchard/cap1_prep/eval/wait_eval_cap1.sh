#!/bin/bash
# drc waiter for the cap1 held-out measurement (coordinator 12-08 20:35, item 7): for each N in $STEPS (the cap1 stop step), in order:
#   1. wait until no other rl9beval measurement script (eval_rl9b*.sh) is running;
#   2. wait for expected/ckpt_capN.md5 on Drive (rl9beval_expected/, put there last by Orchard's gcopy_cap1.sh, after
#      ckpt_capN.src, which names the Drive folder holding global_step_N/actor);
#   3. if $E has < 30 GB free, remove merged dirs of finished measurements (meas_*/EVAL_DONE present; each is rebuilt
#      from its kept adapter in ~1 min), oldest first, until 30 GB are free;
#   4. N=$N eval_rl9b_cap1.sh (takes gpu4.lock itself, so it never overlaps another GPU-4 measurement).
set -uo pipefail
E=/home/wxu/dopt_9b/rl9beval; D=gdrive:dopt_backup/orchard/project/dopt_b1_9b/rl9beval_expected
STEPS=${STEPS:?STEPS (cap1 stop step) unset}
mkdir -p $E/logs $E/expected
log() { echo "$(date '+%F %T') [wait_cap] $*" >> $E/logs/wait_cap.log; }
log "start: cap1 steps $STEPS"
while pgrep -u $(id -u) -f 'rl9beval/eval_rl9b' > /dev/null; do sleep 300; done
log "no other rl9beval measurement running"
for N in $STEPS; do
  log "cap1 step $N: waiting for $D/ckpt_cap$N.md5"
  until [ -s $E/expected/ckpt_cap$N.md5 ] && [ -s $E/expected/ckpt_cap$N.src ]; do
    rclone copy $D/ckpt_cap$N.src $E/expected/ --contimeout 30s --timeout 120s > /dev/null 2>&1
    rclone copy $D/ckpt_cap$N.md5 $E/expected/ --contimeout 30s --timeout 120s > /dev/null 2>&1
    [ -s $E/expected/ckpt_cap$N.md5 ] && [ -s $E/expected/ckpt_cap$N.src ] || sleep 300
  done
  log "cap1 step $N: trigger on drc (source $(head -1 $E/expected/ckpt_cap$N.src))"
  for m in $(ls -dtr $E/merged_g* $E/merged_cap* 2>/dev/null); do
    FREE=$(df -BG --output=avail $E | tail -1 | tr -dc 0-9); [ "$FREE" -ge 30 ] && break
    t=${m##*/merged_}
    if [ -f $E/meas_rl9b_$t/EVAL_DONE ] && [ -s $m/MERGE.json ]; then
      rm -rf $m && log "removed $m (its measurement meas_rl9b_$t is done; rebuilt from adapters/ if needed); ${FREE} GB were free"
    fi
  done
  log "cap1 step $N: $(df -BG --output=avail $E | tail -1 | tr -d ' ') free; starting eval_rl9b_cap1.sh"
  N=$N bash $E/eval_rl9b_cap1.sh
  log "cap1 step $N: eval_rl9b_cap1.sh ended rc=$?"
done
log "done"
